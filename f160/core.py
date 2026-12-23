"""Training kernels and the vLLM process boundary for F160."""

import datetime
import json
import subprocess

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from .util import CFG, EVAL_PYTHON, REPO, SFT


def log(*arg):
    print(
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), *arg, flush=True
    )


class Worker:
    def __init__(self, logfile):
        self.f = logfile
        self.p = subprocess.Popen(
            [str(EVAL_PYTHON), "-Bu", "-m", "f160.infer"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=REPO,
        )
        self.wait("::READY::")

    def wait(self, mark):
        for l in self.p.stdout:
            self.f.write(l)
            self.f.flush()
            if l.strip() == mark:
                return
        raise RuntimeError("generation worker exited; see worker log")

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def close(self):
        if self.p.poll() is None:
            self.send({"exit": True})
            self.p.stdin.close()
            self.p.wait(timeout=90)


def model(training):
    m = AutoModelForCausalLM.from_pretrained(
        str(SFT), local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).cuda()
    assert m.model.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr()
    assert m.config.attention_dropout == 0.0
    m.config.use_cache = False
    m.train(training)
    if not training:
        m.requires_grad_(False)
    else:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return m


def optimizer(net):
    params = []
    for n, p in net.named_parameters():
        select = p.ndim == 2 and ("self_attn." in n or ".mlp." in n)
        p.requires_grad_(select)
        if select:
            params.append(p)
    assert len(params) == 196 and sum(p.numel() for p in params) == 440401920
    return torch.optim.Muon(
        params,
        lr=CFG["lr"][0],
        weight_decay=0.0,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )


def micro(answers, limit):
    part = []
    for r in sorted(answers, key=lambda r: len(r[0]) + len(r[1])):
        if part and (len(part) + 1) * (len(r[0]) + len(r[1])) > limit:
            yield part
            part = []
        part.append(r)
    if part:
        yield part


def pack(rows, n):
    w = max(len(p) + len(a) - 1 for p, a, v in rows)
    seqs = []
    pos = []
    labels = []
    advs = []
    inv = []
    for i, (p, a, v) in enumerate(rows):
        assert 0 < len(a) <= CFG["horizon"] and len(p) + len(a) <= CFG["context"]
        seq = p + a[:-1]
        seqs.append(seq + [0] * (w - len(seq)))
        idx = i * w + len(p) - 1
        pos.extend(range(idx, idx + len(a)))
        labels.extend(a)
        advs.extend([v] * len(a))
        inv.extend([1.0 / (len(a) * n)] * len(a))
    return [torch.tensor(z, device="cuda") for z in (seqs, pos, labels, advs, inv)]


def logps(net, x, ix, y, grad):
    h = net.model(input_ids=x, use_cache=False).last_hidden_state.flatten(0, 1).index_select(0, ix)

    def project(t, lab):
        return -F.cross_entropy(net.lm_head(t).float(), lab, reduction="none")

    return torch.cat(
        [
            checkpoint(project, t, lab, use_reentrant=False) if grad else project(t, lab)
            for t, lab in zip(h.split(384), y.split(384), strict=True)
        ]
    )


def export(policy, path, half):
    with torch.no_grad():
        d = {
            k: (v.detach().bfloat16() if half else v.detach()).cpu()
            for k, v in policy.named_parameters()
        }
    assert len(d) == 310 and all(torch.isfinite(v).all().item() for v in d.values())
    save_file(d, str(path), metadata={"format": "pt"})
