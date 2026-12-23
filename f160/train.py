"""One policy version per rollout, two disjoint updates. Checkpoint boundaries are complete rollouts."""

import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open

from .core import Worker, export, log, logps, micro, model, optimizer, pack
from .problem import obj, prepare_groups, primary, replenish, stamped, tally
from .util import (
    CFG,
    DATA,
    OUTPUT,
    SFT,
    digest,
    initial_files,
    read,
    stamp,
    verify,
)

ROOT = OUTPUT / "work"
E = OUTPUT / "results"
INITIAL = initial_files()
STAMP = hashlib.sha256((stamp() + json.dumps(INITIAL, sort_keys=True)).encode()).hexdigest()


def sample(worker, net, rows, j, cursor, folder, tmp):
    copy = tmp / "sync.safetensors"
    export(net, copy, True)
    chosen = primary(rows, j)
    assert len(chosen) == sum(CFG["schedule"][2 * j - 2 : 2 * j])
    initial = len(chosen)
    records = []
    tries = 0
    while chosen:
        file = folder / f"part{tries}.jsonl"
        worker.send(
            dict(
                weights=str(copy) if tries == 0 else None,
                round=j,
                offset=len(records),
                ids=[q["id"] for q in chosen],
                dest=str(file),
            )
        )
        worker.wait("::DONE::")
        fresh = read(file)
        assert [x["id"] for x in fresh] == [x["id"] for x in chosen]
        records += fresh
        tries += 1
        chosen, cursor = replenish(rows, records, cursor)
        if tries >= 12 and chosen:
            raise RuntimeError("Abnormally low useful response rate; inspect saved rollouts")
    copy.unlink()
    return records, cursor, dict(primary=initial, parts=tries, extra=len(records) - initial)


def batches(items):
    for rows in micro(items, 4096):
        yield pack(rows, len(items))


@torch.no_grad()
def log_policy(net, items):
    old = []
    for x, ix, y, _, _ in batches(items):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = logps(net, x, ix, y, False).float()
        assert torch.isfinite(v).all()
        old.append(v.detach().clone())
    return old


def update(net, opt, items, lr, old):
    assert type(opt) is torch.optim.Muon and len(opt.param_groups) == 1
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = lr
    n = sum(len(a) for p, a, v in items)
    assert n > 0
    stat = torch.zeros(8, device="cuda", dtype=torch.float64)
    for (x, ix, y, v, _), anchor in zip(batches(items), old, strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ell = logps(net, x, ix, y, True).float()
        assert ell.shape == anchor.shape
        delta = ell - anchor
        ratio = torch.exp(delta)
        clipped = ratio.clamp(1 - CFG["clip_low"], 1 + CFG["clip_high"])
        u = ratio * v
        b = clipped * v
        loss = -torch.minimum(u, b).sum() / n
        loss.backward()
        with torch.no_grad():
            stat += torch.stack(
                [
                    torch.ones_like(ratio).sum(),
                    (u > b).sum(),
                    (ratio > 1.28).sum(),
                    (ratio < 0.80).sum(),
                    (ratio - 1).abs().sum(),
                    (ratio - 1 - delta).sum(),
                    (v < 0).sum(),
                    loss.detach(),
                ]
            ).double()
    live = [p for p in net.parameters() if p.grad is not None]
    assert len(live) == 196 and all(p.requires_grad for p in live)
    norm = torch.nn.utils.clip_grad_norm_(live, 1.0, error_if_nonfinite=True).item()
    assert norm > 0 and stat[0].item() == n and torch.isfinite(stat).all()
    opt.step()
    opt.zero_grad(set_to_none=True)
    tok, active, hi, lo, mad, k, neg, loss = stat.tolist()
    return dict(
        tokens=n,
        responses=len(items),
        lr=lr,
        grad=norm,
        loss=loss,
        active=int(active),
        high=int(hi),
        low=int(lo),
        abs_ratio_change=mad / n,
        approx_kl=k / n,
        negative=int(neg),
    )


def commit(net, opt, j, cursor, archive):
    tmp = archive / f".pending-{j:03d}"
    dest = archive / f"ckpt-{j:03d}"
    if tmp.exists():
        os.rename(tmp, archive / f".stale-{time.time_ns()}")
    tmp.mkdir()
    for f in INITIAL:
        if f != "model.safetensors":
            shutil.copyfile(SFT / f, tmp / f)
    modelpath = tmp / "model.safetensors"
    export(net, modelpath, False)
    frozen = 0
    ssq = 0.0
    with (
        safe_open(SFT / "model.safetensors", framework="pt", device="cpu") as a,
        safe_open(modelpath, framework="pt", device="cpu") as b,
    ):
        assert set(a.keys()) == set(b.keys())
        for name in a.keys():
            p = a.get_tensor(name)
            q = b.get_tensor(name)
            if p.ndim == 2 and ("self_attn." in name or ".mlp." in name):
                z = (p - q).square().sum().item()
                assert math.isfinite(z) and z > 0
                ssq += z
            else:
                assert torch.equal(p, q)
                frozen += 1
    assert frozen == 114 and len(opt.state) == 196
    state = tmp / "state.pt"
    torch.save(
        dict(
            optimizer=opt.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
            py=random.getstate(),
        ),
        state,
    )
    meta = dict(
        rollout=j,
        updates=j * 2,
        cursor=cursor,
        plan=STAMP,
        start=INITIAL["model.safetensors"],
        optimizer="Muon",
        changed=196,
        unchanged=frozen,
        rms=math.sqrt(ssq / 440401920),
        model=digest(modelpath),
        state=digest(state),
        last=digest(E / f"round-{j:03d}/record.json"),
    )
    stamped(tmp / "meta.json", meta)
    os.rename(tmp, dest)
    stamped(OUTPUT / "latest.json", meta)
    log("COMMITTED", j, meta["updates"], meta["rms"])
    return dest


def restore(net, opt, p):
    meta = obj(p / "meta.json")
    assert meta["plan"] == STAMP and digest(p / "model.safetensors") == meta["model"]
    assert digest(p / "state.pt") == meta["state"] and len(opt.param_groups[0]["params"]) == 196
    with torch.no_grad(), safe_open(p / "model.safetensors", framework="pt", device="cpu") as f:
        for n, param in net.named_parameters():
            param.copy_(f.get_tensor(n))
    state = torch.load(p / "state.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(state["optimizer"])
    assert len(opt.state) == 196 and len(opt.param_groups[0]["params"]) == 196
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    random.setstate(state["py"])
    assert digest(E / f"round-{meta['rollout']:03d}/record.json") == meta["last"]
    log("RESTORE_OK", meta["updates"], meta["cursor"])
    return meta["rollout"], meta["cursor"]


def main():
    verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for f, sha in INITIAL.items():
        assert digest(SFT / f) == sha
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(5)
    torch.manual_seed(CFG["seed"])
    random.seed(CFG["seed"])
    rows = read(DATA / "train.jsonl")
    for p in (ROOT, E):
        p.mkdir(exist_ok=True)
    archive = ROOT / "snapshots"
    archive.mkdir(exist_ok=True)
    saved = sorted(archive.glob("ckpt-*"))
    limit = int(os.getenv("F160_ROUNDS", "80"))
    if not 1 <= limit <= CFG["rounds"] or (limit != 1 and limit % 10):
        raise ValueError("Stop at round 1 or a multiple of 10 through 80.")
    if saved and int(saved[-1].name[-3:]) >= limit:
        log("Already reached requested round. Verifying last checkpoint.")
        last = obj(saved[-1] / "meta.json")
        assert last["plan"] == STAMP and digest(saved[-1] / "model.safetensors") == last["model"]
        assert digest(saved[-1] / "state.pt") == last["state"]
        return
    with (
        (OUTPUT / "worker.log").open("a") as f,
        tempfile.TemporaryDirectory(dir=os.getenv("F160_SCRATCH", str(OUTPUT))) as tmp,
    ):
        worker = Worker(f)
        try:
            net = model(True)
            opt = optimizer(net)
            start, cursor = restore(net, opt, saved[-1]) if saved else (0, 0)
            log("BEGIN", torch.__version__, torch.cuda.get_device_name(0), start, cursor)
            for j in range(start + 1, limit + 1):
                pre = time.monotonic()
                folder = E / f"round-{j:03d}"
                if folder.exists():
                    os.rename(folder, E / f"replaced-{j:03d}-{time.time_ns()}")
                folder.mkdir()
                before = cursor
                rs, cursor, info = sample(worker, net, rows, j, cursor, folder, Path(tmp))
                parts = prepare_groups(rs, j)
                info.update(tally(rs))
                log(
                    "DRAW",
                    j,
                    info["mixed"],
                    info["groups"],
                    info["tokens"],
                    info["loops"],
                    round(time.monotonic() - pre, 1),
                )
                # Compute every old-policy log probability before either parameter update.
                anchors = [log_policy(net, part) for part in parts]
                torch.save([[t.cpu() for t in a] for a in anchors], folder / "old.pt")
                metrics = [
                    update(net, opt, part, CFG["lr"][2 * j - 2 + i], anchors[i])
                    for i, part in enumerate(parts)
                ]
                assert metrics[0]["abs_ratio_change"] < 0.001 and metrics[1]["abs_ratio_change"] > 0
                info.update(
                    rollout=j,
                    updates=j * 2,
                    metrics=metrics,
                    cursor_start=before,
                    cursor_end=cursor,
                    plan=STAMP,
                    elapsed=round(time.monotonic() - pre, 2),
                    files={p.name: digest(p) for p in folder.iterdir() if p.is_file()},
                )
                stamped(folder / "record.json", info)
                stamped(OUTPUT / "progress.json", info)
                log(
                    "TRAINED",
                    j,
                    j * 2,
                    info["mixed"],
                    metrics[1]["active"],
                    round(metrics[1]["abs_ratio_change"], 5),
                    info["elapsed"],
                )
                if j == 1 or j % 10 == 0:
                    ck = commit(net, opt, j, cursor, archive)
                    if j == 1:
                        # Exercise a real full-state reload before relying on the restart mechanism.
                        del opt, net
                        gc.collect()
                        torch.cuda.empty_cache()
                        net = model(True)
                        opt = optimizer(net)
                        assert restore(net, opt, ck) == (j, cursor)
        finally:
            worker.close()
    log("COMPLETE", limit * 2)


if __name__ == "__main__":
    main()
