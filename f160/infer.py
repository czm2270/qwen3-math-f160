"""Dedicated vLLM subprocess. Ambiguous input or failed weight synchronization aborts the batch."""

import json
import sys
from pathlib import Path

from .problem import judge
from .sync import change_weights
from .util import CFG, DATA, SFT, read, write


def main():
    import torch
    from vllm import LLM, SamplingParams

    torch.set_num_threads(4)
    llm = LLM(
        model=str(SFT),
        tokenizer=str(SFT),
        generation_config="vllm",
        dtype="bfloat16",
        gpu_memory_utilization=0.36,
        max_model_len=CFG["context"],
        max_num_seqs=192,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=True,
        seed=0,
    )
    tok = llm.get_tokenizer()
    ds = read(DATA / "train.jsonl")
    bank = {r["id"]: r for r in ds}
    assert len(bank) == len(ds)
    tokens = {}
    for r in ds:
        seq = tok.apply_chat_template(
            [{"role": "user", "content": r["question"]}], add_generation_prompt=True, tokenize=True
        )
        assert len(seq) + CFG["horizon"] <= CFG["context"], r["id"]
        tokens[r["id"]] = seq
    print("::READY::", flush=True)
    current = 0
    for line in sys.stdin:
        m = json.loads(line)
        if m.get("exit"):
            return
        if m.get("weights"):
            change_weights(llm, m["weights"])
            current = m["round"]
        assert current == m["round"]
        ids = m["ids"]
        params = [
            SamplingParams(
                n=CFG["k"],
                temperature=CFG["temp"],
                top_p=CFG["top_p"],
                max_tokens=CFG["horizon"],
                seed=CFG["seed"] + current * 10000 + m["offset"] + i,
            )
            for i in range(len(ids))
        ]
        outs = llm.generate([dict(prompt_token_ids=tokens[i]) for i in ids], params, use_tqdm=False)
        records = []
        for idx, o in zip(ids, outs, strict=True):
            assert list(o.prompt_token_ids) == tokens[idx] and len(o.outputs) == CFG["k"]
            answers = [
                judge(a.text, a.finish_reason, bank[idx]["answer"], list(a.token_ids))
                for a in o.outputs
            ]
            records.append(dict(id=idx, prompt=tokens[idx], answers=answers))
        write(Path(m["dest"]), records)
        print("::DONE::", flush=True)


if __name__ == "__main__":
    main()
