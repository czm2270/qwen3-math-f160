"""Replay the original group sampling and token accounting on CPU, without model generation."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from f160 import problem
from f160.util import CFG, DATA, MANIFEST, check_file, read, verify


def require(value, step, message):
    if not value:
        raise ValueError(f"Round {step}: {message}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--regrade",
        action="store_true",
        help="Also decode and regrade every answer with the original tokenizer (requires transformers)",
    )
    args = ap.parse_args()
    verify()
    for name in ("history/updates.csv", "history/rollouts.csv"):
        check_file(DATA / name, MANIFEST["records"][name])
    archive = DATA / "history/rollouts.zip"
    check_file(archive, "a2b1b50c3ba3e7ff8e6438f4b56f5b7aced5b4a97800d5063219d62457f990c7")
    rows = read(DATA / "train.jsonl")
    bank = {r["id"]: r for r in rows}
    tokenizer = None
    if args.regrade:
        from transformers import AutoTokenizer

        for name, expected in MANIFEST["F160"].items():
            if name != "model.safetensors":
                check_file(DATA / "F160" / name, expected)
                require(expected == MANIFEST["SFT"][name], 0, "different tokenizer files")
        tokenizer = AutoTokenizer.from_pretrained(DATA / "F160", local_files_only=True)

    with (DATA / "history/rollouts.csv").open(encoding="utf-8-sig", newline="") as f:
        history = list(csv.DictReader(f))
    with (DATA / "history/updates.csv").open(encoding="utf-8-sig", newline="") as f:
        updates = list(csv.DictReader(f))
    require(
        len(history) == CFG["rounds"] and len(updates) == CFG["updates"], 0, "incomplete history"
    )
    cursor = answers = mixed = used_tokens = primary = extra = refills = 0
    with zipfile.ZipFile(archive) as saved:
        for i, row in enumerate(history, 1):
            folder = f"round-{i:03d}/"
            raw = saved.read(folder + "record.json")
            require(hashlib.sha256(raw).hexdigest() == row["record_sha256"], i, "record hash")
            r = json.loads(raw)
            require(
                r["rollout"] == i and r["updates"] == 2 * i and r["cursor_start"] == cursor,
                i,
                "cursor",
            )
            wanted = problem.primary(rows, i)
            primary += len(wanted)
            refills += int(r["parts"] > 1)
            group = []
            for k in range(r["parts"]):
                filename = f"part{k}.jsonl"
                payload = saved.read(folder + filename)
                require(
                    hashlib.sha256(payload).hexdigest() == r["files"][filename], i, "answer hash"
                )
                part = [json.loads(v) for v in payload.splitlines()]
                require([q["id"] for q in part] == [q["id"] for q in wanted], i, "input order")
                if k > 0:
                    extra += len(part)
                for sample in part:
                    require(len(sample["answers"]) == CFG["k"], i, "wrong group size")
                    src = bank[sample["id"]]
                    if tokenizer is not None:
                        prompt = tokenizer.apply_chat_template(
                            [{"role": "user", "content": src["question"]}],
                            add_generation_prompt=True,
                            tokenize=True,
                        )
                        require(prompt == sample["prompt"], i, "prompt tokens")
                    for answer in sample["answers"]:
                        tokens = answer["tokens"]
                        n = len(tokens)
                        require(
                            0 < n <= CFG["horizon"] and n + len(sample["prompt"]) <= CFG["context"],
                            i,
                            "token budget",
                        )
                        penalty = max(0, n - CFG["soft_start"]) / (
                            CFG["horizon"] - CFG["soft_start"]
                        )
                        require(
                            answer["score"] == (1 if answer["ok"] else -1) - penalty, i, "reward"
                        )
                        if tokenizer is not None:
                            text = tokenizer.decode(
                                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                            )
                            recomputed = problem.judge(
                                text, answer["reason"], src["answer"], tokens
                            )
                            require(answer == recomputed, i, "regrading")
                        answers += 1
                group.extend(part)
                wanted, cursor = problem.replenish(rows, group, cursor)
            require(not wanted and cursor == r["cursor_end"], i, "replenishment")
            tally = problem.tally(group)
            require(all(tally[k] == r[k] for k in tally), i, "mixed ids or counters")
            mixed += r["mixed"]
            for j, split in enumerate(problem.prepare_groups(group, i)):
                m = r["metrics"][j]
                u = updates[2 * i - 2 + j]
                require(len(split) == m["responses"] == int(u["有效回答数"]), i, "response count")
                require(
                    sum(len(x[1]) for x in split) == m["tokens"] == int(u["有效词元"]),
                    i,
                    "token count",
                )
                require(
                    m["lr"] == CFG["lr"][2 * i - 2 + j] == float(u["学习率"]), i, "learning rate"
                )
                used_tokens += m["tokens"]
            if i % 10 == 0:
                print(f"round {i:02d}: {answers} answers, {mixed} mixed groups", flush=True)
    print(
        json.dumps(
            dict(
                rounds=len(history),
                updates=len(updates),
                primary=primary,
                extra=extra,
                refill_rounds=refills,
                mixed=mixed,
                answers=answers,
                tokens_used=used_tokens,
                regraded=tokenizer is not None,
            )
        )
    )


if __name__ == "__main__":
    main()
