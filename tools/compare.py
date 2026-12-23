"""Compare saved pass@1 answers. No model, tokenizer or GPU required."""

import argparse
import json
import os
from pathlib import Path


def load(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def describe(rows):
    if not rows or any(
        type(r["correct"]) is not bool or type(r["pred_is_none"]) is not bool for r in rows
    ):
        raise ValueError("Missing rows or invalid boolean fields.")
    numeric = [r for r in rows if r["answer"] != "None"]
    ok = sum(r["correct"] for r in rows)
    num_ok = sum(r["correct"] for r in numeric)
    return {
        "n": len(rows),
        "correct": ok,
        "accuracy": ok / len(rows),
        "numeric_correct": num_ok,
        "insufficient_correct": ok - num_ok,
        "false_none": sum(r["pred_is_none"] for r in numeric),
    }


def keys(rows):
    return [(r["question"], r["answer"]) for r in rows]


def paired(before, after):
    if keys(before) != keys(after):
        raise ValueError("Reference answers, order or questions differ")
    old, new = describe(before), describe(after)
    gained = sum(not a["correct"] and b["correct"] for a, b in zip(before, after, strict=True))
    lost = sum(a["correct"] and not b["correct"] for a, b in zip(before, after, strict=True))
    return {"baseline": old, "candidate": new, "gained": gained, "lost": lost, "net": gained - lost}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("F160_DATA", Path(__file__).resolve().parents[1] / "private"))
        / "predictions",
    )
    parser.add_argument(
        "--candidate", type=Path, help="Use a new eval directory for the F160 files"
    )
    args = parser.parse_args()
    stats = {}
    sets = []
    for b in ["1000", "128"]:
        baseline = load(args.root / b / "RL_best__public.jsonl")
        candidate = load((args.candidate or args.root) / b / "F__public.jsonl")
        stats[b] = paired(baseline, candidate)
        if sets and keys(sets[0][0]) != keys(baseline):
            raise ValueError("Different inputs at the two batch sizes")
        sets.append([baseline, candidate])
    stats["both_correct"] = {
        k: sum(a["correct"] and b["correct"] for a, b in zip(sets[0][i], sets[1][i], strict=True))
        for i, k in enumerate(["baseline", "candidate"])
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
