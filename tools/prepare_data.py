"""Deterministically regenerate the ordered queue and disjoint reserve using external inputs."""

import argparse
import gzip
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

SEED = 719160
ROOT = Path(__file__).resolve().parents[1]


def paths(data):
    rl = data / "upstream/data/rl"
    return {
        "v3": rl / "train_v3_RL.jsonl",
        "v4": rl / "train_v4_RL.jsonl",
        "batches": rl / "batches.jsonl",
        "public": data / "validation.jsonl",
        "sft_dev": data / "upstream/data/sft/dev.jsonl.gz",
        "eval": data / "filters/reserved.json",
        **{k: data / "filters" / (k + ".jsonl") for k in ["dev", "probe", "check"]},
    }


def rows(files, key):
    path = files[key]
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(q):
    return " ".join(q.lower().split())


def mask(q):
    return re.sub(r"\d+", "#", norm(q))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def describe(data):
    return {
        "n": len(data),
        "unique_qids": len({r["qid"] for r in data}),
        "unique_prompts": len({norm(r["question"]) for r in data}),
        "unique_sources": len({s for r in data for s in r["sources"]}),
        "none": sum(r["answer"] == "None" for r in data),
        "banks": dict(Counter(r["bank"] for r in data)),
    }


def build(files):
    historic = json.loads(files["eval"].read_bytes())
    reserved = set(map(norm, historic["questions"]))
    sources = set(historic["sources"])
    masked = set()
    for label, n in [
        ("dev", 240),
        ("probe", 120),
        ("check", 672),
        ("sft_dev", 267),
        ("public", 1000),
    ]:
        hold = rows(files, label)
        assert len(hold) == n
        for r in hold:
            reserved.add(norm(r["question"]))
            masked.add(mask(r["question"]))
            if label != "public":
                sources.add(r["src"] if "src" in r else r["source_id"])

    banks = {}
    union = {}
    for name, n in [("v3", 5141), ("v4", 7413)]:
        data = rows(files, name)
        banks[name] = {r["qid"]: r for r in data}
        assert len(data) == len(banks[name]) == n
        for k, r in banks[name].items():
            assert r["source_ids"] and r["question"].strip() and isinstance(r["answer"], str)
            if k in union:
                before = union[k][1]
                assert before["question"] == r["question"] and before["answer"] == r["answer"]
                assert set(before["source_ids"]) == set(r["source_ids"])
            union[k] = name, r  # prefer v4 in the reserve when both copies match
    assert len(union) == len({norm(r["question"]) for _, r in union.values()}) == 7417

    excluded = {}
    for k, (_, r) in union.items():
        why = []
        if k in historic["flagged"]:
            why.append("flagged")
        if set(r["source_ids"]) & sources:
            why.append("source")
        if norm(r["question"]) in reserved:
            why.append("exact")
        if mask(r["question"]) in masked:
            why.append("masked")
        if why:
            excluded[k] = why

    def item(k, bank, batch, pos):
        r = banks[bank][k]
        return dict(
            id=f"b{batch:03d}-{pos:02d}-{k}" if batch else "reserve-" + k,
            qid=k,
            question=r["question"],
            answer=r["answer"],
            sources=r["source_ids"],
            batch=batch,
            bank=bank,
        )

    batches = rows(files, "batches")
    assert len(batches) == 160
    main = []
    used = set()
    removed = []
    sizes = []
    for i, batch in enumerate(batches, 1):
        assert batch["batch"] == i
        start = len(main)
        for j, qid in enumerate(batch["qids"], 1):
            used.add(qid)
            if qid in excluded:
                removed.append(dict(batch=i, position=j, qid=qid, reasons=excluded[qid]))
                continue
            main.append(item(qid, batch["bank"], i, j))
        sizes.append(len(main) - start)
    spare_ids = sorted(set(union) - used - set(excluded))
    random.Random(SEED).shuffle(spare_ids)
    spare = [item(k, union[k][0], 0, 0) for k in spare_ids]
    all_rows = main + spare
    assert len(main) + len(removed) == 5110 and len(used) == 4637
    assert len({q["id"] for q in all_rows}) == len(all_rows)
    assert {q["qid"] for q in all_rows} == set(union) - set(excluded)
    assert not {q["qid"] for q in spare} & used
    assert not {s for q in all_rows for s in q["sources"]} & sources
    assert not {norm(q["question"]) for q in all_rows} & reserved
    assert not {mask(q["question"]) for q in all_rows} & masked
    encoded = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in all_rows
    )

    return encoded, {
        "main": describe(main),
        "reserve": describe(spare),
        "removed": len(removed),
        "sha256": sha(encoded),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(os.environ.get("F160_DATA", ROOT / "private"))
    )
    parser.add_argument(
        "--write", type=Path, help="Write a new file instead of checking the archived file"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Please enable integrity checks by running without -O.")
    raw, stats = build(paths(args.data))
    expected = json.loads((ROOT / "config/inputs.json").read_bytes())["assets"]["train.jsonl"]
    if stats["sha256"] != expected:
        raise ValueError("Reconstructed queue differs from reference")
    if args.write:
        with args.write.open("xb") as f:
            f.write(raw)
    elif (args.data / "train.jsonl").read_bytes() != raw:
        raise ValueError("Archived queue differs from reconstruction")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
