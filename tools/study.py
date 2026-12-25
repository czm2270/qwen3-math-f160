"""Rebuild the public study from private training receipts. Never print row contents."""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from f160.util import CFG, DATA, MANIFEST, check_file, read
from tools.compare import keys, paired
from tools.curriculum import paired_order

SUMMARY = ROOT / "results/study.json"
POOL_SHA = "085ef759c0d01f120b06c7b4ae28cd8b58a908fe30ec5c21c69a764e4819d0b2"
FULL = "g7_full_20261219"
SEEDS = {
    781016: (FULL, "g7_d22_paired"),
    927103: ("g7_d21_base927103", "g7_d22_paired927103"),
    341103: ("g7_d21_base341103", "g7_d22_paired341103"),
}
BATCH = ("1000", "128")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def paired_sources(rows):
    """Count sources only in the initial 140 batches, before the review phase."""
    kinds = defaultdict(set)
    for row in rows:
        if 0 < row["batch"] <= 140:
            for source in row["sources"]:
                kinds[source].add(row["answer"] == "None")
    return {s for s, values in kinds.items() if len(values) == 2}


def exposure(scheduled, used, seed, step):
    """Mirror prepare_groups: shuffle whole groups, then alternate between updates."""
    groups = list(used)
    random.Random(seed + step).shuffle(groups)
    present = paired_sources(scheduled)
    mixed = paired_sources(used)
    together = paired_sources(groups[::2]) | paired_sources(groups[1::2])
    require(together <= mixed <= present, "inconsistent source pairing")
    return present, mixed, together


def load_runs(path):
    """Read a small allowlist from the L20 tar stream without unpacking it."""
    names = {name for pair in SEEDS.values() for name in pair}
    wanted = {"g7_algo_20261222/history.json", "g7_rescreen_20261220/profiles.json"}
    for run in names:
        wanted.update(f"{run}/{p}" for p in (
            "verified.json", "trial/plan.json", "trial/train.jsonl", "trial/problem.py"
        ))
        for j in range(1, CFG["rounds"] + 1):
            wanted.add(f"{run}/results/round-{j:03d}/record.json")
    models = {run: ("F" if run == FULL else "R") for run in names}
    models.update(g7_alt_20261220="H", g7_focal_20261220="K", g7_rescreen_20261220="R")
    for run, model in models.items():
        for batch in BATCH:
            wanted.add(f"{run}/eval/{batch}/{model}__public.jsonl")
    wanted.update(f"g7_muon_restart_20261219/full_{m}/{m}__public.jsonl" for m in "GT")
    blobs = {}
    with tarfile.open(path, "r|gz", bufsize=1024 * 1024) as tf:
        for entry in tf:
            if not entry.name.startswith("runs/"):
                continue
            key = entry.name[5:]
            if key not in wanted:
                continue
            require(entry.isfile() and key not in blobs and entry.size <= 32 * 1024**2,
                    "bad member: " + key)
            blobs[key] = tf.extractfile(entry).read()
    require(set(blobs) == wanted, f"missing {len(wanted - blobs.keys())} L20 artifacts")
    return blobs


def trace_run(blobs, run, seed):
    """Follow each scheduled occurrence to the actual update, across 80 rounds."""
    prefix = run + "/"
    plan_data = blobs[prefix + "trial/plan.json"]
    plan = json.loads(plan_data)
    receipt = json.loads(blobs[prefix + "verified.json"])
    raw_train = blobs[prefix + "trial/train.jsonl"]
    code = blobs[prefix + "trial/problem.py"]
    require(plan["seed"] == seed and sha(plan_data) == receipt["plan"], run + ": plan")
    require(sha(raw_train) == plan["hashes"]["train.jsonl"], run + ": train")
    require(sha(code) == plan["hashes"]["problem.py"] and
            code == blobs[FULL + "/trial/problem.py"], run + ": modified split logic")
    rows = lines(raw_train)
    index = {r["id"]: r for r in rows}
    require(len(index) == len(rows) == CFG["main"] + CFG["reserve"], run + ": bank")
    require(len(receipt["rounds"]) == CFG["rounds"], run + ": incomplete history")
    sources = [set(), set(), set()]
    updated = set()
    extras = mixed = 0
    for j, ref in enumerate(receipt["rounds"], 1):
        raw = blobs[prefix + f"results/round-{j:03d}/record.json"]
        require(sha(raw) == ref["sha"], f"{run}: receipt {j}")
        rec = json.loads(raw)
        ids = rec["used_ids"]
        require(rec["rollout"] == j and rec["updates"] == j * 2 and
                len(ids) == len(set(ids)) == rec["mixed"], f"{run}: group IDs {j}")
        batch = (2*j - 1, 2*j)
        group = [q for q in rows if q["batch"] in batch]
        used = [index[i] for i in ids]
        require(len(group) == rec["primary"] and all(
            not q["batch"] or q["batch"] in batch for q in used
        ), f"{run}: off-schedule primary {j}")
        for seen, now in zip(sources, exposure(group, used, seed, j), strict=True):
            seen.update(now)
        updated.update(q["qid"] for q in used)
        extras += rec["extra"]
        mixed += rec["mixed"]
    require((extras, mixed) == (receipt["totals"]["extra"], receipt["totals"]["mixed"]),
            run + ": total mismatch")
    stats = dict(zip(("scheduled", "mixed_pairs", "same_update"), map(len, sources), strict=True))
    stats.update(extra=extras, distinct_updated=len(updated), mixed=mixed)
    return rows, stats


def item(row):
    return row["qid"], row["question"], row["answer"], tuple(row["sources"])


def same_curriculum(a, b):
    """Swapping slots may change primary order, but not contents, counts or reserve order."""
    def queues(rows):
        return (Counter(item(q) for q in rows if q["batch"]),
                [item(q) for q in rows if not q["batch"]])
    require(queues(a) == queues(b), "changed training content or reserve order")


def pool_lineage(pool, rows, root):
    """Match all imported fields before counting any contribution."""
    with zipfile.ZipFile(pool) as z:
        payload = z.read("train_g7_5000.jsonl")
    require(sha(payload) == POOL_SHA, "different candidate pool")
    original = {q["qid"]: q for q in lines(payload)}
    v4 = "upstream/data/rl/train_v4_RL.jsonl"
    check_file(root / v4, MANIFEST["upstream"][v4])
    overlap = [q for q in read(root / v4) if q["qid"] in original]
    require(all(q == original[q["qid"]] for q in overlap), "v4 content mismatch")
    imported = {q["qid"] for q in overlap}
    relevant = [q for q in rows if q["qid"] in original]
    require(imported == {q["qid"] for q in relevant}, "v4 to F160 mismatch")
    for q in relevant:
        src = original[q["qid"]]
        require(item(q)[1:] == (src["question"], src["answer"], tuple(src["source_ids"])),
                "training content mismatch")
    mask = lambda s: re.sub(r"\d+(?:[.,:/]\d+)*", "#", " ".join(s.lower().split()))
    return {
        "pool": len(original), "sources": len({s for q in original.values() for s in q["source_ids"]}),
        "masks": len({mask(q["question"]) for q in original.values()}),
        "multi_condition": sum(k.startswith("G7L") for k in original),
        "in_v4": len(imported), "main": sum(bool(q["batch"]) for q in relevant),
        "reserve": sum(not q["batch"] for q in relevant),
    }, imported


def history(rows, imported, root):
    """Link observations to the pool, counting occurrences and actual update membership."""
    h = root / "history"
    with (h / "rollouts.csv").open(encoding="utf-8-sig", newline="") as f:
        logs = list(csv.DictReader(f))
    require(len(logs) == CFG["rounds"], "round count")
    index = {r["id"]: r for r in rows}
    counts = Counter()
    by_round = []
    with zipfile.ZipFile(h / "rollouts.zip") as z:
        for j, log in enumerate(logs, 1):
            prefix = f"round-{j:03d}/"
            data = z.read(prefix + "record.json")
            require(sha(data) == log["record_sha256"], "history mismatch")
            rec = json.loads(data)
            ids = []
            for k in range(rec["parts"]):
                name = f"part{k}.jsonl"
                payload = z.read(prefix + name)
                require(sha(payload) == rec["files"][name], "rollout part mismatch")
                role = "reserve" if k else "main"
                for sample in lines(payload):
                    q = index[sample["id"]]
                    require(bool(q["batch"]) == (k == 0), "incorrect queue")
                    answers = sample["answers"]
                    require(len(answers) == CFG["k"], "answer count")
                    used = 0 < sum(a["ok"] for a in answers) < len(answers)
                    if used:
                        ids.append(q["id"])
                    if q["qid"] in imported:
                        counts[role + "_sampled"] += 1
                        counts[role + "_used"] += int(used)
            require(ids == rec["used_ids"], "effective groups mismatch")
            by_round.append({k: int(log[k]) for k in (
                "rollout", "main", "main_mixed", "extra", "extra_mixed", "update_tokens"
            )})
    return by_round, dict(counts)


def rebuild(root, pool, l20):
    for path, expected in MANIFEST["records"].items():
        check_file(root / path, expected)
    check_file(root / "train.jsonl", MANIFEST["assets"]["train.jsonl"])
    rows = read(root / "train.jsonl")
    lineage, imported = pool_lineage(pool, rows, root)
    rounds, hits = history(rows, imported, root)
    lineage.update(hits)
    blobs = load_runs(l20)
    schedule, swaps = paired_order(
        rows, json.loads(blobs["g7_rescreen_20261220/profiles.json"]),
        json.loads(blobs["g7_algo_20261222/history.json"]),
    )
    require(swaps == 221, "number of swaps")
    baseline, candidate, comparisons = {}, {}, {}
    for batch in BATCH:
        path = root / "predictions" / batch
        baseline[batch] = read(path / "RL_best__public.jsonl")
        candidate[batch] = read(path / "F__public.jsonl")
        comparisons[batch] = paired(baseline[batch], candidate[batch])
        require(blobs[f"{FULL}/eval/{batch}/F__public.jsonl"] ==
                (path / "F__public.jsonl").read_bytes(), "local and L20 outputs differ")
    require(keys(baseline["1000"]) == keys(baseline["128"]), "input order across batches")
    comparisons["both_correct"] = {
        k: sum(x["correct"] and y["correct"] for x, y in zip(
            pred["1000"], pred["128"], strict=True))
        for k, pred in (("baseline", baseline), ("candidate", candidate))
    }
    def score(name, batch):
        return paired(baseline[batch], lines(blobs[name]))["candidate"]["correct"]

    def scores(run, symbol="R"):
        return [score(f"{run}/eval/{b}/{symbol}__public.jsonl", b) for b in BATCH]

    ablations = {
        "G40": [score("g7_muon_restart_20261219/full_G/G__public.jsonl", "1000")],
        "T40": [score("g7_muon_restart_20261219/full_T/T__public.jsonl", "1000")],
        "H160": scores("g7_alt_20261220", "H"),
        "K160": scores("g7_focal_20261220", "K"),
        "R160": scores("g7_rescreen_20261220"),
    }
    trials = []
    for seed, (control, variant) in SEEDS.items():
        a, old = trace_run(blobs, control, seed)
        b, new = trace_run(blobs, variant, seed)
        same_curriculum(rows, a)
        same_curriculum(a, b)
        require([q["qid"] for q in rows] == [q["qid"] for q in a], "control order")
        require(schedule == [q["qid"] for q in b], "reconstructed paired order")
        require(all(u["batch"] == v["batch"] == w["batch"]
                    for u, v, w in zip(rows, a, b, strict=True)), "batch sizes")
        old["correct"] = scores(control, "F" if control == FULL else "R")
        new["correct"] = scores(variant)
        trials.append(dict(seed=seed, control=old, paired=new))
    check_file(root / "recheck/F__public.jsonl", MANIFEST["records"]["predictions/1000/F__public.jsonl"])
    return dict(lineage=lineage, rounds=rounds, comparisons=comparisons,
                variants=ablations, matched_seeds=trials)


def summarize(study):
    """Check internal consistency and calculate counts from the public aggregates."""
    seq = study["rounds"]
    require([r["rollout"] for r in seq] == list(range(1, CFG["rounds"] + 1)), "round order")
    for r in seq:
        for name in ("main", "extra"):
            require(0 <= r[name + "_mixed"] <= r[name], "invalid mixed count")
        require((r["main_mixed"] < CFG["minimum_mixed"]) == (r["extra"] > 0),
                "wrong replenishment decision")
        require(r["main_mixed"] + r["extra_mixed"] >= CFG["minimum_mixed"], "short update")
    total = {k: sum(r[k] for r in seq) for k in seq[0] if k != "rollout"}
    require(total["main"] == CFG["main"], "primary volume")
    total["answers"] = (total["main"] + total["extra"]) * CFG["k"]
    total["mixed"] = total["main_mixed"] + total["extra_mixed"]
    total["refill_rounds"] = sum(r["extra"] > 0 for r in seq)
    line = study["lineage"]
    require(line["main"] + line["reserve"] == line["in_v4"] <= line["pool"], "pool counts")
    require(line["main"] == line["main_sampled"] and line["reserve_sampled"] <= total["extra"],
            "pool sampling")
    require(all(0 <= line[q + "_used"] <= line[q + "_sampled"] for q in ("main", "reserve")),
            "effective pool counts")
    results = study["comparisons"]
    n = results["1000"]["baseline"]["n"]
    for batch in BATCH:
        row = results[batch]
        for key in ("baseline", "candidate"):
            x = row[key]
            require(x["numeric_correct"] + x["insufficient_correct"] == x["correct"]
                    and x["n"] == n and x["accuracy"] == x["correct"] / n, "score components")
        require(row["candidate"]["correct"] - row["baseline"]["correct"]
                == row["net"] == row["gained"] - row["lost"], "paired score")
    trials = study["matched_seeds"]
    require([t["seed"] for t in trials] == list(SEEDS), "missing seed")
    ref = trials[0]["control"]
    require(ref["extra"] == total["extra"] and ref["mixed"] == total["mixed"] and
            ref["correct"] == [results[b]["candidate"]["correct"] for b in BATCH], "control")
    for t in trials:
        for x in (t["control"], t["paired"]):
            require(0 <= x["same_update"] <= x["mixed_pairs"] <= x["scheduled"], "pair counts")
            require(len(x["correct"]) == 2 and all(0 <= k <= n for k in x["correct"]), "seed scores")
    delta = [100 * (sum(t["paired"]["correct"]) - sum(t["control"]["correct"])) / (2 * n)
             for t in trials]
    return {**total, "net_correct": [results[b]["net"] for b in BATCH],
            "seed_deltas_pp": delta, "mean_delta_pp": round(sum(delta) / len(delta), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, help="Original 5,000-candidate zip")
    ap.add_argument("--l20", type=Path, help="L20 run receipts (tar.gz)")
    ap.add_argument("--data", type=Path, default=DATA, help="Course input directory")
    ap.add_argument("--write", type=Path, help="Write a new aggregate file instead of comparing it")
    args = ap.parse_args()
    if bool(args.pool) != bool(args.l20) or (args.write and not args.pool):
        ap.error("Rebuilding requires both --pool and --l20")
    if args.pool:
        study = rebuild(args.data, args.pool, args.l20)
        if not args.write:
            require(study == json.loads(SUMMARY.read_bytes()), "different study")
    else:
        study = json.loads(SUMMARY.read_bytes())
    result = summarize(study)
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as out:
            json.dump(study, out, indent=2)
            out.write("\n")
    print("Rebuilt from receipts" if args.pool else "Checked public aggregates")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
