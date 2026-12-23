"""Shared DAPO scoring and invariant checks used by training and independent replay."""

import json
import os
import random
import statistics

from .util import CFG, first_loop, reward


def stamped(path, x):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def obj(f):
    return json.loads(f.read_bytes())


def judge(text, reason, gold, ids):
    loop = first_loop(ids) is not None
    ok = reward(text, reason, gold, loop) == 1.0
    extra = max(
        0.0, min(1.0, (len(ids) - CFG["soft_start"]) / (CFG["horizon"] - CFG["soft_start"]))
    )
    shaped = (1.0 if ok else -1.0) - extra
    return dict(tokens=ids, reason=reason, loop=loop, ok=ok, score=shaped)


def hits(r):
    return sum(a["ok"] for a in r["answers"])


def eligible(r):
    return 0 < hits(r) < CFG["k"]


def prepare_groups(recs, j):
    groups = [r for r in recs if eligible(r)]
    assert len(groups) >= CFG["minimum_mixed"]
    random.Random(CFG["seed"] + j).shuffle(groups)
    splits = [[], []]
    for i, r in enumerate(groups):
        vals = [a["score"] for a in r["answers"]]
        assert len(vals) == CFG["k"]
        sd = statistics.stdev(vals)
        assert sd > 0
        av = statistics.mean(vals)
        for a in r["answers"]:
            splits[i % 2].append((r["prompt"], a["tokens"], (a["score"] - av) / (sd + 1e-6)))
    return splits


def tally(rs):
    ans = [a for r in rs for a in r["answers"]]
    n = [hits(r) for r in rs]
    return dict(
        groups=len(rs),
        answers=len(ans),
        ok=sum(n),
        mixed=sum(eligible(r) for r in rs),
        all_wrong=n.count(0),
        all_right=n.count(CFG["k"]),
        tokens=sum(len(a["tokens"]) for a in ans),
        soft=sum(len(a["tokens"]) > CFG["soft_start"] for a in ans),
        loops=sum(a["loop"] for a in ans),
        at_limit=sum(a["reason"] == "length" for a in ans),
        used_ids=[r["id"] for r in rs if eligible(r)],
    )


def primary(rows, j):
    return [q for q in rows if q["batch"] in (2 * j - 1, 2 * j)]


def replenish(rows, records, cursor):
    # Never reuse answers. Reserve prompts cycle only if all distinct reserves have been sampled.
    k = CFG["minimum_mixed"] - sum(eligible(r) for r in records)
    if k <= 0:
        return [], cursor
    sz = min(48, max(10, 3 * k))
    reserve = rows[CFG["main"] :]
    assert len(reserve) == CFG["reserve"] and all(not r["batch"] for r in reserve)
    used = {q["id"] for q in records}
    used_q = {q["question"] for q in rows if q["id"] in used}
    used_s = {s for q in rows if q["id"] in used for s in q["sources"]}
    extra = []
    stop = cursor + len(reserve)
    while len(extra) < sz and cursor < stop:
        r = reserve[cursor % len(reserve)]
        cursor += 1
        if r["question"] in used_q or used_s.intersection(r["sources"]):
            continue
        used_s.update(r["sources"])
        used_q.add(r["question"])
        extra.append(r)
    assert extra
    return extra, cursor
