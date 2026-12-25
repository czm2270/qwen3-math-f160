"""Reconstruct the paired curriculum from training-only profiles and IDs."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from tools.features import features


@dataclass(frozen=True)
class Prompt:
    kind: str
    sources: frozenset
    template: str
    mixed: int
    words: int
    tokens: int


def kind(answer):
    if answer == "None":
        return "none"
    if "/" in answer:
        return "frac"
    return "dec" if "." in answer else "int"


def profile(row, frozen, history):
    """Count non-unanimous four-answer groups, not total correct answers."""
    qid = row["qid"]
    cues = features(row["question"])
    hits = frozen[qid]["hits"] + [history[k][qid][0] for k in ("F", "B")]
    return Prompt(
        kind(row["answer"]), frozenset(row["sources"]), cues["template"],
        sum(0 < count < 4 for count in hits), cues["words"], frozen[qid]["tokens"],
    )


def cost(a, b, distance):
    """Original matching weights for difficulty, length, generation budget and position."""
    return (abs(a.mixed - b.mixed) + abs(a.words - b.words) / 24
            + abs(a.tokens - b.tokens) / 1100 + distance / 110)


def paired_order(rows, frozen, history):
    """Swap numeric slots without moving missing-condition or review prompts."""
    rounds = defaultdict(list)
    sources = defaultdict(list)
    features_by_slot = {}
    for i, row in enumerate(rows):
        if not 0 < row["batch"] <= 140:
            continue
        rounds[(row["batch"] - 1) // 2].append(i)
        features_by_slot[i] = profile(row, frozen, history)
        for src in row["sources"]:
            sources[src].append(i)

    index = {i: j for j, slots in rounds.items() for i in slots}
    targets = {}
    protected = set()
    for source, slots in sources.items():
        missing = [i for i in slots if features_by_slot[i].kind == "none"]
        numeric = [i for i in slots if features_by_slot[i].kind != "none"]
        if missing and numeric:
            targets[source] = missing, numeric
            protected.update(slots)

    order = list(range(len(rows)))
    used = set()
    swaps = defaultdict(int)

    def stable_key(source):
        return hashlib.sha256(("g7d22|" + source).encode()).digest()

    for source in sorted(targets, key=stable_key):
        missing, numeric = targets[source]
        choices = []
        for m in missing:
            target = index[m]
            if swaps[target] >= 6:
                continue
            for i in numeric:
                if i in used or index[i] == target:
                    continue
                x = features_by_slot[i]
                if any(x.template == features_by_slot[order[z]].template
                       for z in rounds[target] if z != m):
                    continue
                for j in rounds[target]:
                    y = features_by_slot[j]
                    if j in protected or j in used or y.kind != x.kind:
                        continue
                    others = (features_by_slot[order[z]] for z in rounds[index[i]] if z != i)
                    if any(y.template == p.template or y.sources & p.sources for p in others):
                        continue
                    choices.append((cost(x, y, abs(target - index[i])), i, j))
        if choices:
            _, i, j = min(choices)
            order[i], order[j] = order[j], order[i]
            swaps[index[j]] += 1
            used.update((i, j))
    return [rows[i]["qid"] for i in order], sum(swaps.values())
