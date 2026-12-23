"""Inputs, reproducibility checks and the course reward interface."""

import hashlib
import json
import os
import re
import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("F160_DATA", REPO / "private")).resolve()
OUTPUT = Path(os.environ.get("F160_OUTPUT", REPO / "runs")).resolve()
SFT = Path(os.environ.get("F160_REBUILT_SFT", DATA / "SFT")).resolve()
PLAN = REPO / "config/recipe.json"
EVAL_PYTHON = Path(os.environ.get("F160_INFER_PYTHON", REPO / ".infer/bin/python")).absolute()
CFG = json.loads(PLAN.read_bytes())
MANIFEST = json.loads((REPO / "config/inputs.json").read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, records):
    with path.open("x", encoding="utf8", newline="\n") as f:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=f)


def check_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing external input: {path}")
    if digest(path) != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def stamp():
    files = [PLAN, REPO / "config/inputs.json", *sorted((REPO / "f160").glob("*.py"))]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def initial_files():
    """Require the original weights unless a newly trained SFT directory was chosen explicitly."""
    if not os.getenv("F160_REBUILT_SFT"):
        check_model("SFT", SFT)
        return MANIFEST["SFT"]
    check_file(SFT / "chat_template.jinja", MANIFEST["SFT"]["chat_template.jinja"])
    result = {f: digest(SFT / f) for f in MANIFEST["SFT"]}
    if result["model.safetensors"] == MANIFEST["F160"]["model.safetensors"]:
        raise ValueError("The final policy cannot serve as the supervised starting point.")
    print("Using a rebuilt SFT. SHA-256:", result["model.safetensors"], flush=True)
    return result


def check_model(label, folder):
    for name, expected in MANIFEST[label].items():
        check_file(folder / name, expected)


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O so integrity checks remain active.")
    for name, expected in MANIFEST["assets"].items():
        check_file(DATA / name, expected)
    rows = read(DATA / "train.jsonl")
    if not (
        len(rows) == CFG["main"] + CFG["reserve"] == len({r["id"] for r in rows})
        and CFG["updates"] == 2 * CFG["rounds"] == len(CFG["lr"]) == len(CFG["schedule"])
        and sum(CFG["schedule"]) == CFG["main"]
        and CFG["soft_start"] < CFG["horizon"] < CFG["context"]
        and CFG["minimum_mixed"] % 2 == 0
        and CFG["k"] == 4
    ):
        raise ValueError("Invalid F160 schedule or training records.")
    from collections import Counter

    by_batch = Counter(r["batch"] for r in rows)
    if [by_batch[i] for i in range(1, CFG["updates"] + 1)] != CFG["schedule"] or by_batch[0] != CFG[
        "reserve"
    ]:
        raise ValueError("Training order does not match the recipe.")
    return len(rows)


def _load(name, filename):
    path = DATA / filename
    check_file(path, MANIFEST["assets"][filename])
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _grading():
    # Use the exact externally supplied course parser. It is not redistributed here.
    math = _load("math_common", "evaluator/math_common.py")
    repeated = _load("_f160_repeat", "evaluator/repetition.py")
    scoring = _load("_f160_scoring", "scorer/evaluate.py")
    return math.all_boxed, repeated.first_loop, scoring.score


def first_loop(ids):
    return _grading()[1](ids)


NUM = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:/[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))?|\\(?:d|t)?frac\{[+-]?[0-9]+\}\{[+-]?[0-9]+\})"
)


def reward(text, reason, gold, loop):
    if loop:
        return -0.5
    if reason == "length":
        return -0.1
    parse, _, score = _grading()
    boxes = parse(text)
    if len(boxes) > 1:
        return -0.1
    if not boxes or text.count(r"\boxed") != 1:
        return 0.0
    value = boxes[0].strip()
    if value in ("None", r"\text{None}"):
        return float(gold == "None")
    return float(bool(NUM.fullmatch(value)) and gold != "None" and score(value, gold))
