"""Reproduce F160 in three stages. All private files live outside the public sources."""

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

from f160.util import (
    CFG,
    DATA,
    EVAL_PYTHON,
    MANIFEST,
    OUTPUT,
    REPO,
    check_file,
    check_model,
    digest,
    read,
    verify,
)


def check_group(name):
    for file, h in MANIFEST[name].items():
        check_file(DATA / file, h)


def history():
    check_group("records")
    with (DATA / "history/rollouts.csv").open(encoding="utf-8-sig", newline="") as f:
        rollouts = list(csv.DictReader(f))
    with (DATA / "history/updates.csv").open(encoding="utf-8-sig", newline="") as f:
        updates = list(csv.DictReader(f))
    if len(rollouts) != CFG["rounds"] or len(updates) != CFG["updates"]:
        raise ValueError("Incomplete training history")
    for i, r in enumerate(rollouts):
        batch = updates[2 * i : 2 * i + 2]
        if not (
            int(r["rollout"]) == i + 1
            and int(r["mixed"]) >= CFG["minimum_mixed"]
            and int(r["main"]) == sum(CFG["schedule"][2 * i : 2 * i + 2])
            and sum(int(u["有效回答数"]) for u in batch) == int(r["mixed"]) * CFG["k"]
            and sum(int(u["有效词元"]) for u in batch) == int(r["update_tokens"])
        ):
            raise ValueError(f"Inconsistent rollout {i + 1}")
    for i, row in enumerate(updates):
        if int(row["更新序号"]) != i + 1 or not math.isclose(
            float(row["学习率"]), CFG["lr"][i], abs_tol=1e-15
        ):
            raise ValueError(f"Update {i + 1} does not match plan")
    print(
        "History:",
        len(rollouts),
        "rollouts,",
        len(updates),
        "updates,",
        sum(int(r["mixed"]) for r in rollouts),
        "mixed groups,",
        sum(int(r["extra"]) > 0 for r in rollouts),
        "rounds with replenishment",
    )


def audit():
    print("Verified training records:", verify())
    check_group("eval_set")
    check_group("upstream")
    history()
    dataset = read(DATA / "validation.jsonl")
    # Check every saved response against the same external parser and the ordered references.
    from f160.util import _grading

    parse, _, score = _grading()
    for record in sorted(MANIFEST["records"]):
        if not record.startswith("predictions/"):
            continue
        f = DATA / record
        rows = read(f)
        correct = 0
        for i, (ref, row) in enumerate(zip(dataset, rows, strict=True), 1):
            if (ref["question"], ref["answer"]) != (row["question"], row["answer"]):
                raise ValueError(f"Wrong prompt order: {f.name} row {i}")
            boxes = parse(row["completion"])
            result = bool(score(boxes[-1] if boxes else None, ref["answer"]))
            if result != row["correct"]:
                raise ValueError(f"Unexpected grade: {f.name} row {i}")
            correct += int(result)
        print(f"{f.parent.name:>4} {f.stem:<18} {correct}/{len(rows)} ({correct / len(rows):.1%})")
    print("Evaluation inputs and stored grades verified.")


def require_engine():
    if not EVAL_PYTHON.is_file():
        raise FileNotFoundError("Create .infer or set F160_INFER_PYTHON to the vLLM interpreter.")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["F160_DATA"] = str(DATA)
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    if os.getenv("F160_REBUILT_SFT"):
        os.environ["F160_REBUILT_SFT"] = str(Path(os.environ["F160_REBUILT_SFT"]).resolve())
    os.environ["F160_OUTPUT"] = str(OUTPUT)
    os.environ["F160_INFER_PYTHON"] = str(EVAL_PYTHON)
    subprocess.run(
        [
            str(EVAL_PYTHON),
            "-c",
            "import vllm, torch; assert vllm.__version__=='0.11.0' and torch.cuda.device_count()==1",
        ],
        check=True,
    )


def evaluate(model):
    check_group("eval_set")
    for file, h in MANIFEST["assets"].items():
        if file.startswith("evaluator/"):
            check_file(DATA / file, h)
    if model is None:
        model = DATA / "F160"
        check_model("F160", model)
    else:
        model = model.resolve()
        for name, h in MANIFEST["F160"].items():
            if name == "chat_template.jinja":
                check_file(model / name, h)
        if not (model / "model.safetensors").is_file():
            raise FileNotFoundError(model)
    print("Policy SHA-256", digest(model / "model.safetensors"))
    require_engine()
    for b in (1000, 128):
        out = OUTPUT / "eval" / str(b)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} already has files. Choose a fresh F160_OUTPUT.")
        subprocess.run(
            [
                str(EVAL_PYTHON),
                "-Bu",
                str(DATA / "evaluator/evaluate.py"),
                "--model",
                f"F={model}",
                "--set",
                f"public={DATA / 'validation.jsonl'}",
                "--chat-template",
                str(model / "chat_template.jinja"),
                "--output-dir",
                str(out),
                "--max-model-len",
                "9012",
                "--batch-size",
                str(b),
            ],
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(required=True, dest="command")
    cmd.add_parser(
        "audit", help="CPU: verify inputs, recompute archived grades and check update history"
    )
    cmd.add_parser(
        "check-model", help="CPU: verify all reference F160 weights, template and tokenizer files"
    )
    cmd.add_parser("check-train", help="CPU: verify training records and starting SFT weights")
    generate = cmd.add_parser("evaluate", help="GPU: fresh evaluation at both batch sizes")
    generate.add_argument(
        "--model",
        type=Path,
        help="Defaults to the reference F160. Supply ckpt-080 to assess a retraining.",
    )
    train = cmd.add_parser("train", help="GPU: train or resume from the last complete snapshot")
    train.add_argument(
        "--rounds",
        type=int,
        choices=[1, *range(10, 81, 10)],
        default=80,
        help="Stop after this total number of rollouts",
    )
    args = p.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "check-model":
        check_model("F160", DATA / "F160")
        print("Verified F160 weights, configuration, tokenizer and template.")
    elif args.command == "evaluate":
        evaluate(args.model)
    else:
        verify()
        from f160.util import initial_files

        initial_files()
        print("Verified training records and starting SFT.")
        if args.command == "check-train":
            return
        require_engine()
        os.environ["F160_ROUNDS"] = str(args.rounds)
        subprocess.run([sys.executable, "-Bu", "-m", "f160.train"], cwd=REPO, check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
