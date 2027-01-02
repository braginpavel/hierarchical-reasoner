"""Competence-gated one-experience treatment comparison."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from reasoner.training.adaptation import competent, experiment
from reasoner.training.contextual import Student
from reasoner.training.foundation import evaluate


def select(rows):
    # Fixed development objective. Penalize harm beyond the retention tolerance.
    def score(c):
        return mean(
            r[f"R5_{c}"]["specificity"]
            - r["R1"]["specificity"]
            + min(0.0, r[f"R5_{c}"]["retention"] - r["R1"]["retention"] + 0.01)
            for r in rows
        )

    return max((0.1, 1.0, 10.0), key=score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--development",
        type=Path,
        help="frozen coefficient selection from the development run",
    )
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dev = args.development is None
    coefficients = [0.1, 1.0, 10.0]
    if not dev:
        with args.development.open() as f:
            records = list(map(json.loads, f))
        if (
            not records
            or records[-1].get("split") != "dev"
            or "selected" not in records[-1]
        ):
            raise ValueError("need a completed development run")
        dev_rows = [r for r in records if "trial" in r]
        if not dev_rows or records[-1]["selected"] != select(dev_rows):
            raise ValueError("coefficient disagrees with development records")
        coefficients = [records[-1]["selected"]]
    split = "dev" if dev else "test"
    records = []
    for seed in args.seeds:
        student = Student("M1", seed)
        student.load_state_dict(
            torch.load(args.weights / f"M1-{seed}-full-16.pt", weights_only=True)
        )
        metrics = evaluate(student, split)
        print(
            json.dumps(
                dict(gate=competent(metrics), seed=seed, split=split, **metrics)
            ),
            flush=True,
        )
        if not competent(metrics):
            continue
        for row in experiment(
            student, seed, args.n or (12 if dev else 100), coefficients, dev
        ):
            print(json.dumps(row), flush=True)
            if dev:
                records.append(row)
    if dev and records:
        print(json.dumps({"split": "dev", "selected": select(records)}))


if __name__ == "__main__":
    main()
