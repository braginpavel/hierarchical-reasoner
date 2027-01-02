"""Controlled trials. Configuration selection never reads test records."""

import argparse
import json
from dataclasses import asdict, replace
from statistics import mean, median

import torch

from reasoner.training.control import Setting, outcomes, run


def sweep():
    base = Setting()
    yield base
    for name, values in [
        ("lr", [0.001, 0.003]),
        ("coefficient", [2, 10]),
        ("temperature", [1, 4]),
        ("steps", [4, 16]),
        ("clip", [1e6]),
        ("critic", [0.0]),
    ]:
        for v in values:
            yield replace(base, **{name: v})
    menu = replace(base, head="menu", temperature=1)
    yield menu
    yield replace(menu, lr=0.001, coefficient=2)
    yield replace(menu, lr=0.003, coefficient=10)
    yield replace(menu, steps=4, lr=0.001, coefficient=2)


def develop(n):
    rows = []
    for s in sweep():
        records = [run(s, i, 1000 + i, probes=1, dev=True) for i in range(n)]

        def delta(k, records=records):
            return [outcomes(r, "R2")[k] - outcomes(r, "R1")[k] for r in records]

        fields = {
            "source": median(delta("source")),
            "related": mean(delta("related")),
            "specificity": mean(delta("specificity")),
        }
        # Predefined objective for the diagnostic, rewarding local learning and
        # discounting global action shifts. No selection on the 100 test cases.
        score = fields["source"] + fields["specificity"]
        summary = {
            k: mean(r["diagnostics"][k]["norm"] for r in records)
            for k in ("rl", "retro", "critic", "actor")
        }
        summary.update(
            {
                k: mean(r["diagnostics"][k] for r in records)
                for k in ("prefix_grad", "prefix_zero_tv", "rl_retro_cos")
            }
        )
        summary["update_cos"] = mean(r["r1_r2_update_cos"] for r in records)
        summary["clip_factor"] = mean(
            r["R2"]["steps"][0]["clip_factor"] for r in records
        )
        summary["shortest_mass"] = mean(
            r["R0"]["measurement"]["p"][
                r["diagnostics"]["lengths"].index(min(r["diagnostics"]["lengths"]))
            ]
            for r in records
        )
        rows.append({"setting": asdict(s), **fields, **summary, "score": score})
        print(json.dumps(rows[-1]), flush=True)
    return max(rows, key=lambda x: x["score"])["setting"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--develop", action="store_true")
    p.add_argument("--config")
    p.add_argument("--n", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.develop:
        print(json.dumps({"selected": develop(args.n or 9)}))
    else:
        s = Setting()
        if args.config:
            with open(args.config) as f:
                s = Setting(**json.loads(f.readlines()[-1])["selected"])
        for i in range(args.n or 100):
            print(json.dumps(run(s, i, 20000 + i)), flush=True)
