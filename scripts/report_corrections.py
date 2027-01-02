"""Paired percentile intervals, sampling sources and retaining all nested probes."""

import json
import sys
from collections import Counter
from statistics import mean

import torch

from reasoner.training.control import outcomes


def diagnostics(rows):
    initial = [r["diagnostics"] for r in rows]
    norms = {}
    for key in ("actor", "critic", "rl", "retro", "wrong"):
        norms[key] = mean(d[key]["norm"] for d in initial)
    return {
        "mean_gradient_norms": norms,
        "mean_retro_norm_by_module": {
            name: mean(d["retro"]["modules"][name] for d in initial)
            for name in initial[0]["retro"]["modules"]
        },
        "negative_rl_retro": sum(d["rl_retro_cos"] < 0 for d in initial),
        **{
            key: mean(d[key] for d in initial)
            for key in ("prefix_grad", "prefix_zero_tv", "rl_retro_cos")
        },
        **{
            key: mean(r[key] for r in rows)
            for key in ("r1_r2_update_cos", "r2_r3_update_cos")
        },
        "mean_first_clip_factor": mean(
            r["R2"]["steps"][0]["clip_factor"] for r in rows
        ),
        "mean_update_norms": {
            arm: mean(r[arm]["update_norm"] for r in rows)
            for arm in ("R1", "R2", "R3", "R4")
        },
    }


def costs(rows):
    totals = {
        key: sum(r[key] for r in rows)
        for key in ("interactions", "teacher_tokens", "shared_tokens", "shared_seconds")
    }
    for arm in ("R1", "R2", "R3", "R4"):
        totals[arm] = {
            key: sum(r[arm][key] for r in rows)
            for key in ("train_tokens", "eval_tokens", "train_seconds", "eval_seconds")
        }
    return totals


def report(rows, repeats=5000):
    torch.set_num_threads(1)
    n = len(rows)
    if (
        not n
        or len({r["seed"] for r in rows}) != n
        or len({r["task"] for r in rows}) != n
    ):
        raise ValueError("need unique source episodes")
    for r in rows:
        if r["setting"] != rows[0]["setting"] or {
            r["original"],
            r["correct"],
            r["wrong"],
        } != {0, 1, 2}:
            raise ValueError("mixed settings or invalid negative control")
        for arm in ("R1", "R2", "R3", "R4"):
            if (
                len(r[arm]["steps"]) != r["setting"]["steps"]
                or r[arm]["train_tokens"] != r["R1"]["train_tokens"]
            ):
                raise ValueError("unmatched update budgets")
    indices = torch.randint(n, (repeats, n), generator=torch.Generator().manual_seed(7))

    def summarize(x):
        def stats(t):
            return torch.stack(
                (t.mean(-1), t.quantile(0.5, dim=-1), (t > 0).double().mean(-1)), dim=-1
            )

        sample = stats(x[indices])
        ci = sample.quantile(torch.tensor([0.025, 0.975], dtype=torch.double), dim=0)
        return {
            k: [v.item(), *bounds.tolist()]
            for k, v, bounds in zip(
                ["mean", "median", "wins"], stats(x), ci.T, strict=True
            )
        }

    measures = {
        arm: [outcomes(r, arm) for r in rows] for arm in ["R0", "R1", "R2", "R3", "R4"]
    }
    summary = {
        "n": n,
        "diagnostics": diagnostics(rows),
        "costs": costs(rows),
        "means": {
            arm: {k: mean(m[k] for m in entries) for k in entries[0]}
            for arm, entries in measures.items()
        },
        "settings": rows[0]["setting"],
        "excluded_successes": sum(r["excluded_successes"] for r in rows),
        "balance": Counter(r["family"] + "/" + r["kind"] for r in rows),
    }
    summary["source_R2_minus_R1_by_step"] = []
    for step in range(rows[0]["setting"]["steps"]):

        def prob(r, arm, step=step):
            record = r[arm]
            m = (record if step + 1 == len(record["steps"]) else record["steps"][step])[
                "measurement"
            ]
            return m["p"][r["correct"]]

        summary["source_R2_minus_R1_by_step"].append(
            summarize(
                torch.tensor(
                    [prob(r, "R2") - prob(r, "R1") for r in rows], dtype=torch.double
                )
            )
        )
    for left, right in [("R2", "R1"), ("R2", "R3"), ("R4", "R0")]:
        summary[left + "-" + right] = {
            k: summarize(
                torch.tensor(
                    [
                        a[k] - b[k]
                        for a, b in zip(measures[left], measures[right], strict=True)
                    ],
                    dtype=torch.double,
                )
            )
            for k in measures[left][0]
        }
    return summary


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        print(json.dumps(report(list(map(json.loads, source))), indent=2))
