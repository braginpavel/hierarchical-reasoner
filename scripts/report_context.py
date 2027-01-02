"""Paired source-level inference. Each row represents one complete failed experience."""

import argparse
import json
from statistics import mean

import torch

from reasoner.training.adaptation import competent


def read(paths):
    data = []
    for path in paths:
        with open(path) as f:
            data.extend(map(json.loads, f))
    return data


def foundation(records):
    out = {}
    for r in records:
        name = f"{r['mode']}-{r['ablation']}-{r['width']}"
        if r["examples"] != 10000:
            continue
        values = out.setdefault(name, {})
        if r["seed"] in values:
            raise ValueError("duplicate final checkpoint")
        values[r["seed"]] = r
    return {
        name: dict(
            seeds=list(values),
            passed=[s for s, r in values.items() if competent(r)],
            parameters=next(iter(values.values()))["parameters"],
            **{
                k: mean(r[k] for r in values.values())
                for k in (
                    "accuracy",
                    "memory",
                    "current",
                    "complete",
                    "composition",
                    "correct_probability",
                    "entropy",
                    "ece",
                    "relevant_tv",
                    "irrelevant_tv",
                    "noise_agreement",
                    "train_tokens",
                    "train_seconds",
                )
            },
        )
        for name, values in out.items()
    }


def paired(rows, repeats):
    # Keep model seeds fixed and resample whole source episodes within seed.
    rng = torch.Generator().manual_seed(7001)
    groups = [
        [i for i, r in enumerate(rows) if r["seed"] == seed]
        for seed in sorted({r["seed"] for r in rows})
    ]
    indices = torch.cat(
        [
            torch.tensor(g)[torch.randint(len(g), (repeats, len(g)), generator=rng)]
            for g in groups
        ],
        1,
    )
    result = {"n": len(rows)}
    for arm, base in (
        ("R2", "R1"),
        ("R5", "R1"),
        ("R4", "R1"),
        ("R3", "R1"),
        ("R2", "R3"),
        ("R5", "R3"),
        ("R5", "R2"),
    ):
        fields = list(rows[0][arm])
        diffs = torch.tensor(
            [[r[arm][key] - r[base][key] for key in fields] for r in rows],
            dtype=torch.double,
        )
        fields.append("wins")
        diffs = torch.cat([diffs, (diffs[:, [fields.index("local")]] > 0).double()], 1)
        means = diffs[indices].mean(1)
        limits = means.quantile(torch.tensor([0.025, 0.975], dtype=torch.double), dim=0)
        result[arm + "-" + base] = {
            k: [float(v), *interval.tolist()]
            for k, v, interval in zip(fields, diffs.mean(0), limits.T, strict=True)
        }
    return result


def selection(records):
    rows = [r for r in records if "trial" in r]
    return {
        "selected": records[-1]["selected"],
        "n": len(rows),
        "vs_rl": {
            arm: {k: mean(r[arm][k] - r["R1"][k] for r in rows) for k in rows[0][arm]}
            for arm in ("R2", "R5_0.1", "R5_1.0", "R5_10.0")
        },
    }


def summarize(records, repeats=5000):
    gates = {r["seed"]: r for r in records if "gate" in r}
    rows = [r for r in records if "trial" in r]
    if len({r["trial"] for r in rows}) != len(rows) or not rows:
        raise ValueError("need distinct failed sources")
    for r in rows:
        gate = gates[r["seed"]]
        if (
            not competent(gate)
            or gate["split"] != "test"
            or r["interactions"] != 1
            or r["reward"] != -1
            or {r["action"], r["target"], r["wrong"]} != {0, 1, 2}
        ):
            raise ValueError("invalid trial")
    overall = paired(rows, repeats)

    def by(field):
        return {
            key: paired([r for r in rows if r[field] == key], repeats)
            for key in sorted({r[field] for r in rows})
        }

    seeds = by("seed")
    criteria = {}
    for arm in ["R2", "R5"]:
        delta = overall[arm + "-R1"]
        checks = {
            "local": delta["wins"][0] >= 0.8,
            "related": delta["related"][0] >= 0.03,
            "specificity": delta["specificity"][0] >= 0.03,
            "positive_lower": delta["specificity"][1] > 0,
            "retention": delta["retention"][0] >= -0.01,
            "better_than_wrong": overall[arm + "-R3"]["related"][0] > 0,
            "consistent": all(
                all(
                    data[arm + "-R1"][k][0] > 0
                    for k in ("local", "related", "specificity")
                )
                and data[arm + "-R3"]["related"][0] > 0
                for data in seeds.values()
            ),
        }
        criteria[arm] = {**checks, "go": all(checks.values())}
    return {
        "gates": gates,
        "criteria": criteria,
        "overall": overall,
        "by_seed": seeds,
        "by_family": by("family"),
        "means": {
            arm: {k: mean(r[arm][k] for r in rows) for k in rows[0][arm]}
            for arm in ["R0", "R1", "R2", "R3", "R4", "R5"]
        },
        "costs": {
            arm: {
                k: sum(r["cost"][arm][k] for r in rows)
                for k in rows[0]["cost"][arm]
                if k != "coefficient"
            }
            for arm in rows[0]["cost"]
        },
        "coefficient": rows[0]["cost"]["R5"]["coefficient"],
        "excluded": sum(r["excluded"] for r in rows),
        "source_confidence": mean(r["source_confidence"] for r in rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--foundation", nargs="+", required=True)
    p.add_argument("--trials", required=True)
    p.add_argument("--selection", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                "foundation": foundation(read(args.foundation)),
                "adaptation": summarize(read([args.trials])),
                "selection": selection(read([args.selection])),
            },
            indent=2,
        )
    )
