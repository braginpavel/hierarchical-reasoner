"""Resample complete test episodes within seed. Never resample individual orders."""

import json
import sys
from statistics import mean

import torch

from reasoner.envs.conditions import RESERVED


def gate(data):
    return (
        data["paired"] >= 0.80 and data["fresh"] >= 0.80 and data["loss"] <= 0.01 + 1e-8
    )


def group(rows, repeats):
    if not rows:
        raise ValueError("empty stratum")
    rng = torch.Generator().manual_seed(415)
    indices = []
    for seed in sorted({r["seed"] for r in rows}):
        which = torch.tensor([i for i, r in enumerate(rows) if r["seed"] == seed])
        indices.append(
            which[torch.randint(len(which), (repeats, len(which)), generator=rng)]
        )
    idx = torch.cat(indices, 1)
    # Bootstrap multiplicities permit one matrix product for all matched measures.
    weights = torch.zeros(repeats, len(rows), dtype=torch.float64)
    weights.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float64))
    weights /= len(rows)

    def summarize(matrix):
        ci = (weights @ matrix).quantile(
            torch.tensor([0.025, 0.975], dtype=torch.double), dim=0
        )
        return [
            [float(v), *bounds.tolist()]
            for v, bounds in zip(matrix.mean(0), ci.T, strict=True)
        ]

    arms = sorted(set.intersection(*(set(r["metrics"]) for r in rows)))
    arms.remove("frozen")
    arms.insert(0, "frozen")
    estimates = {}
    arrays = {}
    calibration = {}
    for arm in arms:
        example = rows[0]["metrics"][arm]
        fields = list(example)
        data = torch.tensor(
            [[r["metrics"][arm][k] for k in fields] for r in rows], dtype=torch.double
        )
        if arm != "frozen":
            fields.append("loss")
            loss = arrays["frozen"]["unaffected"] - data[:, fields.index("unaffected")]
            data = torch.cat((data, loss[:, None]), dim=1)
        arrays[arm] = dict(zip(fields, data.T, strict=True))
        estimates[arm] = dict(zip(fields, summarize(data), strict=True))
        if "trigger" in fields:
            conf = arrays[arm]["confidence"]
            # Exact ties receive fractional credit for uniform tie-breaking.
            buckets = (conf * 10).long().clamp_max(9)
            gap = conf - arrays[arm]["trigger"]
            calibration[arm] = sum(
                abs(float(gap[buckets == i].sum())) for i in range(10)
            ) / len(rows)
    differences = {}
    contrasts = [("one_learned", "one_symbolic")]
    if "active_learned" in arms:
        for method in ["symbolic", "learned"]:
            contrasts.extend(
                [
                    ("active_" + method, "random_" + method),
                    ("active_" + method, "one_" + method),
                ]
            )
        contrasts.append(("active_learned", "active_symbolic"))
    for left, right in contrasts:
        keys = ["paired", "fresh", "unaffected", "trigger", "action_brier"]
        delta = torch.stack([arrays[left][k] - arrays[right][k] for k in keys], 1)
        differences[left + "-" + right] = dict(zip(keys, summarize(delta), strict=True))
    return {
        "n": len(rows),
        "learned_first_pass": {
            "mean_mass_on_eliminated": mean(
                r["learned_contradicted_mass"] for r in rows
            ),
            "eliminated_top": sum(r["learned_top_history_matches"] > 0 for r in rows),
            "eliminated_single_top": sum(
                r["learned_top_history_matches"] > 0 and r["learned_top_size"] == 1
                for r in rows
            ),
        },
        "methods": estimates,
        "differences": differences,
        "trigger_ece": calibration,
    }


def report(rows, repeats=5000):
    if len({r["trial"] for r in rows}) != len(rows):
        raise ValueError("duplicate source")
    identifiable = [r for r in rows if r["survivors"] == 1]
    ambiguous = [r for r in rows if r["survivors"] > 1]
    if any(tuple(r["condition"]) not in RESERVED for r in identifiable):
        raise ValueError("unexpected identifiable trigger")

    def point(cases):
        if not cases:
            raise ValueError("insufficient identifiable failures in a seed or pair")
        metrics = {}
        for arm in cases[0]["metrics"]:
            metrics[arm] = {
                k: mean(r["metrics"][arm][k] for r in cases)
                for k in ("paired", "fresh", "unaffected")
            }
            metrics[arm]["loss"] = (
                metrics["frozen"]["unaffected"] - metrics[arm]["unaffected"]
            )
        return {"n": len(cases), "metrics": metrics}

    per_seed = {
        s: point([r for r in identifiable if r["seed"] == s])
        for s in sorted({r["seed"] for r in rows})
    }
    conditions = {}
    for pair in RESERVED:
        subset = [r for r in identifiable if tuple(r["condition"]) == pair]
        conditions[str(pair)] = {
            s: point([r for r in subset if r["seed"] == s]) for s in per_seed
        }
    return {
        "n": len(rows),
        "excluded": sum(r["excluded"] for r in rows),
        "controls_with_novel_pair": sum(r["novel_controls"] for r in rows),
        "all_trigger_values_familiar": sum(
            r["all_trigger_values_familiar"] for r in rows
        ),
        "all": group(rows, repeats),
        "identifiable": group(identifiable, repeats),
        "ambiguous": group(ambiguous, repeats),
        "ambiguous_pair": group([r for r in ambiguous if r["kind"] == "pair"], repeats),
        "single": group([r for r in ambiguous if r["kind"] == "single"], repeats),
        "identifiable_by_seed": per_seed,
        "identifiable_by_condition": conditions,
        "go": {
            arm: len(per_seed) >= 3
            and all(sum(r["seed"] == seed for r in rows) >= 100 for seed in per_seed)
            and all(gate(g["metrics"][arm]) for g in per_seed.values())
            and all(
                gate(g["metrics"][arm])
                for by_seed in conditions.values()
                for g in by_seed.values()
            )
            for arm in per_seed[next(iter(per_seed))]["metrics"]
        },
        "extra_identified": {
            k: sum(r["extra"][k]["survivors"] == 1 for r in ambiguous)
            for k in ("active", "random")
        },
        "total_cpu_s": sum(r["total_cpu_s"] for r in rows),
        "cpu_ms_per_episode": {
            k: 1000 * mean(r["cpu_s"][k] for r in rows if k in r["cpu_s"])
            for k in sorted({k for r in rows for k in r["cpu_s"]})
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with open(sys.argv[1]) as f:
        print(json.dumps(report(list(map(json.loads, f))), indent=2))
