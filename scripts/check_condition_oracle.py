"""Reconstruct oracle decisions directly from the correct public resource field."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from reasoner.envs.conditions import World, other
from reasoner.training.condition_fit import load_solver
from reasoner.training.condition_study import score


@torch.no_grad()
def audit(model, rows):
    fields = Counter()
    for r in rows:
        world = World("test", r["episode"], r["seed"])
        queries = world.queries(world.source(r["excluded"]))
        applies = torch.tensor([world.applies(q.flags) for q in queries])
        requests = [
            replace(q.case, field=other(q.case.field)) if switch else q.case
            for q, switch in zip(queries, applies, strict=True)
        ]
        # Bypass memory, candidate weights and distribution mixing entirely.
        p = model(model.prepare(requests))[0].exp()
        labels = world.labels(queries)
        for k, value in score(p, labels, applies).items():
            if abs(value - r["metrics"]["oracle"][k]) > 1e-6:
                raise ValueError(f"oracle mismatch on trial {r['trial']} for {k}")
        for i in (p.argmax(1) != torch.tensor(labels)).nonzero().flatten().tolist():
            fields[requests[i].field] += 1
    return {"orders": 40 * len(rows), "mistakes_by_required_field": fields}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.trials.open() as f:
        rows = list(map(json.loads, f))
    print(
        json.dumps(
            {
                seed: audit(
                    load_solver(args.weights, seed),
                    [r for r in rows if r["seed"] == seed],
                )
                for seed in sorted({r["seed"] for r in rows})
            },
            indent=2,
        )
    )
