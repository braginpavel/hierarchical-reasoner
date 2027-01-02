"""Reproduce the PR #4 paired accuracy diagnostic from scripts/adapt.py output."""

import json
import sys
from collections import Counter


def counts(rows):
    keys = ["R0", "R1", "R2", "R3", "R4", "R5"]
    return {
        "pairs": len(rows) * 10,
        **{k: sum(round(10 * r[k]["paired"]) for r in rows) for k in keys},
        "oracle_key": sum(round(10 * r["oracle_key"]) for r in rows),
    }


def summary(records):
    rows = [r for r in records if "trial" in r]
    if not rows or len({r["trial"] for r in rows}) != len(rows):
        raise ValueError("need unique source episodes")
    return {
        "by_seed": {
            i: counts([r for r in rows if r["seed"] == i])
            for i in sorted(Counter(r["seed"] for r in rows))
        },
        "total": counts(rows),
    }


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(summary(list(map(json.loads, f))), indent=2))
