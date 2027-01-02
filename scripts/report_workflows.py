"""Micro-averaged error counts and paired project-level success probabilities."""

import json
import sys
from statistics import mean


def summary(rows):
    results = {}
    grouped = {}
    for row in rows:
        arms = grouped.setdefault(row["source"], {})
        if row["arm"] in arms:
            raise ValueError("duplicate arm")
        arms[row["arm"]] = row
    for arms in grouped.values():
        if (
            set(arms) != set("ABCDS")
            or len({r["train_tokens"] for r in arms.values()}) != 1
            or len({r["before"]["success_probability"] for r in arms.values()}) != 1
            or len({arms[a]["teacher_calls"] for a in "CDS"}) != 1
        ):
            raise ValueError("unpaired")

    def ratio(a, b):
        return a / b if b else None

    for arm in "ABCDS":
        group = [v[arm] for v in grouped.values()]
        report = {
            "n": len(group),
            "before": mean(r["before"]["success_probability"] for r in group),
            "after": mean(r["after"]["success_probability"] for r in group),
        }
        for key in ("transfer", "transfer_per_1k_tokens", "transfer_per_second"):
            report[key] = mean(r[key] for r in group)
        for key in (
            "source_interactions",
            "source_tokens",
            "source_seconds",
            "train_tokens",
            "teacher_tokens",
            "teacher_calls",
            "train_seconds",
            "teacher_seconds",
            "targets",
        ):
            report[key] = sum(r[key] for r in group)
        results[arm] = report
        if arm == "A":
            continue

        def total(key, group=group):
            return sum(r["audit"][key] for r in group)

        for kind in ("strategy", "execution", "information"):
            hit, guessed, actual = map(
                sum, zip(*(r["audit"]["by_type"][kind] for r in group))
            )
            report[kind] = {
                "correct": hit,
                "predicted": guessed,
                "actual": actual,
                "precision": ratio(hit, guessed),
                "recall": ratio(hit, actual),
            }
        report.update(
            changes=total("changes"),
            false_revision_rate=ratio(total("false"), total("correct")),
            redundant_children=total("redundant"),
            alternative_quality=ratio(total("improved"), total("changes")),
            improves_success=ratio(total("success_improved"), total("changes")),
            brier=ratio(total("squared_error"), total("changes")),
        )
    results["max_teacher_ratio"] = max(
        max(arms[a]["teacher_tokens"] for a in "CDS")
        / min(arms[a]["teacher_tokens"] for a in "CDS")
        for arms in grouped.values()
    )
    if results["max_teacher_ratio"] > 1.05:
        raise ValueError("unmatched teacher budgets")

    def codes(arm):
        return [r["failure_type"] for r in arm["revisions"][:2]]

    results["shuffled_different_parent_pairs"] = sum(
        codes(arms["D"]) != codes(grouped[arms["S"]["donor"]]["D"])
        for arms in grouped.values()
    )
    for arm in "CS":
        results["D_minus_" + arm] = mean(
            arms["D"]["transfer"] - arms[arm]["transfer"] for arms in grouped.values()
        )
        results["D_changed_actions_vs_" + arm] = sum(
            x["proposed_alternative"] != y["proposed_alternative"]
            for arms in grouped.values()
            for x, y in zip(arms["D"]["revisions"], arms[arm]["revisions"], strict=True)
        )
    return results


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(summary(list(map(json.loads, f))), indent=2))
