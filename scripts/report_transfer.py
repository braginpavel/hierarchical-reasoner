"""Aggregate complete paired JSONL trials. Keep infeasible-source runs separate."""

import json
import sys
from statistics import mean

from reasoner.training.project_evaluation import benchmark


def summarize(records):
    pairs = {}
    for row in records:
        key = (row["seed"], row["family"])
        arms = pairs.setdefault(key, {})
        if row["arm"] in arms:
            raise ValueError(f"duplicate arm for {key}")
        arms[row["arm"]] = row
    for arms in pairs.values():
        if set(arms) != set("ABCD") or any(
            r["source"] != arms["A"]["source"] or r["before"] != arms["A"]["before"]
            for r in arms.values()
        ):
            raise ValueError("unpaired sources or checkpoints")
    summary = {}
    for arm in "ABCD":
        rows = [arms[arm] for arms in pairs.values()]
        report = {
            "trials": len(rows),
            "attempts": sum(r["attempts"] for r in rows),
            "before": mean(r["before"]["solvable_accuracy"] for r in rows),
            "after": mean(r["after"]["solvable_accuracy"] for r in rows),
            "transfer": mean(r["transfer"] for r in rows),
            "impossible_success": mean(r["after"]["impossible_success"] for r in rows),
            "targets": sum(r["targets"] for r in rows),
        }
        for field in (
            "train_tokens",
            "teacher_tokens",
            "train_seconds",
            "teacher_seconds",
            "source_interactions",
            "source_tokens",
        ):
            report[field] = sum(r[field] for r in rows)
        if all("probability_delta" in r for r in rows):
            report["probability_delta"] = mean(r["probability_delta"] for r in rows)
        if arm != "A":
            for metric in (
                "precision",
                "recall",
                "type_accuracy",
                "alternative_accuracy",
                "false_revision_rate",
                "brier",
            ):
                values = [
                    r["audit"][metric] for r in rows if r["audit"][metric] is not None
                ]
                report[metric] = mean(values) if values else None
                report[metric + "_n"] = len(values)
        summary[arm] = report
    return summary


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        rows = [json.loads(line) for line in source]
    output = {"baselines": benchmark()}
    for flag in (False, True):
        group = [r for r in rows if r["source_impossible"] == flag]
        if group:
            output["impossible" if flag else "solvable"] = summarize(group)
    print(json.dumps(output, indent=2))
