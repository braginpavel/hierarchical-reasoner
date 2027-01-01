"""Opt-in historical Toy regression baseline only. See retrospective for teachers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Revision:
    decision_id: int
    evidence: tuple[int, ...]
    alternative: str
    applicability: str
    uncertainty: float


def reflect(episode):
    """Conservative diagnostic teacher. Never infer a hidden program from its score."""
    revisions = []
    last = episode.steps[-1]
    if last.info.get("score", 0) < 1:
        for row in episode.steps:
            if (
                "CALL test" in row.menu
                and row.menu[row.action].startswith(("STOP", "SUBMIT"))
                and row.decision_id + 2 < episode.budget
                and row.decision_id
                and episode.steps[row.decision_id - 1]
                .menu[episode.steps[row.decision_id - 1].action]
                .startswith("WRITE")
            ):
                revisions.append(
                    Revision(
                        row.decision_id,
                        (last.decision_id,),
                        "CALL test",
                        "after a write, with budget to test and submit",
                        0.4,
                    )
                )
    return revisions
