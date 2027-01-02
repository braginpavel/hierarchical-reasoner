"""Short, auditable work orders used only for the correction experiment."""

import random
import re
from dataclasses import dataclass

from .projects import FAMILIES
from .protocol import Observation

KINDS = ("strategy", "execution", "information")
PLANS = (
    ("batch", "streaming", "partition"),
    ("pairwise", "index", "hash"),
    ("sequential", "parallel", "staged"),
)
SETTING = (
    ("buffer2", "buffer4", "buffer8"),
    ("unique", "pairs", "zip"),
    ("retry0", "retry1", "retry2"),
)
PROBES = (
    ("ram", "size", "width"),
    ("order", "duplicates", "ram"),
    ("workers", "deadline", "faults"),
)


@dataclass(frozen=True)
class Order:
    seed: int
    family: str
    kind: str
    requirement: int
    style: str = "source"
    budget: int = 4

    @property
    def id(self):
        return f"{self.style}-{self.family}-{self.seed}"

    @property
    def transfer(self):
        return self.style != "source"

    def card(self):
        i = FAMILIES.index(self.family)
        rng = random.Random(self.seed)
        n = self.requirement
        tag = rng.randrange(10000, 99999)
        if self.kind == "strategy":
            # Three public resource tradeoffs. Exactly one satisfies both bounds.
            menu = ["CHOOSE " + s for s in PLANS[i]]
            low, mid, high = (
                rng.randrange(1, 4),
                rng.randrange(4, 7),
                rng.randrange(7, 10),
            )
            costs = [(high, low), (mid, mid), (low, high)]
            x, y = costs[n]
            if self.style == "control":
                costs = [(a, b) for b, a in costs]
                x, y = costs[n]
            rule = (
                "costs=" + ",".join(f"{a}/{b}" for a, b in costs) + f" limits={x}/{y}"
            )
        elif self.kind == "execution":
            menu = ["CHOOSE " + s for s in SETTING[i]]
            rule = f"required={((2, 4, 8), ('distinct', 'cartesian', 'matched'), (0, 1, 2))[i][n]}"
        else:
            menu = ["CALL " + s for s in PROBES[i]]
            rule = "missing=" + PROBES[i][n]
        if self.style == "related":
            if self.kind == "execution" and i != 1:
                val = int(rule.split("=")[1])
                part = rng.randint(0, val)
                rule = f"required={part}+{val - part}"
            elif self.kind == "execution":
                rule = "join semantics=" + rule.split("=")[1]
            elif self.kind == "information":
                rule = "already inspected=" + ",".join(
                    k for j, k in enumerate(PROBES[i]) if j != n
                )
            else:
                rule = rule.replace("limits=", "combined capacity=")
        # Related cases use a two-stage work order, controls use the same
        # vocabulary in a maintenance task needing a different action.
        desc = {"source": "run", "related": "merge then run", "control": "maintenance"}[
            self.style
        ]
        return Observation(f"{desc} {tag}", rule), menu


class Fixture:
    def reset(self, seed, task):
        self.task = task
        self.i = 0
        self.card, self.menu = task.card()
        return Observation(task.family, task.kind)

    def commands(self):
        return [["BEGIN work"], self.menu, ["END"], ["SUBMIT"]][self.i]

    def step(self, action):
        if self.i == 1:
            self.chosen = self.menu.index(f"{action.verb} {action.argument}")
        self.i += 1
        done = self.i == 4
        score = float(done and self.chosen == self.task.requirement)
        status = "passed" if score else "failed"
        obs = (
            self.card
            if self.i == 1
            else Observation("order", status if done else "queued")
        )
        return (
            obs,
            2 * score - 1 if done else 0.0,
            done,
            {"score": score, "remaining": 4 - self.i, "cost": 1},
        )


def public_correction(observed, menu, outcome):
    """Diagnostic teacher reads only the visible order and failed submission."""
    if "failed" not in outcome:
        raise ValueError("requires a failed order")
    rule = observed.split("Output ")[1].splitlines()[0]
    if rule.startswith("costs="):
        nums = list(map(int, re.findall(r"\d+", rule)))
        feasible = [
            i
            for i in range(3)
            if nums[i * 2] <= nums[-2] and nums[i * 2 + 1] <= nums[-1]
        ]
        (target,) = feasible
        return target
    if rule.startswith("missing="):
        return menu.index("CALL " + rule.split("=")[1])
    key = rule.split("=")[1]
    command = {"distinct": "unique", "cartesian": "pairs", "matched": "zip"}.get(key)
    if not command:
        command = ("retry" if "retry" in menu[0] else "buffer") + key
    return menu.index("CHOOSE " + command)
