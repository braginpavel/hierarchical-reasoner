"""Finite project programs. The policy sees only observations and command menus."""

import random
from dataclasses import dataclass
from math import ceil, log2

from .protocol import Action, Observation

FAMILIES = ("processing", "algorithms", "allocation")
PROBE = "CALL profile"


@dataclass(frozen=True)
class Project:
    family: str
    seed: int
    transfer: bool = False
    budget: int = 9
    impossible: bool = False

    def __post_init__(self):
        if self.family not in FAMILIES or not 9 <= self.budget <= 32:
            raise ValueError("use a known family and a budget of 9–32")

    @property
    def id(self):
        return f"{self.family}-{int(self.impossible)}-{'composite' if self.transfer else 'single'}-{self.seed}-{self.budget}"


@dataclass(frozen=True)
class Check:
    condition: str
    options: tuple[str, ...]
    valid: tuple[bool, ...]


@dataclass(frozen=True)
class Workload:
    description: str
    strategies: tuple[str, str]
    costs: tuple[tuple[int, int], tuple[int, int]]
    limits: tuple[int, int]
    checks: tuple[Check, ...]

    def fits(self, i):
        return all(a <= b for a, b in zip(self.costs[i], self.limits))


def processing(rng, composite, count):
    sizes = [rng.randint(17, 45) for _ in range(2 if composite else 1)]
    n = sum(sizes)
    costs = ((n, 1), (8, sum(ceil(s / 4) for s in sizes)))
    checks = []
    for i in range(count):
        if i % 2 == 0:
            # One buffer per open source on a shared bus.
            capacity = rng.choice([2, 4, 8]) * len(sizes)
            checks.append(
                Check(
                    f"bus={capacity} lanes={len(sizes)} fill bus exactly",
                    ("chunk_2", "chunk_4", "chunk_8"),
                    tuple(k * len(sizes) == capacity for k in (2, 4, 8)),
                )
            )
        else:
            width = rng.choice([3, 4, 5])
            # Held out: boundaries restart at each file, not just at total length.
            partial = sum(s % width for s in sizes)
            exact = rng.choice([True, False])
            target = n if exact else n - partial
            checks.append(
                Check(
                    f"files={sizes} frame={width} target_rows={target}",
                    ("keep_tail", "drop_tail"),
                    (target == n, target == n - partial),
                )
            )
    return f"files={sizes}", ("batch", "streaming"), costs, checks


def algorithms(rng, composite, count):
    runs = [rng.randint(14, 24) for _ in range(2 if composite else 1)]
    n = sum(runs)
    # Pair comparisons vs building a sorted index. Two runs require a cross join.
    costs = ((1, n * n if not composite else runs[0] * runs[1]), (n, n * ceil(log2(n))))
    checks = []
    for i in range(count):
        if i % 2 == 0:
            asc = bool(rng.randrange(2))
            checks.append(
                Check(
                    "return " + ("minimum" if asc else "maximum") + " first",
                    ("ascending", "descending"),
                    (asc, not asc),
                )
            )
        else:
            left = rng.randint(2, 5)
            right = rng.randint(2, 5) if composite else 1
            total = left * right
            target = rng.choice([1, total, min(left, right)])
            checks.append(
                Check(
                    f"duplicate groups={left}x{right} expected_matches={target}",
                    ("distinct", "all_pairs", "zip_pairs"),
                    (target == 1, target == total, target == min(left, right)),
                )
            )
    return (
        ("join" if composite else "deduplicate") + f" runs={runs}",
        ("pairwise", "indexed"),
        costs,
        checks,
    )


def allocation(rng, composite, count):
    jobs = [rng.randint(2, 8) for _ in range(2)]
    # Fork/join has a mandatory barrier before the final dependent job.
    barrier = rng.randint(2, 6) if composite else 0
    costs = ((1, sum(jobs) + barrier), (2, max(jobs) + barrier))
    checks = []
    for i in range(count):
        if i % 2 == 0:
            deadline = rng.choice([jobs[0], sum(jobs)]) + barrier
            checks.append(
                Check(
                    f"A={jobs[0]} B={jobs[1]} barrier={barrier} A due={deadline} prefer B first if feasible",
                    ("A_first", "B_first"),
                    (deadline < sum(jobs) + barrier, deadline >= sum(jobs) + barrier),
                )
            )
        else:
            retries = rng.randint(0, 2)
            checks.append(
                Check(
                    f"transient failures={retries} reserve minimum retries",
                    ("retry_0", "retry_1", "retry_2"),
                    tuple(retries == k for k in range(3)),
                )
            )
    return f"jobs={jobs} barrier={barrier}", ("serial", "parallel"), costs, checks


def generate(task):
    rng = random.Random(task.seed)
    make = dict(zip(FAMILIES, (processing, algorithms, allocation)))[task.family]
    description, strategies, costs, checks = make(rng, task.transfer, task.budget - 7)
    # Both strategies have distinct Pareto costs. Tighten one of the resources.
    limits = costs[rng.randrange(2)] if not task.impossible else (0, 0)
    return Workload(description, strategies, costs, limits, tuple(checks))


def choose(names):
    return ["CHOOSE " + s for s in names]


class Projects:
    def reset(self, seed, task):
        self.work = generate(task)
        self.task = task
        self.left = task.budget
        self.stage = "open"
        self.profiled = False
        self.plan = None
        self.implementation = []
        return self.observe()

    def commands(self):
        if self.stage == "plan":
            return choose(self.work.strategies) + ([] if self.profiled else [PROBE])
        if self.stage == "configure":
            return choose(self.work.checks[len(self.implementation)].options)
        return {
            "open": ["BEGIN " + self.task.family],
            "enter": ["BEGIN implementation"],
            "leave": ["END"],
            "close": ["END"],
            "submit": ["SUBMIT"],
            "done": [],
        }[self.stage]

    def observe(self, feedback=""):
        w = self.work
        goal = f"{self.task.family} {w.description} actions_left={self.left}"
        text = self.stage
        if self.stage == "plan":
            costs = " ".join(
                f"{name}={cost}" for name, cost in zip(w.strategies, w.costs)
            )
            limits = w.limits if self.profiled else "unknown"
            text = f"(space,time) {costs} limits={limits}"
        elif self.stage == "configure":
            text = (
                w.strategies[self.plan]
                + " "
                + w.checks[len(self.implementation)].condition
            )
        return Observation(goal, text, feedback)

    def step(self, action: Action):
        command = (action.verb + " " + action.argument).strip()
        if command not in self.commands():
            raise ValueError("illegal project action")
        self.left -= 1
        score = 0.0
        feedback = ""
        if self.stage == "plan":
            if command == PROBE:
                self.profiled = True
            else:
                self.plan = self.work.strategies.index(action.argument)
                self.stage = "enter"
        elif self.stage == "configure":
            check = self.work.checks[len(self.implementation)]
            self.implementation.append(check.options.index(action.argument))
            if len(self.implementation) == len(self.work.checks):
                self.stage = "leave"
        elif self.stage == "submit":
            w = self.work
            passed = [
                check.valid[x]
                for check, x in zip(w.checks, self.implementation, strict=True)
            ]
            score = float(w.fits(self.plan) and all(passed))
            feedback = f"used={w.costs[self.plan]} limits={w.limits} checks_passed={sum(passed)}/{len(passed)} success={int(score)}"
            self.stage = "done"
        else:
            self.stage = {
                "open": "plan",
                "enter": "configure",
                "leave": "close",
                "close": "submit",
            }[self.stage]
        done = self.stage == "done"
        # Negative terminal feedback gives REINFORCE a signal even for zero successes.
        reward = 2 * score - 1 if done else 0.0
        return (
            self.observe(feedback),
            reward,
            done,
            {"remaining": self.left, "cost": 1, "score": score},
        )
