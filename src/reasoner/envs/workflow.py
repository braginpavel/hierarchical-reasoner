"""Bounded causal workflows. No file, network, code or shell interface."""

import random
from dataclasses import dataclass
from math import ceil, log2

from .projects import FAMILIES, PROBE, choose
from .protocol import Observation

PLANS = (
    ("batch", "streaming", "partition"),
    ("pairwise", "index", "hash"),
    ("sequential", "parallel", "staged"),
)
LAYOUT = (
    ("packed", "ring", "shards"),
    ("scan", "sort", "buckets"),
    ("A_first", "B_first", "fork"),
)
SIZE = (
    ("buffer2", "buffer4", "buffer8"),
    ("page2", "page4", "page8"),
    ("one_slot", "two_slots", "three_slots"),
)
FINISH = (
    ("direct", "carry", "merge"),
    ("distinct", "count_runs", "count_keys"),
    ("release", "reserve", "checkpoint"),
)
REPAIR = ("CHOOSE commit", "CHOOSE recover")


@dataclass(frozen=True)
class Job:
    family: str
    seed: int
    transfer: bool = False
    budget: int = 13
    impossible: bool = False
    risk: float = 0.0
    # Optional fixture interventions. Never sent to a policy.
    mode: int | None = None
    flag: int | None = None

    def __post_init__(self):
        if (
            self.family not in FAMILIES
            or not 13 <= self.budget <= 32
            or not 0 <= self.risk <= 1
            or self.mode not in (0, 1, 2, 3, None)
            or self.flag not in (0, 1, None)
        ):
            raise ValueError("invalid bounded workflow")

    @property
    def id(self):
        key = (
            f"{self.family}-{self.seed}-{self.transfer}-{self.budget}-{self.impossible}"
        )
        if self.risk or self.mode is not None or self.flag is not None:
            key += f"-{self.risk}-{self.mode}-{self.flag}"
        return key


@dataclass(frozen=True)
class Spec:
    family: int
    parts: tuple[int, ...]
    flag: int
    duplicates: int
    impossible: bool
    risk: float
    extra: int

    @property
    def name(self):
        return FAMILIES[self.family]

    def notice(self):
        feature = ("columnar", "sorted", "B_precedes_A")[self.family]
        return f"parts={self.parts} {feature}={self.flag} duplicates={self.duplicates} outage_risk={self.risk} deadline_zero={int(self.impossible)}"


def generate(job):
    rng = random.Random(job.seed)
    parts = tuple(rng.randint(17, 26) for _ in range(2 if job.transfer else 1))
    flag = rng.randrange(2)
    dup = rng.randrange(2)
    mode = rng.choice((0, 1, 2, 3, 3, 3, 3))
    spec = Spec(
        FAMILIES.index(job.family),
        parts,
        flag if job.flag is None else job.flag,
        dup,
        job.impossible,
        job.risk,
        job.budget - 13,
    )
    return spec, mode if job.mode is None else job.mode, rng.random() < job.risk


def layout(spec, plan):
    # Existing shards permit reuse. Ordered inputs avoid the index sort.
    if spec.family == 0:
        return ((0, 1, 2), (2, 1, 0))[spec.flag][plan]
    if spec.family == 1:
        return ((0, 1, 2), (0, 0, 2))[spec.flag][plan]
    # Sequential orders work by dependency. Staging provisions the dependent
    # consumer first. Parallel forks prepare both before the barrier.
    return (spec.flag, 2, 1 - spec.flag)[plan]


def operation(spec, plan, size):
    width = 2 ** (size + 1)
    if spec.family == 0:
        if plan == 2:
            return 2
        return int(plan == 1 and any(x % width for x in spec.parts))
    if spec.family == 1:
        # A join must track matches across runs even when each run is unique.
        # Pairwise emits individual matches without building an aggregate.
        return plan if spec.duplicates or len(spec.parts) > 1 else 0
    # For single-chain staging a checkpoint lets the first cohort go. A
    # two-branch join needs a reserved team while the slower branch runs.
    if plan == 2 and len(spec.parts) > 1:
        return 1
    return (0, 1, 2)[plan]


def resources(spec, plan, lanes):
    """Peak storage/workers and ticks before optional profile and recovery."""
    n = sum(spec.parts)
    parts = len(spec.parts)
    width = 2 ** (lanes + 1)
    if spec.family == 0:
        peak = (n, 0, ceil(n / 2))[plan] + width * parts
        time = (2, sum(ceil(x / width) for x in spec.parts) * 5, ceil(n / width) + 4)[
            plan
        ]
    elif spec.family == 1:
        # Composite jobs cross-join runs instead of comparing within a run.
        comparisons = n * n if parts == 1 else spec.parts[0] * spec.parts[1]
        peak = (0, n, 3 * n + spec.duplicates * n)[plan] + width
        time = (
            comparisons,
            n * ceil(log2(n)) - (n if spec.flag else 0),
            n * (1 + spec.duplicates),
        )[plan]
    else:
        # Peak workers before a mid-job withdrawal. Staging releases a cohort
        # at the barrier. Two input branches require a downstream join.
        peak = (1, 9, 5)[plan] + lanes
        time = (3 * n, n, 2 * n)[plan] + (max(spec.parts) if parts > 1 else 0)
    return peak, time + max(0, 1 - lanes) * 4 + spec.extra


def capacity(spec, mode):
    if mode == 3:
        tight = [capacity(spec, j) for j in range(3)]
        return tuple(max(x) for x in zip(*tight))
    peak, time = resources(spec, mode, 1)
    return peak, 0 if spec.impossible else time + 2


def phase(spec, plan, stage, previous):
    """At each additional handoff, buffers/leases alternate with the last owner."""
    return (previous + plan + spec.parts[stage % len(spec.parts)]) % 2


def simulate(spec, mode, choices):
    """Pure terminal calculation used by the runner. No correction labels."""
    profile, plan, placement, lanes, finish, *tail = choices
    recovery = tail.pop()
    peak, ticks = resources(spec, plan, lanes)
    peak_limit, deadline = capacity(spec, mode)
    aligned = placement == layout(spec, plan)
    peak += int(not aligned)
    prior = lanes
    for i, hand in enumerate(tail):
        aligned &= hand == phase(spec, plan, i, prior)
        prior = hand
    expected = operation(spec, plan, lanes)
    defect = finish != expected
    ticks += int(profile == 0) + recovery
    if spec.family == 0:
        # Direct output loses straddling records. Partitioned output needs a
        # reduction. A missed merge requires rebuilding the intermediate table.
        if finish == 2 and plan != 2:
            peak += len(spec.parts)
        recoverable = plan != 2
    elif spec.family == 1:
        recoverable = plan != 0 and lanes >= 1
        if defect:
            ticks += spec.duplicates
    else:
        # The second window has fewer workers. Without a reservation or
        # checkpoint a dropped job must be relaunched on the remaining pool.
        late_limit = peak_limit - (0, 3, 2, 3)[mode]
        joining = int(plan == 2 and len(spec.parts) > 1)
        late_need = peak + joining - (0, 3, 2)[finish]
        recoverable = late_need <= late_limit + 1
        if late_need > late_limit:
            ticks += 2
    repaired = bool(recovery and recoverable)
    ok = (
        aligned
        and peak <= peak_limit
        and ticks <= deadline
        and (not defect or repaired)
    )
    return bool(ok), peak, ticks


def menus(spec):
    i = spec.family
    return [
        [PROBE, "CHOOSE skip"],
        choose(PLANS[i]),
        choose(LAYOUT[i]),
        choose(SIZE[i]),
        choose(FINISH[i]),
        *[choose(("reuse", "rotate")) for _ in range(spec.extra)],
        list(REPAIR),
    ]


class Workflow:
    record_predictions = True

    def reset(self, seed, task):
        self.spec, self.mode, self.outage = generate(task)
        self.index = 0
        self.actions = []
        self.schedule = [
            ["BEGIN " + task.family],
            *menus(self.spec)[:2],
            ["BEGIN implementation"],
            *menus(self.spec)[2:-1],
            ["END"],
            ["BEGIN recovery"],
            list(REPAIR),
            ["END"],
            ["END"],
            ["SUBMIT"],
        ]
        assert len(self.schedule) == task.budget
        return self.observe()

    def commands(self):
        return self.schedule[self.index].copy()

    def observe(self, feedback=""):
        s = self.spec
        i = self.index
        a = self.actions
        goal = s.name
        if i == 0:
            text = s.notice()
        elif i == 1:
            text = "profile costs 1 tick and .04 reward"
        elif i == 2:
            limits = capacity(s, self.mode) if a[0] == 0 else "unknown"
            costs = " ".join(
                f"{p}={resources(s, j, 1)}" for j, p in enumerate(PLANS[s.family])
            )
            text = f"nominal(space,time) {costs} limits={limits}"
        elif i < 4:
            text = "selected " + PLANS[s.family][a[1]]
        elif i == 4:
            text = "layout for " + PLANS[s.family][a[1]]
        elif i == 5:
            text = "allocate after " + LAYOUT[s.family][a[2]]
        elif i == 6:
            text = "finalize with " + SIZE[s.family][a[3]]
        elif i < 7 + s.extra:
            text = f"handoff {i - 7} previous={a[-1] if i > 7 else a[3]}"
        elif i <= 9 + s.extra:
            text = "output pending; recovery costs 1 tick and .02 reward"
        else:
            text = "settlement"
        return Observation(goal, text, feedback)

    def step(self, action):
        cmd = (action.verb + " " + action.argument).strip()
        menu = self.commands()
        selected = menu.index(cmd)
        if len(menu) > 1:
            self.actions.append(selected)
        self.index += 1
        done = self.index == len(self.schedule)
        feedback = ""
        score = reward = 0.0
        if done:
            ok, peak, ticks = simulate(self.spec, self.mode, self.actions)
            score = float(ok and not self.outage)
            limits = capacity(self.spec, self.mode)
            feedback = f"peak={peak} ticks={ticks} limits={limits} outage={int(self.outage)} success={int(score)}"
            reward = (
                2 * score - 1 - 0.04 * (self.actions[0] == 0) - 0.02 * self.actions[-1]
            )
        return (
            self.observe(feedback),
            reward,
            done,
            {"remaining": len(self.schedule) - self.index, "cost": 1, "score": score},
        )
