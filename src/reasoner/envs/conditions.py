"""Public catalog simulator with one private rule per independent episode."""

import random
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, product

from .context import FIELDS, FORMS, MODES, NOISE, NUMBERS, Case, match, names
from .fixtures import FAMILIES, KINDS

SINGLES = tuple((i,) for i in range(6))
PAIRS = tuple(combinations(range(6), 2))
CANDIDATES = SINGLES + PAIRS
RESERVED = ((0, 1), (2, 3), (4, 5))
FLAGS = tuple(product(range(3), repeat=6))


def other(field):
    return FIELDS[1 - FIELDS.index(field)]


@dataclass(frozen=True)
class Order:
    case: Case
    flags: tuple[int, ...]


@dataclass(frozen=True)
class Receipt:
    order: Order
    action: int
    settled: str

    @property
    def switched(self):
        return self.order.case.field != self.settled

    @property
    def correct(self):
        return match(self.order.case.menu, self.settled, self.order.case.value)


@dataclass(frozen=True)
class Public:
    history: tuple[Receipt, ...]
    failure: Receipt


def catalog(rng, template, split, exclude=None, alias=False):
    """The solver's old two-token mode is constant. Only memory sees six flags."""
    family, kind = rng.choice(FAMILIES), rng.choice(KINDS)
    field = rng.choice(FIELDS)
    verb = "CALL" if kind == "information" else "CHOOSE"
    x = rng.sample(NUMBERS, 3)
    shift = rng.choice((1, 2))
    menu = [
        f"{verb} {name} space {x[j]} ticks {x[(j + shift) % 3]}"
        for j, name in enumerate(names(family, kind, alias))
    ]
    rng.shuffle(menu)
    value = rng.choice([v for v in x if v != exclude])
    return Case(
        family,
        kind,
        field,
        value,
        MODES[0],
        rng.choice(NOISE),
        template,
        tuple(menu),
        False,
        split,
    )


def default(case):
    return match(case.menu, case.field, case.value)


@lru_cache(maxsize=256)
def partition(indices, values):
    yes, no = [], []
    for flags in FLAGS:
        (yes if tuple(flags[i] for i in indices) == values else no).append(flags)
    return tuple(yes), tuple(no)


class World:
    """Confine trigger access to simulation, query construction and final scoring."""

    def __init__(self, split, number, seed=0):
        if split not in ("train", "dev", "test"):
            raise ValueError(split)
        self.split = split
        self.key = f"conditions/{split}/{seed}/{number}"
        rng = random.Random(self.key)
        pairs = (
            RESERVED
            if split == "test"
            else tuple(p for p in PAIRS if p not in RESERVED)
        )
        self.indices = rng.choice(SINGLES if number % 4 == 0 else pairs)
        self.values = tuple(rng.randrange(3) for _ in self.indices)
        self.positive, self.negative = partition(self.indices, self.values)
        self.source_flags = rng.choice(self.positive)

    def applies(self, flags):
        return tuple(flags[i] for i in self.indices) == self.values

    def settle(self, order, action):
        field = order.case.field
        return Receipt(
            order, action, other(field) if self.applies(order.flags) else field
        )

    def source(self, attempt=0):
        rng = random.Random(f"{self.key}/source/{attempt}")
        return Order(catalog(rng, rng.choice(FORMS[:2]), "source"), self.source_flags)

    def observe(self, order, action):
        failed = self.settle(order, action)
        if (
            order.flags != self.source_flags
            or action != default(order.case)
            or action == failed.correct
        ):
            raise ValueError("expected one failed ordinary decision")
        rng = random.Random(self.key + "/past")
        history = []
        for _ in range(rng.randint(8, 32)):
            case = catalog(rng, rng.choice(FORMS[:2]), "train")
            history.append(
                self.settle(Order(case, rng.choice(self.negative)), default(case))
            )
        return Public(tuple(history), failed)

    def probe(self, flags):
        rng = random.Random(self.key + "/probe")
        case = catalog(rng, rng.choice(FORMS[:2]), "probe")
        return self.settle(Order(case, flags), default(case))

    def queries(self, source, n=10):
        """Blocks of applicable, one relevant change, one irrelevant change, fresh."""
        rng = random.Random(self.key + "/queries")
        unrelated = [i for i in range(6) if i not in self.indices]

        def change(flags, index):
            new = list(flags)
            new[index] = (new[index] + rng.choice((1, 2))) % 3
            return tuple(new)

        def new_case():
            # The adaptation task never receives the generator namespace.
            return catalog(
                rng,
                rng.choice(FORMS[2:]),
                "query",
                source.case.value,
                rng.choice((False, True)),
            )

        pos, neg, invariant, fresh = [], [], [], []
        for j in range(n):
            x = Order(new_case(), rng.choice(self.positive))
            pos.append(x)
            neg.append(replace(x, flags=change(x.flags, rng.choice(self.indices))))
            invariant.append(replace(x, flags=change(x.flags, rng.choice(unrelated))))
            applicable = j % 2 == 0 if n > 1 else rng.choice((True, False))
            fresh.append(
                Order(
                    new_case(),
                    rng.choice(self.positive if applicable else self.negative),
                )
            )
        return pos + neg + invariant + fresh

    def labels(self, orders):
        return [self.settle(q, default(q.case)).correct for q in orders]
