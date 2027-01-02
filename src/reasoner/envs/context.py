"""Public, permutation-balanced work orders. The answer is never serialized."""

import random
from dataclasses import dataclass, replace
from itertools import chain

from .fixtures import FAMILIES, KINDS, PLANS, PROBES, SETTING
from .protocol import Observation

# Three sets of interchangeable names, including a held-out alias vocabulary.
NAMES = (PLANS, SETTING, PROBES)
FORMS = ("require exactly", "request precisely", "require precisely", "request exactly")
FIELDS = ("space", "ticks")
MODES = (("warm", "local"), ("cold", "local"), ("warm", "remote"), ("warm", "cloud"))
EXCEPTION = ("cold", "remote")
NUMBERS = tuple(str(i) for i in range(1, 7))
NOISE = tuple(f"line{i}" for i in range(8))
PAST = ("CALL stage", "CALL queue")


def names(family, kind, alias):
    base = NAMES[KINDS.index(kind)][FAMILIES.index(family)]
    return tuple("alt_" + x for x in base) if alias else base


@dataclass(frozen=True)
class Case:
    family: str
    kind: str
    field: str
    value: str
    mode: tuple[str, str]
    noise: str
    template: str
    menu: tuple[str, ...]
    delayed: bool
    split: str

    def history(self):
        """Public prefixes only. No interaction with the source simulator."""
        facts = " ".join(
            (self.template, self.field, self.value, *self.mode, self.noise)
        )
        goal = f"{self.family} {self.kind}"
        first = Observation(goal, facts)
        if not self.delayed:
            return [(first, None, None)]
        return [
            (first, None, None),
            (Observation(goal, "staging"), PAST[0], 0.0),
            (Observation(goal, "dispatch"), PAST[1], 0.0),
        ]

    def rename(self):
        mapping = dict(
            zip(
                names(self.family, self.kind, False),
                names(self.family, self.kind, True),
                strict=True,
            )
        )

        def alias(command):
            verb, name, *rest = command.split()
            return " ".join((verb, mapping[name], *rest))

        return replace(self, menu=tuple(map(alias, self.menu)))


def match(menu, field, value):
    """Match the named, published resource contract in the legal menu."""
    rows = [cmd.split() for cmd in menu]
    (index,) = [j for j, row in enumerate(rows) if row[row.index(field) + 1] == value]
    return index


def answer(case):
    # The previously unfamiliar joint condition changes the billing dimension.
    field = case.field
    if case.mode == EXCEPTION:
        field = FIELDS[1 - FIELDS.index(field)]
    return match(case.menu, field, case.value)


def submit(case, action):
    """Only real source submissions reveal the new clause."""
    if case.split not in ("source", "dev_source"):
        raise ValueError("only adaptation sources are executable")
    ok = action == answer(case)
    field = (
        FIELDS[1 - FIELDS.index(case.field)] if case.mode == EXCEPTION else case.field
    )
    return (1.0 if ok else -1.0), f"settled against {field}"


def correction(observation, menu, feedback):
    """No hidden condition, evaluator, alternative rollout or answer index."""
    _, _, _, value, *_ = observation.output.split()
    return match(menu, feedback.split()[-1], value)


def generate(split, seed, group, delayed=False, *, composition=False):
    """A rule combination is (family, kind, requested field, operating mode).

    Different template pairs and RNG namespaces separate validation and test.
    Three independent menu rows form a derangement of the resource columns.
    """
    if split not in (
        "train",
        "dev",
        "test",
        "source",
        "dev_source",
        "related",
        "dev_related",
    ):
        raise ValueError("unknown split")
    rng = random.Random(f"{split}/{seed}/{group}")
    f, k = group % 3, group // 3 % 3
    field = rng.randrange(2)
    if split in ("source", "related", "dev_source", "dev_related"):
        mode = EXCEPTION
    else:
        reserved = (f + k + field) % len(MODES)
        reserved_test = (reserved + 1) % len(MODES)
        if composition:
            allowed = [reserved if split == "dev" else reserved_test]
        else:
            allowed = [
                j for j in range(len(MODES)) if j not in (reserved, reserved_test)
            ]
        mode = MODES[rng.choice(allowed)]
    if split == "train" and composition:
        raise ValueError("reserved composition")
    template = (
        FORMS[rng.randrange(2)]
        if split in ("train", "source", "dev_source")
        else FORMS[2 if split.startswith("dev") else 3]
    )
    family, kind = FAMILIES[f], KINDS[k]
    verb = "CALL" if kind == "information" else "CHOOSE"
    x = rng.sample(NUMBERS, 3)
    shift = rng.choice((1, 2))
    menu = [
        f"{verb} {name} space {x[j]} ticks {x[(j + shift) % 3]}"
        for j, name in enumerate(names(family, kind, False))
    ]
    rng.shuffle(menu)
    noise = rng.choice(NOISE)
    rng.shuffle(x)
    return tuple(
        Case(
            family,
            kind,
            FIELDS[field],
            v,
            mode,
            noise,
            template,
            tuple(menu),
            delayed,
            split,
        )
        for v in x
    )


class Words:
    """Fixed word tokenizer for the controlled language, without semantic features."""

    eos_token_id = 256

    def __init__(self):
        vocabulary = {
            "Goal",
            "Output",
            "Feedback",
            "Previous",
            "action",
            "Reward",
            "0.0",
            "CALL",
            "CHOOSE",
            "stage",
            "queue",
            "staging",
            "dispatch",
        }
        for phrase in chain(FAMILIES, KINDS, FIELDS, FORMS, NUMBERS, NOISE, *MODES):
            vocabulary.update(phrase.split())
        for f in FAMILIES:
            for k in KINDS:
                for alias in (False, True):
                    vocabulary.update(names(f, k, alias))
        assert len(vocabulary) < self.eos_token_id
        self.ids = {word: i for i, word in enumerate(sorted(vocabulary))}

    def encode(self, text, **kwargs):
        return [self.ids[word] for word in text.split()]
