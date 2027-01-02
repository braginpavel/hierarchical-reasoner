from dataclasses import replace

import torch

from reasoner.envs.context import EXCEPTION, FIELDS, MODES, generate
from reasoner.training.adaptation import oracle_key, paired_accuracy


def test_paired_accuracy_requires_both():
    p = torch.eye(3)[[0] * 10 + [1] * 10]
    labels = [0] * 10 + [1] * 10
    assert paired_accuracy(p, labels) == 1.0
    labels[3] = labels[13] = 2
    labels[4] = 1
    assert round(paired_accuracy(p, labels) * 10) == 8


def test_oracle_key_diagnostic_changes_only_matching_requests():
    case = generate("source", 5, 0)[0]
    assert case.mode == EXCEPTION
    other = FIELDS[1 - FIELDS.index(case.field)]
    pair = [replace(case, field=other)] * 10 + [replace(case, mode=MODES[1])] * 10

    class Solver:
        def prepare(self, cases):
            assert all(x.field == case.field for x in cases)
            assert cases[10:] == pair[10:]
            return cases

        def __call__(self, batch):
            return torch.eye(3)[[0] * len(batch)], None

    assert (
        oracle_key(
            Solver(), case, f"settled against {other}", (None, [0] * 20, pair, None)
        )
        == 1.0
    )
