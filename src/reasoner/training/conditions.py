"""Episode-local public evidence. No world, split, labels or query inputs to encoding."""

import random
from dataclasses import dataclass

import torch
from torch import nn

from ..envs.conditions import CANDIDATES, FLAGS, Public, Receipt

LEFT = torch.tensor([c[0] for c in CANDIDATES])
RIGHT = torch.tensor([c[-1] for c in CANDIDATES])


@torch.no_grad()
def matches(key, rows):
    same = torch.tensor(rows) == torch.tensor(key)
    return same[:, LEFT] & same[:, RIGHT]


@dataclass(frozen=True)
class Memory:
    key: tuple[int, ...]
    requested: str
    settled: str
    observations: tuple[Receipt, ...]
    support: torch.Tensor
    opposition: torch.Tensor
    features: torch.Tensor

    @property
    def survivors(self):
        return ~self.opposition.any(0)

    @classmethod
    def build(cls, public: Public, probe: Receipt | None = None):
        failure = public.failure
        key = failure.order.flags
        if not failure.switched or any(r.switched for r in public.history):
            raise ValueError("invalid initial evidence")
        rows = (*public.history, failure) + ((probe,) if probe else ())
        actual = torch.tensor([r.switched for r in rows])[:, None]
        m = matches(key, [r.order.flags for r in rows])
        support = m & actual
        against = m != actual
        n = len(public.history)
        count = m[:n].sum(0).float()
        freq = count[:6] / n
        lo, hi = torch.stack((freq[LEFT], freq[RIGHT])).sort(0).values
        features = torch.stack(
            (
                torch.tensor(list(map(len, CANDIDATES))),
                count,
                count / n,
                lo,
                hi,
                support.sum(0),
                against.sum(0),
                torch.full_like(count, n / 32),
            ),
            dim=1,
        )
        if against.any(0).all():
            raise ValueError("inconsistent evidence")
        return cls(
            key,
            failure.order.case.field,
            failure.settled,
            rows,
            support,
            against,
            features,
        )

    def symbolic(self):
        ok = self.survivors.float()
        return ok / ok.sum()

    def least_pair(self, seed):
        # Resolve ties without preferring the first pair in enumeration order.
        counts = self.features[6:, 1]
        weights = torch.zeros(len(CANDIDATES))
        weights[
            6
            + random.Random(seed).choice(
                (counts == counts.min()).nonzero().flatten().tolist()
            )
        ] = 1
        return weights / weights.sum()

    def choose_probe(self, seed, active):
        """Same pool for both methods. Split the consistent rules as evenly as possible."""
        seen = {r.order.flags for r in self.observations}
        pool = [x for x in FLAGS if x not in seen]
        rng = random.Random(seed)
        if not active:
            return rng.choice(pool)
        mask = self.survivors
        count = matches(self.key, pool)[:, mask].sum(1)
        imbalance = (2 * count - mask.sum()).abs()
        return pool[
            rng.choice((imbalance == imbalance.min()).nonzero().flatten().tolist())
        ]


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1).softmax(-1)


def mix(weights, match_mask, ordinary, swapped):
    probability = (match_mask * weights.unsqueeze(-2)).sum(-1, keepdim=True).clamp(0, 1)
    return (1 - probability) * ordinary + probability * swapped
