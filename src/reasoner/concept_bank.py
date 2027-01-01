import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class Draw:
    ids: Tensor
    logp: Tensor
    entropy: Tensor


def sample(logits, k, epsilon, rng, forced=None):
    """Single stream, ordered Plackett-Luce draws with per-draw exploration."""
    if forced is not None and len(forced) != k:
        raise ValueError("wrong number of IDs")
    mask = torch.zeros_like(logits, dtype=torch.bool)
    ids = []
    lp = entropy = logits.new_zeros(())
    for i in range(k):
        available = (~mask).nonzero().flatten()
        scores = logits[available].float()
        logp = scores.log_softmax(0)
        if epsilon:
            uniform = torch.full_like(logp, -math.log(len(available)))
            logp = (
                uniform
                if epsilon == 1
                else torch.logaddexp(
                    logp + math.log1p(-epsilon), uniform + math.log(epsilon)
                )
            )
        p = logp.exp()
        index = (
            torch.multinomial(p, 1, generator=rng).item()
            if forced is None
            else (available == forced[i]).nonzero().item()
        )
        ids.append(available[index])
        lp = lp + logp[index]
        entropy = entropy - (p * logp).sum()
        mask[ids[-1]] = True
    return Draw(torch.stack(ids), lp, entropy)


class Bank(nn.Embedding):
    def __init__(self, c, initial=None):
        super().__init__(c.concepts, c.width)
        if initial is not None:
            if initial.shape != self.weight.shape:
                raise ValueError("wrong codebook shape")
            with torch.no_grad():
                self.weight.copy_(initial)
        self.requires_grad_(False)
        self.register_buffer("version", torch.tensor(0))


class Selector(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * c.width), nn.Linear(2 * c.width, c.concepts)
        )

    def forward(self, x, memory):
        return self.net(torch.cat([x.mean(0), memory.mean(0)]))
