from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Held:
    ids: Tensor
    scope: int
    until: int


@dataclass(frozen=True)
class State:
    memory: Tensor
    held: tuple[Held | None, ...]
    step: int = 0

    def detach(self):
        return State(self.memory.detach(), self.held, self.step)


class Memory(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.initial = nn.Parameter(torch.randn(c.slots, c.width) * 0.02)
        self.slot_ids = nn.Parameter(torch.randn_like(self.initial) * 0.02)
        self.gate = nn.Linear(2 * c.width, c.width)
        self.norm = nn.LayerNorm(c.width)

    def forward(self, old, new):
        candidate = self.norm(new)
        return old.lerp(candidate, self.gate(torch.cat([old, candidate], -1)).sigmoid())
