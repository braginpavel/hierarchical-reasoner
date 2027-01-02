from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .concept_bank import Bank, Draw, Selector, sample
from .memory import Held, Memory, State


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bank = Bank(c)
        self.selector = Selector(c)
        self.value = nn.Linear(2 * c.width, 1)
        self.norm = nn.LayerNorm(c.width)
        self.attn = nn.MultiheadAttention(c.width, c.heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, c.width * c.expansion),
            nn.GELU(),
            nn.Linear(c.width * c.expansion, c.width),
        )

    def forward(self, x, ids):
        q = self.norm(x)
        kv = q if ids is None else torch.cat([q, self.bank(ids)], dim=-2)
        x = x + self.attn(q, kv, kv, need_weights=False)[0]
        return x + self.ff(x)


@dataclass
class Update:
    state: State
    latent: Tensor
    draws: dict[int, Draw]
    values: dict[int, Tensor]


class Core(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.memory = Memory(c)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.blocks))

    def start(self):
        return State(self.memory.initial, (None,) * self.c.blocks)

    def forward(self, chunks, state, scopes, rng, forced=None):
        c = self.c
        m = state.memory if c.memory else self.memory.initial
        if c.shuffle:
            m = m[
                torch.randperm(
                    len(m),
                    generator=torch.Generator(device=m.device).manual_seed(state.step),
                    device=m.device,
                )
            ]
        held = list(state.held)
        draws = {}
        values = {}
        for chunk_index, obs in enumerate(chunks):
            x = obs
            for iteration in range(c.iterations):
                z = torch.cat([m + self.memory.slot_ids, x])
                for i, block in enumerate(self.blocks):
                    scope = scopes[min(i, len(scopes) - 1)]
                    h = held[i]
                    if (
                        c.retrieval != "none"
                        and not chunk_index
                        and not iteration
                        and (h is None or h.scope != scope or h.until <= state.step)
                    ):
                        values[i] = block.value(
                            torch.cat([z[c.slots :].mean(0), z[: c.slots].mean(0)])
                        ).squeeze(-1)
                        scores = block.selector(z[c.slots :], z[: c.slots])
                        draws[i] = d = sample(
                            scores,
                            c.picks,
                            1 if c.retrieval == "random" else c.epsilon,
                            rng,
                            None if forced is None else forced[i],
                        )
                        held[i] = h = Held(d.ids, scope, state.step + c.hold[i])
                    z = block(z, None if h is None else h.ids)
                m = self.memory(m, z[: c.slots])
                x = z[c.slots :]
        return Update(
            State(m, tuple(held), state.step + 1), torch.cat([m, x]), draws, values
        )
