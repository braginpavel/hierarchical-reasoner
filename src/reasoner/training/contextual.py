"""Small CPU policies for the discrimination and adaptation experiments."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import normalize

from ..agent import Agent
from ..config import Config
from ..envs.context import Words
from .action_head import MenuHead
from .single_failure import freeze_concepts
from .transition import recurrent_input


@dataclass
class Batch:
    # Only public, frozen LM representations and fixed concept selections.
    observations: list[torch.Tensor]
    actions: torch.Tensor
    ids: list[list[torch.Tensor]]
    split: str

    def rows(self, index):
        return Batch(
            [x[index] for x in self.observations],
            self.actions[index],
            [[x[index] for x in step] for step in self.ids],
            self.split,
        )

    @property
    def positions(self):
        return (
            sum(x.shape[0] * x.shape[1] for x in self.observations)
            + self.actions.numel() // self.actions.shape[-1]
        )


class Interaction(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        self.mode = mode
        self.action = nn.Sequential(
            nn.Linear(7 * 32, width, bias=False), nn.LayerNorm(width)
        )
        if mode == "M2":
            self.attend = nn.MultiheadAttention(width, 2, batch_first=True)
            self.state = nn.Linear(width, width)
        else:
            self.pool = nn.Linear(width, 1)
            self.state = nn.Sequential(
                nn.Linear(width + 32, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Linear(width, width),
            )

    def forward(self, actions, obs, latent, prefix):
        key = self.action((actions - actions.mean(1, keepdim=True)).flatten(2))
        if self.mode == "M2":
            context = self.attend(key, latent, latent, need_weights=False)[0]
        else:
            pooled = (self.pool(obs).softmax(1) * obs).sum(1)
            context = torch.cat((pooled, prefix.mean(1)), dim=-1).unsqueeze(1)
        query = self.state(context)
        return (query * key).sum(-1) / 4


class Student(nn.Module):
    """Same block, memory gate and bridge as the online agent, batched over equal lengths."""

    def __init__(self, mode, seed, ablation="full", width=16):
        super().__init__()
        if mode not in ("M0", "M1", "M2", "M3"):
            raise ValueError(mode)
        torch.manual_seed(seed)
        self.mode = mode
        self.ablation = ablation
        self.agent = a = Agent(
            Config(
                width=width,
                heads=2,
                blocks=2,
                iterations=2,
                slots=6,
                prefix=3,
                concepts=8,
                picks=2,
                hold=(4, 1),
            ),
            tokenizer=Words(),
        )
        freeze_concepts(a)
        a.predict.requires_grad_(False)
        if mode == "M3":
            a.core.memory.requires_grad_(False)
        self.head = (
            MenuHead(a.bridge, width) if mode == "M0" else Interaction(mode, width)
        )
        if ablation == "head_only":
            a.requires_grad_(False)
        elif ablation == "body_only":
            self.head.requires_grad_(False)
        elif ablation == "no_memory":
            a.core.memory.requires_grad_(False)
        elif ablation not in ("full", "no_retrieval", "no_aux"):
            raise ValueError(ablation)
        self.readback = nn.Linear(32, 8).requires_grad_(
            ablation not in ("head_only", "no_aux")
        )
        self.eval()

    def recurrent(self, features, ids=None):
        """Greedy frozen top-k routing on the first pass, recorded IDs thereafter."""
        a = self.agent
        b = features[-1].shape[0]
        mem = a.core.memory
        m = mem.initial.expand(b, -1, -1)
        selections = []
        for t, hidden in enumerate(features):
            obs = x = a.bridge.project(hidden)
            current = []
            for iteration in range(a.core.c.iterations):
                z = torch.cat((m + mem.slot_ids, x), dim=1)
                for j, block in enumerate(a.core.blocks):
                    if not iteration:
                        if ids is not None:
                            chosen = ids[t][j]
                        elif t % a.core.c.hold[j]:
                            chosen = selections[-1][j]
                        else:
                            q = torch.cat(
                                (
                                    z[:, a.core.c.slots :].mean(1),
                                    z[:, : a.core.c.slots].mean(1),
                                ),
                                dim=-1,
                            )
                            chosen = block.selector.net(q).topk(a.core.c.picks).indices
                        current.append(chosen)
                    z = block(
                        z, None if self.ablation == "no_retrieval" else current[j]
                    )
                if self.ablation != "no_memory":
                    m = mem(m, z[:, : a.core.c.slots])
                x = z[:, a.core.c.slots :]
            selections.append(current)
        return obs, torch.cat((m, x), dim=1), selections

    @torch.no_grad()
    def prepare(self, cases):
        bridge = self.agent.bridge

        def encode(sequences):
            x = bridge.embed(sequences)
            valid = torch.ones(x.shape[:2], dtype=torch.bool)
            return bridge.run(x, valid, True).hidden_states[-1]

        if len({(c.split, c.delayed) for c in cases}) != 1:
            raise ValueError("group homogeneous prefixes only")
        frames = []
        for case in cases:
            history = case.history()
            if self.mode == "M3":
                frames.append([bridge.tokens(history[-1][0].text())])
            else:
                frames.append(
                    [
                        recurrent_input(bridge, bridge.tokens(o.text()), p, r)
                        for o, p, r in history
                    ]
                )
        observations = [encode(step) for step in zip(*frames, strict=True)]
        actions = encode([bridge.tokens(cmd) for c in cases for cmd in c.menu])
        ids = [] if self.mode == "M3" else self.recurrent(observations)[2]
        return Batch(
            observations,
            actions.reshape(len(cases), 3, *actions.shape[1:]),
            ids,
            cases[0].split,
        )

    def forward(self, batch):
        a = self.agent
        if self.mode == "M3":
            obs = latent = a.bridge.project(batch.observations[-1])
            for block in a.core.blocks:
                latent = block(latent, None)
        else:
            obs, latent, _ = self.recurrent(batch.observations, batch.ids)
        bridge = a.bridge
        queries = bridge.queries.expand(latent.shape[0], -1, -1)
        prefix = bridge.output(
            bridge.read(queries, latent, latent, need_weights=False)[0]
        )
        readback = (
            self.readback(prefix.mean(1))
            if self.readback.weight.requires_grad
            else None
        )
        if self.mode == "M0":
            key = normalize(self.head.action(batch.actions.mean(2)), dim=-1)
            query = normalize(self.head.state(prefix.mean(1)), dim=-1)
            logits = 8 * (key * query[:, None, :]).sum(-1)
        else:
            logits = self.head(batch.actions, obs, latent, prefix)
        return logits.log_softmax(-1), readback
