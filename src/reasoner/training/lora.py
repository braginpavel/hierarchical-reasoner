"""Feed-forward LoRA control for the tiny LM, with the same command policy."""

import torch
from torch import nn
from torch.nn.utils import parametrize

from .rollout import collect
from .trainer import Schedule, returns


class LowRank(nn.Module):
    def __init__(self, weight, rank, alpha):
        super().__init__()
        self.down = nn.Parameter(weight.new_empty(rank, weight.size(1)))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)
        self.up = nn.Parameter(weight.new_zeros(weight.size(0), rank))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, weight):
        if not self.enabled:
            return weight
        return weight + self.scale * (self.up @ self.down)


class LoRAControl:
    def __init__(
        self, agent, families, rank=4, alpha=8, schedule: Schedule | None = None
    ):
        self.agent = agent.requires_grad_(False)
        self.families = frozenset(families)
        self.schedule = schedule or Schedule()
        self.adapters = []
        layer = agent.bridge.lm.layer
        for linear in (layer.linear1, layer.linear2):
            adapter = LowRank(linear.weight, rank, alpha)
            parametrize.register_parametrization(linear, "weight", adapter)
            self.adapters.append(adapter)
        self.params = [p for p in agent.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=self.schedule.lr)
        self.baseline = 0.0

    @torch.no_grad()
    def teacher(self, history, menu):
        try:
            for a in self.adapters:
                a.enabled = False
            return int(self.agent.policy(history, menu, None).argmax())
        finally:
            for a in self.adapters:
                a.enabled = True

    def batch(self, env, tasks, seed, bootstrap=False):
        if any(t.family not in self.families for t in tasks):
            raise ValueError("held-out family")
        episodes = [
            collect(self.agent, env, t, seed + i, context="standard")
            for i, t in enumerate(tasks)
        ]
        losses = []
        rewards = []
        b = self.agent.bridge
        for ep in episodes:
            history = []
            for row, target in zip(ep.steps, returns(ep.steps, self.schedule.gamma)):
                if bootstrap:
                    history.extend(row.observation)
                    best = self.teacher(history, row.menu)
                    losses.append(b.ce(row.observation, b.tokens(row.menu[best]), None))
                    history.extend(row.tokens)
                else:
                    lp = self.agent.policy(row.observation, row.menu, None)
                    entropy = -(lp.exp() * lp).sum()
                    losses.append(
                        -lp[row.action] * (target - self.baseline)
                        - self.schedule.entropy * entropy
                    )
                    rewards.append(target)
        if rewards:
            self.baseline = sum(rewards) / len(rewards)
        self.opt.zero_grad(set_to_none=True)
        loss = torch.stack(losses).sum() / len(episodes)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.params, self.schedule.clip, error_if_nonfinite=True
        )
        self.opt.step()
        self.agent.version.add_(1)
        return episodes, {"loss": float(loss.detach())}
