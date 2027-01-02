"""Action-only actor-critic and retrospective distillation at the same checkpoint."""

from collections import deque
from dataclasses import asdict, dataclass

import torch

from .losses import actor_critic
from .replay import replay
from .retrospective import grounded, validate
from .trainer import Schedule, returns


@dataclass(frozen=True)
class Target:
    action: str
    weight: float


def targets(ep, report, arm, cap):
    if arm not in ("A", "B", "C", "D", "S") or not 0 <= cap <= 1:
        raise ValueError("invalid arm or cap")
    if arm == "A":
        return {}
    checked = validate(ep, [asdict(r) for r in report.revisions])
    if checked.rejected:
        raise ValueError("unvalidated revision")
    result = {
        r.decision_id: Target(r.proposed_alternative, min(cap, r.confidence))
        for r in checked.revisions
        if not r.abstain
    }
    if arm == "B":
        # Nonselective control: force a change for every choice with an admissible
        # counterproposal. Imitate a probe that cannot be swapped.
        for row in ep.steps:
            if len(row.menu) > 1:
                actions = grounded(row)
                if not actions:
                    result[row.decision_id] = Target(row.menu[row.action], cap)
                elif row.decision_id not in result:
                    raise ValueError(
                        "indiscriminate teacher omitted an actionable decision"
                    )
    return result


def retrospective_loss(lp, row, target):
    """The legal command distribution, including its normalization term."""
    return -target.weight * lp[row.menu.index(target.action)]


def freeze_concepts(agent):
    for block in agent.core.blocks:
        for module in (block.selector, block.bank, block.value):
            module.requires_grad_(False)
    agent.bridge.lm.requires_grad_(False)


class Learner:
    def __init__(self, agent, arm, schedule: Schedule | None = None):
        self.agent = agent
        self.arm = arm
        self.s = schedule or Schedule()
        if not 4 <= self.s.window <= 16 or self.s.capacity < 1:
            raise ValueError("invalid replay configuration")
        freeze_concepts(agent)
        self.fast = [p for p in agent.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.fast, lr=self.s.lr)
        self.history = deque(maxlen=self.s.capacity)

    def backward(self, ep, labels, on_policy):
        if ep.split != "train" or not ep.steps[-1].done:
            raise ValueError("expected completed training trace")
        a = self.agent
        if on_policy and (
            ep.version != int(a.version)
            or ep.banks != [int(b.bank.version) for b in a.core.blocks]
        ):
            raise ValueError("stale policy")
        rewards = returns(ep.steps, self.s.gamma) if on_policy else None
        rl = retro = 0.0
        for i, row in enumerate(ep.steps):
            if len(row.menu) == 1 or (not on_policy and i not in labels):
                continue
            # One decoder graph at a time. Stop reconstruction at the target,
            # even if another decision in this trajectory also needs supervision.
            start = max(0, i + 1 - self.s.window)
            _, u, prefix = list(replay(a, ep, start, i - start + 1))[-1]
            lp = a.policy(row.observation, row.menu, prefix)
            loss = lp.new_zeros(())
            if on_policy:
                if not torch.isclose(
                    lp[row.action].detach(), lp.new_tensor(row.logp), atol=1e-4
                ):
                    raise ValueError("action policy mismatch")
                actor, critic = actor_critic(
                    lp[row.action],
                    a.value(u.latent.mean(0)).squeeze(),
                    rewards[i],
                    -(lp.exp() * lp).sum(),
                    self.s.entropy,
                )
                loss = actor + self.s.critic * critic
                rl += float(loss.detach())
            if i in labels:
                extra = retrospective_loss(lp, row, labels[i])
                retro += float(extra.detach())
                loss = loss + self.s.retrospective * extra
            loss.backward()
        return rl, retro

    def update(self, ep, report):
        labels = targets(ep, report, self.arm, self.s.cap)
        self.opt.zero_grad(set_to_none=True)
        rl, retro = self.backward(ep, labels, True)
        old = 0.0
        if self.history:
            prior, previous = self.history[0]
            self.history.rotate(-1)
            _, old = self.backward(prior, previous, False)
        torch.nn.utils.clip_grad_norm_(self.fast, self.s.clip, error_if_nonfinite=True)
        self.opt.step()
        self.agent.version.add_(1)
        if labels:
            self.history.append((ep, labels))
        return {
            "rl_loss": rl,
            "retro_loss": retro,
            "replay_loss": old,
            "targets": len(labels),
        }
