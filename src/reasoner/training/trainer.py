import random
from collections import deque
from dataclasses import asdict, dataclass

import torch

from .losses import actor_critic
from .reflection import reflect
from .replay import replay
from .rollout import collect


@dataclass(frozen=True)
class Schedule:
    lr: float = 3e-4
    bank_lr: float = 1e-5
    bank_interval: int = 10
    gamma: float = 0.99
    entropy: float = 0.01
    critic: float = 0.5
    prediction: float = 0.1
    retrospective: float = 0.5
    cap: float = 0.8
    window: int = 8
    capacity: int = 128
    clip: float = 1.0
    snapshot_every: int = 0


def returns(steps, gamma):
    result = []
    tail = 0.0
    for row in reversed(steps):
        tail = row.reward + gamma * tail
        result.append(tail)
    return list(reversed(result))


def duration_target(rows, start, end, gamma, continuation):
    return (
        sum(gamma ** (i - start) * rows[i].reward for i in range(start, end))
        + gamma ** (end - start) * continuation
    )


class Trainer:
    def __init__(
        self, agent, train_families, schedule=Schedule(), seed=0, *, toy_baseline=False
    ):
        self.agent = agent
        self.toy_baseline = toy_baseline
        self.families = frozenset(train_families)
        self.s = schedule
        if not 4 <= schedule.window <= 16 or schedule.capacity < 1:
            raise ValueError("invalid replay configuration")
        self.rng = random.Random(seed)
        self.bank = [b.bank.weight for b in agent.core.blocks]
        self.fast = [p for p in agent.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.fast, lr=schedule.lr)
        self.slow = torch.optim.Adam(self.bank, lr=schedule.bank_lr)
        self.facts = deque(maxlen=schedule.capacity)
        self.revisions = deque(maxlen=schedule.capacity)
        self.batches = 0

    def check(self, ep):
        if ep.family not in self.families or ep.split != "train":
            raise ValueError("held-out experience")

    def step(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.fast, self.s.clip, error_if_nonfinite=True)
        self.opt.step()
        self.agent.version.add_(1)
        return float(loss.detach())

    def bootstrap_loss(self, ep):
        self.check(ep)
        history = []
        losses = []
        a = self.agent
        for row, _, prefix in replay(a, ep):
            history.extend(row.observation)
            with torch.no_grad():
                best = int(a.policy(history, row.menu, None).argmax())
            losses.append(
                a.bridge.ce(row.observation, a.bridge.tokens(row.menu[best]), prefix)
            )
            history.extend(row.tokens)
        return torch.stack(losses).mean()

    def bootstrap(self, episodes):
        return self.step(torch.stack([self.bootstrap_loss(e) for e in episodes]).mean())

    def policy_loss(self, ep):
        self.check(ep)
        a, s = self.agent, self.s
        if ep.version != int(a.version) or ep.banks != [
            int(b.bank.version) for b in a.core.blocks
        ]:
            raise ValueError("stale rollout")
        trace = list(replay(a, ep))
        targets = returns(ep.steps, s.gamma)
        terms = []
        for i, (row, u, prefix) in enumerate(trace):
            lp = a.policy(row.observation, row.menu, prefix)
            logp = lp[row.action]
            if not torch.isclose(logp.detach(), logp.new_tensor(row.logp), atol=1e-4):
                raise ValueError("action policy mismatch")
            actor, critic = actor_critic(
                logp,
                a.value(u.latent.mean(0)).squeeze(),
                targets[i],
                -(lp.exp() * lp).sum(),
                s.entropy,
            )
            terms.append(actor + s.critic * critic)
            # One joint-policy factor per draw. Bootstrap at the next draw of this level.
            for j, d in u.draws.items():
                if not torch.isclose(
                    d.logp.detach(),
                    d.logp.new_tensor(row.concepts[j]["logp"]),
                    atol=1e-4,
                ):
                    raise ValueError("selection policy mismatch")
                end = next(
                    (k for k in range(i + 1, len(trace)) if j in trace[k][1].draws),
                    len(trace),
                )
                tail = trace[end][1].values[j].detach() if end < len(trace) else 0.0
                target = duration_target(ep.steps, i, end, s.gamma, tail)
                actor, critic = actor_critic(
                    d.logp, u.values[j], target, d.entropy, s.entropy
                )
                terms.append(actor + s.critic * critic)
        return torch.stack(terms).sum()

    def auxiliary(self, ep, revision=None):
        self.check(ep)
        start = self.rng.randrange(max(1, len(ep.steps) - self.s.window + 1))
        if revision is not None:
            start = max(0, revision.decision_id - self.s.window + 1)
        losses = []
        for row, u, prefix in replay(self.agent, ep, start, self.s.window):
            if revision is None:
                logits = self.agent.predict(u.latent.mean(0))
                # Predict the empirical token distribution of the next observed output.
                losses.append(-logits.log_softmax(0)[row.target].mean())
            elif row.decision_id == revision.decision_id:
                if (
                    revision.alternative not in row.menu
                    or not 0 <= revision.uncertainty <= 1
                ):
                    raise ValueError("invalid revision")
                bridge = self.agent.bridge
                losses.append(
                    min(self.s.cap, 1 - revision.uncertainty)
                    * bridge.ce(
                        row.observation, bridge.tokens(revision.alternative), prefix
                    )
                )
        return torch.stack(losses).mean()

    def update_bank(self, ep):
        self.check(ep)
        self.opt.zero_grad(set_to_none=True)
        self.slow.zero_grad(set_to_none=True)
        try:
            for p in self.fast:
                p.requires_grad_(False)
            for p in self.bank:
                p.requires_grad_(True)
            loss = self.bootstrap_loss(ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.bank, self.s.clip, error_if_nonfinite=True
            )
            self.slow.step()
            for b in self.agent.core.blocks:
                b.bank.version.add_(1)
            self.agent.version.add_(1)
            return float(loss.detach())
        finally:
            for p in self.bank:
                p.requires_grad_(False)
            for p in self.fast:
                p.requires_grad_(True)
            self.slow.zero_grad(set_to_none=True)

    def batch(self, env, tasks, seed, path=None):
        episodes = []
        for i, t in enumerate(tasks):
            if t.family not in self.families:
                raise ValueError("held-out family")
            ep = collect(self.agent, env, t, seed + i, self.s.snapshot_every)
            episodes.append(ep)
            self.facts.append(ep)
            for revision in reflect(ep) if self.toy_baseline else []:
                self.revisions.append((ep, revision))
                ep.revisions.append(
                    {
                        **asdict(revision),
                        "evidence": list(revision.evidence),
                        "verified": False,
                    }
                )
            if path:
                ep.append(path)
        metrics = {
            "policy": self.step(
                torch.stack([self.policy_loss(ep) for ep in episodes]).mean()
            )
        }
        if self.s.prediction:
            metrics["prediction"] = self.step(
                self.s.prediction * self.auxiliary(self.rng.choice(self.facts))
            )
        if self.s.retrospective and self.revisions:
            metrics["retrospective"] = self.step(
                self.s.retrospective * self.auxiliary(*self.rng.choice(self.revisions))
            )
        self.batches += 1
        if (
            self.s.bank_interval
            and self.batches % self.s.bank_interval == 0
            and self.agent.core.c.retrieval != "none"
        ):
            metrics["bank"] = self.update_bank(self.rng.choice(self.facts))
        return episodes, metrics

    def save(self, path):
        torch.save(
            {
                "model": self.agent.state_dict(),
                "config": asdict(self.agent.core.c),
                "schedule": asdict(self.s),
                "optimizer": self.opt.state_dict(),
                "slow": self.slow.state_dict(),
                "batches": self.batches,
                "temperature": self.agent.temperature,
            },
            path,
        )
