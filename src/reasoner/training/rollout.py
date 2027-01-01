import json
from dataclasses import asdict, dataclass, field

import torch

from ..agent import Scopes
from ..envs.protocol import Action


@dataclass
class Decision:
    decision_id: int
    scopes: list[int]
    parent: int
    observation: list[int]
    menu: list[str]
    action: int
    tokens: list[int]
    logp: float
    action_entropy: float
    concepts: list
    assumptions: list[str]
    expected: str
    actual: str
    target: list[int]
    reward: float
    done: bool
    info: dict


@dataclass
class Episode:
    task_id: str
    family: str
    seed: int
    budget: int
    version: int
    banks: list[int]
    steps: list[Decision]
    snapshots: dict
    split: str
    revisions: list[dict] = field(default_factory=list)

    def append(self, path):
        with open(path, "a") as out:
            out.write(
                json.dumps(
                    {
                        "boundary": "independent",
                        **asdict(self),
                        "terminal_reward": self.steps[-1].reward,
                    }
                )
                + "\n"
            )


def read(path):
    with open(path) as source:
        for line in source:
            data = json.loads(line)
            if data.pop("boundary") != "independent":
                raise ValueError("unsupported boundary")
            data.pop("terminal_reward")
            data["steps"] = [Decision(**row) for row in data["steps"]]
            yield Episode(**data)


@torch.no_grad()
def collect(
    agent, env, task, seed, snapshot_every=0, split="train", context="recurrent"
):
    agent.eval()
    device = agent.version.device
    selection, actions = [
        torch.Generator(device=device).manual_seed(seed + i) for i in range(2)
    ]
    obs = env.reset(seed, task)
    scopes = Scopes()
    state = agent.core.start()
    ep = Episode(
        task.id,
        task.family,
        seed,
        task.budget,
        int(agent.version),
        [int(b.bank.version) for b in agent.core.blocks],
        [],
        {},
        split,
    )
    notes = []
    history = []
    for i in range(task.budget):
        current = agent.bridge.tokens(obs.text())
        menu = agent.valid(env.commands(), scopes.stack)
        if context == "recurrent":
            update, prefix = agent.advance(current, state, scopes.stack, selection)
            state = update.state
            concepts = [
                None
                if h is None
                else {
                    "ids": h.ids.tolist(),
                    "scope": h.scope,
                    "logp": float(update.draws[j].logp) if j in update.draws else None,
                    "entropy": float(update.draws[j].entropy)
                    if j in update.draws
                    else None,
                }
                for j, h in enumerate(state.held)
            ]
            if snapshot_every and (i + 1) % snapshot_every == 0:
                ep.snapshots[str(i)] = state.memory.detach().cpu().tolist()
        elif context in ("standard", "text"):
            concepts = []
            prefix = None
        else:
            raise ValueError(context)
        lp = agent.policy(
            (history if context == "text" else []) + current, menu, prefix
        )
        index = torch.multinomial(lp.exp(), 1, generator=actions).item()
        cmd = Action.parse(menu[index])
        tokens = agent.bridge.tokens(menu[index])
        history.extend(current + tokens)
        expected = cmd.argument if cmd.verb == "PREDICT" else ""
        if prefix is not None and not expected:
            expected = (
                f"output token {agent.predict(update.latent.mean(0)).argmax().item()}"
            )
        before = scopes.stack.copy()
        scopes.apply(i, cmd)
        obs, reward, done, info = env.step(cmd)
        ep.steps.append(
            Decision(
                i,
                before,
                before[-1],
                current,
                menu,
                index,
                tokens,
                float(lp[index]),
                float(-(lp.exp() * lp).sum()),
                concepts,
                notes.copy(),
                expected,
                obs.text(),
                agent.bridge.tokens(obs.output + "\n" + obs.feedback),
                reward,
                done,
                info,
            )
        )
        if cmd.verb == "THINK":
            notes.append(cmd.argument)
        if done:
            return ep
    raise ValueError("environment did not terminate within budget")
