"""Exact marginal over commands on small held-out projects, conditional on concept RNG."""

from copy import deepcopy
from statistics import mean

import torch

from ..agent import Scopes
from ..envs.projects import Projects
from ..envs.protocol import Action
from .transition import recurrent_input


@torch.no_grad()
def success_probability(agent, task, routing=None):
    """Traverse public action menus only. Never enumerate training tasks."""
    if not task.transfer or task.budget > 9:
        raise ValueError("enumeration only supported on short transfer tasks")
    env = Projects()
    initial = env.reset(task.seed, task)
    rng = torch.Generator(device=agent.version.device).manual_seed(task.seed)
    interactions = 0

    def visit(sim, obs, state, scopes, reference, previous=None, reward=None):
        nonlocal interactions
        menu = sim.commands()
        # The remaining forced ENDs and submission have probability one.
        if menu == ["END"] or menu == ["SUBMIT"]:
            while True:
                obs, _, done, info = sim.step(Action.parse(sim.commands()[0]))
                interactions += 1
                if done:
                    return info["score"]
        tokens = agent.bridge.tokens(obs.text())
        frame = recurrent_input(agent.bridge, tokens, previous, reward)
        if routing:
            u, prefix, reference = routing.advance(
                agent, frame, state, scopes.stack, rng, reference
            )
        else:
            u, prefix = agent.advance(frame, state, scopes.stack, rng)
        probabilities = agent.policy(tokens, menu, prefix).double().softmax(0).tolist()
        rng_state = rng.get_state()
        score = 0.0
        for command, p in zip(menu, probabilities, strict=True):
            branch = deepcopy(sim)
            path = deepcopy(scopes)
            action = Action.parse(command)
            path.apply(state.step, action)
            next_obs, reward_after, _, _ = branch.step(action)
            interactions += 1
            rng.set_state(rng_state)
            score += p * visit(
                branch, next_obs, u.state, path, reference, command, reward_after
            )
        return score

    probability = visit(
        env,
        initial,
        agent.core.start(),
        Scopes(),
        routing.core.start() if routing else None,
    )
    return probability, interactions


def marginal(agent, projects, routing):
    results = [success_probability(agent, p, routing) for p in projects]
    return {
        "success_probability": mean(p for p, _ in results),
        "tree_interactions": sum(n for _, n in results),
    }
