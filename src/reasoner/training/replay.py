import torch

from ..agent import Scopes
from ..envs.protocol import Action
from .transition import decision_input


def replay(agent, episode, start=0, length=None):
    """Burn in from independent boundary, forcing only the recorded selections."""
    state = agent.core.start()
    scopes = Scopes()
    for i, row in enumerate(episode.steps):
        if length is not None and i >= start + length:
            break
        if row.scopes != scopes.stack or row.decision_id != i:
            raise ValueError("inconsistent decision tree")
        forced = {
            j: h["ids"]
            for j, h in enumerate(row.concepts)
            if h and h["logp"] is not None
        }
        with torch.set_grad_enabled(torch.is_grad_enabled() and i >= start):
            update, prefix = agent.advance(
                decision_input(
                    agent.bridge, row.observation, episode.steps[i - 1] if i else None
                ),
                state,
                scopes.stack,
                forced=forced,
            )
        if set(update.draws) != set(forced) or len(row.concepts) != len(state.held):
            raise ValueError("selection schedule changed")
        state = update.state
        for h, saved in zip(state.held, row.concepts):
            if (h is None) != (saved is None) or (
                h and (h.ids.tolist() != saved["ids"] or h.scope != saved["scope"])
            ):
                raise ValueError("inconsistent concept trace")
        if i >= start:
            yield row, update, prefix
        scopes.apply(i, Action.parse(row.menu[row.action]))
