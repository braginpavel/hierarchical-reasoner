"""Hold the *distribution* over concepts fixed for each observed prefix."""

from copy import deepcopy

import torch


class FrozenSelection:
    def __init__(self, agent):
        self.core = deepcopy(agent.core).requires_grad_(False)
        # Reuse the frozen LM and tokenizer, snapshot the contextual projection.
        bridge = agent.bridge
        self.bridge = deepcopy(
            bridge, {id(bridge.lm): bridge.lm, id(bridge.tokenizer): bridge.tokenizer}
        ).requires_grad_(False)

    @torch.no_grad()
    def advance(self, agent, obs, state, scopes, rng, reference):
        original = self.core(self.bridge.encode(obs), reference, scopes, rng)
        forced = {j: draw.ids for j, draw in original.draws.items()}
        updated, prefix = agent.advance(obs, state, scopes, forced=forced)
        # The reference, not the updated features, generated the behavior draws.
        updated.draws = original.draws
        return updated, prefix, original.state
