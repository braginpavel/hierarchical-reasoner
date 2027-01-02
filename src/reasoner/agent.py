import torch
from torch import nn

from .core import Core
from .envs.protocol import Action
from .llm_bridge import Bridge, Bytes, TinyLM


class Scopes:
    def __init__(self):
        self.stack = [-1]

    def apply(self, index, action):
        if action.verb == "BEGIN":
            self.stack.append(index)
        elif action.verb == "END":
            if len(self.stack) == 1:
                raise ValueError("unmatched END")
            self.stack.pop()


class Agent(nn.Module):
    def __init__(self, c, lm=None, tokenizer=None, temperature=1.0):
        super().__init__()
        self.bridge = Bridge(c, lm or TinyLM(), tokenizer or Bytes())
        self.core = Core(c)
        self.value = nn.Linear(c.width, 1)
        self.predict = nn.Linear(
            c.width, self.bridge.lm.get_input_embeddings().num_embeddings
        )
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.register_buffer("version", torch.tensor(0))

    def advance(self, obs, state, scopes, rng=None, forced=None):
        update = self.core(self.bridge.encode(obs), state, scopes, rng, forced)
        prefix = self.bridge.prefix(update.latent)
        return update, prefix

    def policy(self, obs, menu, prefix):
        if prefix is not None and hasattr(self, "menu_head"):
            return self.menu_head(self.bridge, menu, prefix, self.temperature)
        return self.bridge.policy(
            obs, [self.bridge.tokens(cmd) for cmd in menu], prefix, self.temperature
        )

    def valid(self, menu, scopes):
        commands = [
            cmd for cmd in menu if Action.parse(cmd).verb != "END" or len(scopes) > 1
        ]
        if len(set(commands)) != len(commands) or not commands:
            raise ValueError("need distinct legal commands")
        return commands

    @torch.no_grad()
    def forecast(self, current, command, prefix, past):
        """Frozen decoder predictions made with the chosen command, before step()."""
        predictions = []
        for variable in ("capacity_exceeded", "deadline_missed", "success"):
            query = self.bridge.tokens(f"After {command} predict {variable}. Y or N?")
            lp = self.bridge.policy(
                current + query,
                [self.bridge.tokens(x) for x in ("N", "Y")],
                prefix,
                1.0,
            )
            predictions.append(
                {
                    "variable": variable,
                    "value": bool(lp.argmax().item()),
                    "confidence": round(float(lp.max().exp()), 5),
                }
            )
        evidence = []
        if past:
            scores = torch.nn.functional.cosine_similarity(
                torch.stack(past), prefix.mean(0), dim=-1
            )
            evidence = scores.topk(min(2, len(past))).indices.tolist()
        return predictions, evidence
