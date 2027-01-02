"""Rescore fixed development prefixes to separate length and temperature effects."""

import json
from statistics import mean

import torch

from reasoner.training.control import Setting, context, model, source


@torch.no_grad()
def inspect():
    a = model(Setting())
    scores = []
    for i in range(9):
        ep, _, _, _, _ = source(a, i, 1000 + i)
        row = ep.steps[1]
        lp, _, prefix = context(a, ep)
        commands = [a.bridge.tokens(cmd) for cmd in row.menu]
        logits, targets, valid = a.bridge.decode(row.observation, commands, prefix)
        logp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        summed = logp.masked_fill(~valid, 0).sum(1)
        assert torch.allclose((summed / a.temperature).log_softmax(0), lp)
        lengths = valid.sum(1)
        if lengths.min() < lengths.max():
            scores.append((summed, lengths))
    result = {"unequal_menus": len(scores), "dev_cases": 9}
    for t in (1, 4, 12):
        data = {}
        for total, lengths in scores:
            mask = lengths == lengths.min()
            # Multiplying the per-token average by the mean command length
            # retains an approximately comparable logit scale.
            policies = {
                "uniform": torch.zeros_like(total),
                "sum": total,
                "length_adjusted": total / lengths * lengths.float().mean(),
            }
            for name, logits in policies.items():
                data.setdefault(name, []).append(
                    float((logits / t).softmax(0)[mask].sum())
                )
        result[f"T{t}"] = {name: mean(v) for name, v in data.items()}
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(inspect(), indent=2))
