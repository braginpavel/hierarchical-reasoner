"""Optional action representation control. The original decoder is unchanged."""

import torch
from torch import nn
from torch.nn.functional import normalize


class MenuHead(nn.Module):
    def __init__(self, bridge, width):
        super().__init__()
        self.action = nn.Linear(bridge.project.in_features, width)
        self.state = nn.Linear(bridge.output.out_features, width)

    def forward(self, bridge, menu, prefix, temperature):
        with torch.no_grad():
            ids = [bridge.tokens(cmd) for cmd in menu]
            n = max(map(len, ids))
            device = prefix.device
            mask = (
                torch.arange(n, device=device)[None, :]
                < torch.tensor(list(map(len, ids)), device=device)[:, None]
            )
            x = bridge.embed([seq + [0] * (n - len(seq)) for seq in ids])
            h = bridge.run(x, mask, True).hidden_states[-1].float()
            representations = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        actions = normalize(self.action(representations), dim=-1)
        query = normalize(self.state(prefix.mean(0)), dim=-1)
        return (8 * (actions @ query) / temperature).log_softmax(0)
