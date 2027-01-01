from torch.nn import functional as F


def masked_ce(logits, targets, mask):
    if not mask.any():
        return logits[mask].sum()
    return F.cross_entropy(logits[mask], targets[mask])


def actor_critic(logp, value, target, entropy, entropy_coef):
    advantage = target - value
    return -logp * advantage.detach() - entropy_coef * entropy, advantage.square()
