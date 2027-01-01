import pytest
import torch

from reasoner.agent import Agent
from reasoner.concept_bank import sample
from reasoner.training.losses import masked_ce


@pytest.mark.parametrize("epsilon", [0.0, 0.1, 1.0])
def test_sample(epsilon):
    logits = torch.tensor([1.0, -2.0, 4.0, 0.2], requires_grad=True)
    draw = sample(logits, 4, epsilon, torch.Generator().manual_seed(7))
    assert len(set(draw.ids.tolist())) == 4
    remaining = list(range(4))
    expected = 0
    for idx in draw.ids.tolist():
        p = logits[remaining].softmax(0)[remaining.index(idx)]
        expected = expected + ((1 - epsilon) * p + epsilon / len(remaining)).log()
        remaining.remove(idx)
    torch.testing.assert_close(draw.logp, expected)
    again = sample(logits, 4, epsilon, None, draw.ids.tolist())
    torch.testing.assert_close(again.logp, expected)
    if epsilon < 1:
        draw.logp.backward()
        assert logits.grad.norm() > 0


def test_shapes_state_and_gradient(agent, config):
    b = agent.bridge
    ids = b.tokens("a" * 50)
    assert [len(x) for x in b.encode(ids)] == [23, 23, 5]
    start = agent.core.start()
    slot_ids = agent.core.memory.slot_ids.detach().clone()
    u, p = agent.advance(ids, start, [-1], torch.Generator())
    assert p.shape == (4, 32) and u.latent.shape == (10, 16)
    assert u.state.memory.shape == (5, 16) and not torch.equal(
        u.state.memory, start.memory
    )
    assert u.state.memory.grad_fn and u.state.detach().memory.grad_fn is None
    v, q = agent.advance(ids, u.state, [-1], torch.Generator())
    assert v.draws.keys() == {2}
    assert u.state.held[0] is v.state.held[0]
    assert torch.equal(slot_ids, agent.core.memory.slot_ids)
    b.ce(ids, b.tokens("WRITE inc"), q).backward()
    for w in [
        b.project.weight,
        b.output.weight,
        agent.core.memory.initial,
        agent.core.blocks[0].attn.in_proj_weight,
    ]:
        assert w.grad.norm() > 0
    assert all(not w.requires_grad and w.grad is None for w in b.lm.parameters())
    assert all(block.bank.weight.grad is None for block in agent.core.blocks)


def test_causal_and_padding(agent):
    b = agent.bridge
    a = b.tokens("a")
    z = b.tokens("b" * 6)
    x = b.tokens("bc" + "a" * 4)
    h = next(iter(b.encode(z)))
    torch.testing.assert_close(h[:1], next(iter(b.encode(x)))[:1])
    logits, _, mask = b.decode(a, [a, z, x])
    torch.testing.assert_close(logits[1, :2], logits[2, :2])
    torch.testing.assert_close(logits[0, :2], b.decode(a, [a])[0][0])
    assert mask.sum() == len(a) + len(z) + len(x)


def test_mask():
    x = torch.randn(2, 3, 7, requires_grad=True)
    y = torch.tensor([[1, 2, -999], [2, -999, -999]])
    mask = y >= 0
    loss = masked_ce(x, y, mask)
    torch.testing.assert_close(
        loss, -x.log_softmax(-1)[mask].gather(1, y[mask].unsqueeze(1)).mean()
    )
    loss.backward()
    assert x.grad[~mask].abs().sum() == 0
    assert masked_ce(x, y, ~torch.ones_like(mask)) == 0


def test_real_transformers_offline(config):
    from transformers import GPT2Config, GPT2LMHeadModel

    lm = GPT2LMHeadModel(
        GPT2Config(n_embd=16, n_head=2, n_layer=1, vocab_size=257, n_positions=64)
    )
    a = Agent(config, lm)
    _, p = a.advance([1, 2], a.core.start(), [-1], torch.Generator())
    a.bridge.ce([1, 2], [3, 4], p).backward()
    assert a.bridge.project.weight.grad.norm() > 0
    assert all(w.grad is None for w in lm.parameters())
