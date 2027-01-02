"""Fit candidate scores by marginalizing over two frozen solver distributions."""

from dataclasses import replace
from time import process_time

import torch

from ..envs.conditions import World, default, other
from .conditions import Memory, Selector, matches, mix
from .contextual import Student


def load_solver(folder, seed):
    model = Student("M1", seed)
    model.load_state_dict(
        torch.load(folder / f"M1-{seed}-full-16.pt", weights_only=True)
    )
    return model.eval().requires_grad_(False)


@torch.no_grad()
def distributions(model, cases):
    both = cases + [replace(c, field=other(c.field)) for c in cases]
    return model(model.prepare(both))[0].exp().chunk(2)


@torch.no_grad()
def dataset(models, split, size):
    if split not in ("train", "dev"):
        raise ValueError("test episodes cannot enter fitting")
    features, masks, labels = [], [], []
    outputs = [[] for _ in models]
    for start in range(0, size, 128):
        cases = []
        for i in range(start, min(size, start + 128)):
            world = World(split, i)
            source = world.source()
            public = world.observe(source, default(source.case))
            memory = Memory.build(public)
            queries = world.queries(source, n=1)
            features.append(memory.features)
            masks.append(matches(memory.key, [q.flags for q in queries]))
            labels.append(world.labels(queries))
            # The first three orders share the same catalog and request.
            cases.extend([queries[0].case, queries[-1].case])
        for model, output in zip(models, outputs, strict=True):
            ordinary, swapped = distributions(model, cases)
            probs = torch.stack((ordinary, swapped), 1).view(-1, 2, 2, 3)
            output.append(probs[:, [0, 0, 0, 1]])
    x, m, y = torch.stack(features), torch.stack(masks), torch.tensor(labels)
    return [(x, m, y, torch.cat(o)) for o in outputs]


def loss(selector, data):
    features, mask, labels, probs = data
    p = mix(selector(features), mask, probs[:, :, 0], probs[:, :, 1])
    return -p.gather(-1, labels.unsqueeze(-1)).clamp_min(1e-12).log().mean()


def fit(train, dev, seed, epochs=10):
    torch.manual_seed(seed)
    net = Selector()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    curve = []
    start = process_time()
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(train[0])).split(256):
            opt.zero_grad(set_to_none=True)
            ce = loss(net, [x[idx] for x in train])
            ce.backward()
            opt.step()
            total += float(ce.detach()) * len(idx)
        with torch.no_grad():
            curve.append(
                {
                    "epoch": epoch + 1,
                    "train_ce": total / len(train[0]),
                    "dev_ce": float(loss(net, dev)),
                }
            )
    return net.requires_grad_(False).eval(), curve, process_time() - start
