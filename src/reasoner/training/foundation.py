"""Independent supervised orders, one pass. No retrospective targets here."""

import math
from dataclasses import replace
from time import perf_counter

import torch

from ..envs.context import FAMILIES, FIELDS, NOISE, NUMBERS, answer, generate
from .contextual import Student

MILESTONES = (0, 100, 1000, 5000, 10000)


def train_cases(i, n, delayed):
    return [generate("train", 13, j, delayed)[0] for j in range(i, i + n)]


def stream(size=12):
    """Fixed order and delays for both the foundation learner and prefix replay."""
    if size < 1:
        raise ValueError("positive batch size required")
    offset = step = 0
    for limit in MILESTONES:
        while offset < limit:
            n = min(size, limit - offset)
            yield offset, n, step % 2 == 1
            offset += n
            step += 1


def evaluation(split, groups):
    for delay in (False, True):
        for reserved in (False, True):
            for i in range(groups):
                yield from generate(
                    split,
                    570 + int(reserved) * 10 + delay,
                    i,
                    delay,
                    composition=reserved,
                )


@torch.no_grad()
def evaluate(student, split, groups=36):
    cases = list(evaluation(split, groups))
    n = 3 * groups
    perturbed = [
        replace(c, noise=NOISE[(NOISE.index(c.noise) + 1) % len(NOISE)]) for c in cases
    ]

    def score(data):
        result = []
        for start in range(0, len(data), n):
            batch = student.prepare(data[start : start + n])
            result.append(student(batch)[0])
        return torch.cat(result)

    lp = score(cases)
    p = lp.exp()
    greedy = lp.argmax(-1)
    target = torch.tensor([answer(c) for c in cases])
    ok = (greedy == target).float()
    conf = p.max(1).values
    ece = 0.0
    for j in range(10):
        mask = (conf * 10).long().clamp_max(9) == j
        if mask.any():
            ece += float((conf[mask] - ok[mask]).sum().abs() / len(ok))
    prob = p.gather(1, target[:, None]).flatten()
    triples = ok.view(-1, 3)
    policy_delta = (p.view(-1, 3, 3) - p.view(-1, 3, 3).roll(1, dims=1)).abs().sum(
        2
    ) * 0.5
    noise = score(perturbed)
    return {
        "n": len(cases),
        "accuracy": ok.mean().item(),
        "correct_probability": prob.mean().item(),
        "complete": triples.prod(1).mean().item(),
        "memory": ok[2 * n :].mean().item(),
        "current": ok[: 2 * n].mean().item(),
        "composition": ok.reshape(2, 2, n)[:, 1].mean().item(),
        "family": {
            f: float(ok[torch.tensor([c.family == f for c in cases])].mean())
            for f in FAMILIES
        },
        "entropy": float(-(lp * p).sum(1).mean()),
        "ece": ece,
        "relevant_tv": policy_delta.mean().item(),
        "irrelevant_tv": float((p - noise.exp()).abs().sum(1).mean() * 0.5),
        "noise_agreement": float((greedy == noise.argmax(-1)).float().mean()),
    }


def fit(
    mode,
    seed,
    ablation="full",
    width=16,
    split="dev",
    limit=10000,
    lr=0.003,
    size=12,
    save=None,
    resume=None,
):
    if size <= 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("positive batch size and learning rate required")
    if limit not in MILESTONES:
        raise ValueError(limit)
    student = Student(mode, seed, ablation, width)
    if resume:
        student.load_state_dict(torch.load(resume, weights_only=True))
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    seen = tokens = 0
    batches = stream(size)
    seconds = 0.0
    for stop in MILESTONES:
        if stop > limit:
            return
        start = perf_counter()
        while seen < stop:
            offset, n, delayed = next(batches)
            cases = train_cases(offset, n, delayed)
            batch = student.prepare(cases)
            opt.zero_grad(set_to_none=True)
            lp, readback = student(batch)
            loss = torch.nn.functional.nll_loss(
                lp, torch.tensor([answer(c) for c in cases])
            )
            if readback is not None:
                for logits, labels in zip(
                    readback.split([2, 6], dim=-1),
                    (
                        [FIELDS.index(c.field) for c in cases],
                        [NUMBERS.index(c.value) for c in cases],
                    ),
                    strict=True,
                ):
                    loss = loss + 0.5 * torch.nn.functional.cross_entropy(
                        logits, torch.tensor(labels)
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = lr * (
                0.55 + 0.45 * math.cos(math.pi * seen / 10000)
            )
            opt.step()
            seen += n
            tokens += batch.positions
        seconds += perf_counter() - start
        result = evaluate(student, split)
        if save and seen == limit:
            torch.save(student.state_dict(), save)
        yield dict(
            epoch=2 if resume else 1,
            mode=mode,
            seed=seed,
            ablation=ablation,
            width=width,
            parameters=sum(p.numel() for p in params),
            split=split,
            examples=seen,
            train_tokens=tokens,
            train_seconds=seconds,
            lr=lr,
            size=size,
            **result,
        )
