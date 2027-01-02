"""One greedy failure, a public settlement, six treatments, no alternative executions."""

import random
from collections import deque
from dataclasses import replace
from functools import lru_cache
from time import perf_counter

import torch
from torch.nn import functional as F

from ..envs.context import (
    FIELDS,
    FORMS,
    MODES,
    NOISE,
    NUMBERS,
    answer,
    correction,
    generate,
    match,
    submit,
)
from .foundation import stream, train_cases


def competent(metrics):
    return (
        metrics["accuracy"] >= 0.9
        and min(metrics["family"].values()) >= 0.8
        and metrics["complete"] >= 0.75
        and metrics["relevant_tv"] > metrics["irrelevant_tv"]
    )


@lru_cache(maxsize=1)
def training_buffer():
    """Reconstruct the last 128 immediate prefixes of the fixed foundation stream."""
    # Retain row addresses only. The deterministic stream regenerates the
    # public cards without ever reading targets or executing the tasks.
    ids = deque(maxlen=128)
    for offset, n, delayed in stream():
        if not delayed:
            ids.extend(range(offset, offset + n))
    return tuple(train_cases(i, 1, False)[0] for i in ids)


def preservation(logp, reference, batch):
    if batch.split != "train" or len(reference) != 16 or reference.requires_grad:
        raise ValueError("preservation requires 16 frozen training distributions")
    return F.kl_div(logp, reference, reduction="batchmean", log_target=True)


def matched(source, target, rng, dev):
    """Keep the corrected command exactly fixed, change the other two contracts.

    Removing just one operating flag reverses which field applies. Reordering
    the menu must never change which command is scored.
    """
    cmd = source.menu[target]
    row = cmd.split()
    x, y = row[3], row[5]
    third = rng.choice([z for z in NUMBERS if z not in (x, y)])
    others = [m.split()[:2] for m in source.menu if m != cmd]
    rng.shuffle(others)
    menu = [
        cmd,
        " ".join((*others[0], "space", y, "ticks", third)),
        " ".join((*others[1], "space", third, "ticks", x)),
    ]
    rng.shuffle(menu)
    case = replace(
        source,
        template=FORMS[2 if dev else 3],
        menu=tuple(menu),
        noise=rng.choice(NOISE),
        split="dev_related" if dev else "related",
    )
    counter = replace(case, mode=rng.choice([MODES[1], MODES[2]]))
    return case, counter


@torch.no_grad()
def probes(student, source, target, seed, dev):
    rng = random.Random(seed)
    pairs = []
    for _ in range(100):
        pair = matched(source, target, rng, dev)
        if all(pair[0] != p[0] for p in pairs):
            pairs.append(pair)
        if len(pairs) == 10:
            break
    else:
        raise RuntimeError("insufficient distinct matched probes")
    related, counter = map(list, zip(*pairs, strict=True))
    aliases = [c.rename() for c in related]
    split = "dev" if dev else "test"
    candidates = [generate(split, seed, j)[0] for j in range(45)]
    candidates = [c for c in candidates if c.family != source.family]
    pool = student.prepare(candidates)
    greedy = student(pool)[0].argmax(1)
    keep = [j for j, c in enumerate(candidates) if int(greedy[j]) == answer(c)][:10]
    if len(keep) != 10:
        raise ValueError("too few mastered controls")
    # Also score the exception on entirely new catalogs and requirements.
    varied = [generate(related[0].split, seed, j)[0] for j in range(10)]
    cases = related + counter + aliases + varied
    prepared = student.prepare(cases)
    indices = [answer(c) for c in cases]
    assert all(
        related[j].menu[indices[j]] == source.menu[target]
        and indices[j] != indices[j + 10]
        for j in range(10)
    )
    return (
        prepared,
        indices,
        pool.rows(keep),
        [answer(candidates[j]) for j in keep],
        related + counter,
        pool.positions + prepared.positions,
    )


@torch.no_grad()
def oracle_key(student, source, receipt, tests):
    """Diagnostic only. Assume we know exactly which two flags form the key."""
    settled = receipt.removeprefix("settled against ")
    if settled not in FIELDS:
        raise ValueError("invalid receipt")

    def transform(c):
        if c.mode == source.mode and settled != source.field:
            return replace(c, field=FIELDS[1 - FIELDS.index(c.field)])
        return c

    batch = student.prepare([transform(c) for c in tests[-2]])
    return paired_accuracy(student(batch)[0], tests[1][:20])


def paired_accuracy(scores, labels):
    ok = scores[:20].argmax(1) == torch.as_tensor(labels[:20])
    return float((ok[:10] & ok[10:]).float().mean())


@torch.no_grad()
def measure(student, src, target, tests):
    batch, indices, controls, mastered, _, _ = tests
    p = student(batch)[0].exp()
    correct = p[torch.arange(40), indices].view(4, 10).mean(1)
    same = p[torch.arange(10, 20), indices[:10]].mean()
    retained = student(controls)[0].exp()[torch.arange(10), mastered].mean()
    return {
        "paired": paired_accuracy(p, indices),
        "local": float(student(src)[0][0, target].exp()),
        "related": float(correct[0]),
        "incorrect": float(same),
        "specificity": float(correct[0] - same),
        "counter_correct": float(correct[1]),
        "renamed": float(correct[2]),
        "varied": float(correct[3]),
        "retention": float(retained),
    }


def update(student, src, action, reward, target, arm, buffer, reference, coefficient):
    if src.split not in ("source", "dev_source") or reward != -1:
        raise ValueError("only one real failed source may train")
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001)
    extra = 0.0
    start = perf_counter()
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        lp = student(src)[0][0]
        if not step:
            behavior = lp[action].detach()
        # A clipped surrogate on a recorded greedy error. With known terminal
        # reward and a single free choice, use a fixed zero baseline.
        ratio = (lp[action] - behavior).exp()
        rl = -torch.minimum(reward * ratio, reward * ratio.clamp(0.8, 1.2))
        retro = -1.6 * lp[target]
        loss = {
            "R1": rl,
            "R2": rl + retro,
            "R3": rl + retro,
            "R4": retro,
            "R5": rl + retro,
        }[arm]
        loss.backward()
        if arm in ("R2", "R5"):
            # R2 performs the same replay and backward work with zero weight.
            tick = perf_counter()
            kl = preservation(student(buffer)[0], reference, buffer)
            (kl * (coefficient if arm == "R5" else 0.0)).backward()
            extra += perf_counter() - tick
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    return {
        "train_seconds": perf_counter() - start,
        "replay_seconds": extra,
        "source_positions": 4 * src.positions,
        "replay_positions": 4 * buffer.positions if arm in ("R2", "R5") else 0,
    }


def experiment(student, seed, n, coefficients, dev=False):
    initial = {
        k: p.detach().clone() for k, p in student.named_parameters() if p.requires_grad
    }

    @torch.no_grad()
    def restore():
        for k, p in student.named_parameters():
            if k in initial:
                p.copy_(initial[k])
                p.grad = None

    for i in range(n):
        start = perf_counter()
        trial = (100000 if dev else 900000) + seed * 10000 + i
        positions = 0
        with torch.no_grad():
            for attempt in range(100):
                case = generate(
                    "dev_source" if dev else "source", trial + attempt * 1000000, i
                )[0]
                src = student.prepare([case])
                positions += src.positions
                lp = student(src)[0][0]
                action = int(lp.argmax())
                ordinary = match(case.menu, case.field, case.value)
                if action == ordinary and float(lp[action].exp()) >= 0.6:
                    break
            else:
                raise RuntimeError("no confident default decision")
            reward, feedback = submit(case, action)
            target = correction(case.history()[0][0], case.menu, feedback)
            if reward != -1 or action == target:
                raise RuntimeError("expected failed default rule")
            (wrong,) = set(range(3)) - {action, target}
            prior = random.Random(trial).sample(
                [c for c in training_buffer() if c.family != case.family], 16
            )
            buffer = student.prepare(prior)
            reference = student(buffer)[0].detach()
            tests = probes(student, case, target, trial, dev)
            baseline = measure(student, src, target, tests)
        result = {
            "seed": seed,
            "trial": trial,
            "family": case.family,
            "kind": case.kind,
            "excluded": attempt,
            "action": action,
            "target": target,
            "wrong": wrong,
            "reward": reward,
            "feedback": feedback,
            "source_confidence": float(lp[action].exp()),
            "interactions": 1,
            "source_tokens": positions,
            "buffer_tokens": buffer.positions,
            "eval_tokens": tests[-1],
            "setup_seconds": perf_counter() - start,
            "R0": baseline,
            "oracle_key": oracle_key(student, case, feedback, tests),
            "cost": {},
        }
        arms = [("R1", "R1", 0.0), ("R2", "R2", 0.0)]
        if not dev:
            arms.extend([("R3", "R3", 0.0), ("R4", "R4", 0.0)])
        arms.extend([("R5", f"R5_{c}" if dev else "R5", c) for c in coefficients])
        try:
            for arm, label, coefficient in arms:
                restore()
                cost = update(
                    student,
                    src,
                    action,
                    reward,
                    wrong if arm == "R3" else target,
                    arm,
                    buffer,
                    reference,
                    coefficient,
                )
                start = perf_counter()
                result[label] = measure(student, src, target, tests)
                result["cost"][label] = dict(
                    **cost, eval_seconds=perf_counter() - start, coefficient=coefficient
                )
        finally:
            restore()
        yield result
