"""Frozen-memory trials, with isolated PR #4 weight updates as controls."""

import random
from dataclasses import asdict
from time import process_time

import torch

from ..envs.conditions import CANDIDATES, World, default
from .adaptation import training_buffer, update
from .condition_fit import distributions, load_solver
from .conditions import Memory, Selector, matches, mix
from .contextual import Student


def score(probs, labels, applies):
    """Four blocks of n. The last contains independent, balanced fresh orders."""
    y = torch.tensor(labels)
    ok = probs.argmax(1) == y
    pos, neg, invariant, fresh = ok.chunk(4)
    onehot = torch.nn.functional.one_hot(y, 3)
    return {
        "paired": float((pos & neg).float().mean()),
        "positive": float(pos.float().mean()),
        "fresh": float(fresh.float().mean()),
        "unaffected": float(ok[~applies].float().mean()),
        "control": float(neg.float().mean()),
        "irrelevant": float(invariant.float().mean()),
        "action_brier": float((probs - onehot).square().sum(1).mean(0)),
    }


def identify(weights, truth):
    tied = weights == weights.max()
    return {
        "trigger": float(tied[truth]) / int(tied.sum()),
        "confidence": float(weights.max()),
        "trigger_brier": float(weights.square().sum() - 2 * weights[truth] + 1),
    }


def weight_control(student, initial, episode, arm, prepared, trial):
    """Exactly PR #4's updated policy, on a private copy without flag memory."""
    with torch.no_grad():
        for k, p in student.named_parameters():
            if k in initial:
                p.copy_(initial[k])
                p.grad = None
        failure = episode.failure
        c = failure.order.case
        src = student.prepare([c])
        prior = random.Random(trial).sample(
            [x for x in training_buffer() if x.family != c.family], 16
        )
        buffer = student.prepare(prior)
        reference = student(buffer)[0].detach()
    update(
        student,
        src,
        failure.action,
        -1.0,
        failure.correct,
        arm,
        buffer,
        reference,
        10.0,
    )
    with torch.no_grad():
        return student(prepared)[0].exp()


@torch.no_grad()
def select_source(model, world):
    for attempt in range(100):
        source = world.source(attempt)
        lp = model(model.prepare([source.case]))[0][0]
        action = int(lp.argmax())
        if action == default(source.case) and float(lp[action].exp()) >= 0.6:
            return world.observe(source, action), attempt
    raise RuntimeError("no confident default")


def explanation(public, world, memory, weights, orders, labels, predictions, probes):
    def describe(i):
        return {
            "flags": list(CANDIDATES[i]),
            "values": [memory.key[j] for j in CANDIDATES[i]],
            "history_matches": int(memory.features[i, 1]),
            "learned": float(weights[i]),
            "survives": bool(memory.survivors[i]),
        }

    def decision(j):
        return {
            "order": asdict(orders[j]),
            "correct": labels[j],
            "learned_action": int(predictions[j].argmax()),
            "probabilities": predictions[j].tolist(),
        }

    return {
        "failure": asdict(public.failure),
        "history_flags": [r.order.flags for r in public.history],
        "actual": world.indices,
        "candidates": [describe(i) for i in weights.argsort(descending=True).tolist()],
        "decisions": [decision(i) for i in (0, 10, 20, 30)],
        "probes": probes,
    }


def study(folder, models, seed, n=200):
    solver = load_solver(folder, seed)
    selector = Selector()
    selector.load_state_dict(
        torch.load(models / f"selector-{seed}.pt", weights_only=True)
    )
    selector.eval().requires_grad_(False)
    student = Student("M1", seed)
    student.load_state_dict(solver.state_dict())
    initial = {
        k: p.detach().clone() for k, p in student.named_parameters() if p.requires_grad
    }
    examples = set()
    for i in range(n):
        start = process_time()
        trial = seed * 100000 + i
        world = World("test", i, seed)
        public, excluded = select_source(solver, world)
        source = public.failure.order
        tick = process_time()
        memory = Memory.build(public)
        survivors = int(memory.survivors.sum())
        costs = {"build": process_time() - tick}
        states = {"one": memory}
        extra = {}
        # Each branch starts from the original history. Queries do not yet exist.
        if survivors > 1:
            for name in ("active", "random"):
                tick = process_time()
                flags = memory.choose_probe(trial, name == "active")
                receipt = world.probe(flags)
                second = Memory.build(public, receipt)
                states[name] = second
                extra[name] = {
                    "flags": flags,
                    "switched": receipt.switched,
                    "survivors": int(second.survivors.sum()),
                }
                costs[name + "_probe"] = process_time() - tick
        tick = process_time()
        queries = world.queries(source)
        cases = [q.case for q in queries]
        # M1 sees only the catalog request. Six flags belong exclusively to memory.
        ordinary, swapped = distributions(solver, cases)
        costs["frozen_both"] = process_time() - tick
        tick = process_time()
        prepared = solver.prepare(cases)
        direct = solver(prepared)[0].exp()
        costs["frozen_only"] = process_time() - tick
        torch.testing.assert_close(direct, ordinary, atol=1e-5, rtol=1e-5)
        tick = process_time()
        mask = matches(memory.key, [q.flags for q in queries])
        costs["mask"] = process_time() - tick
        answers = {"frozen": ordinary}
        for arm in ("R4", "R5"):
            tick = process_time()
            answers[arm] = weight_control(
                student, initial, public, arm, prepared, trial
            )
            costs[arm] = process_time() - tick
        weights = {}
        for name, state in states.items():
            for method in ("least_pair", "symbolic", "learned"):
                tag = name + "_" + method
                tick = process_time()
                if method == "symbolic":
                    w = state.symbolic()
                elif method == "least_pair":
                    w = state.least_pair(trial)
                else:
                    w = selector(state.features)
                weights[tag] = w
                answers[tag] = mix(w, mask, ordinary, swapped)
                costs[tag] = process_time() - tick
        # The evaluator is the only consumer of query labels and the private rule.
        tick = process_time()
        truth = CANDIDATES.index(world.indices)
        labels = world.labels(queries)
        applies = torch.tensor([world.applies(q.flags) for q in queries])
        weights["oracle"] = torch.eye(21)[truth]
        answers["oracle"] = mix(weights["oracle"], mask, ordinary, swapped)
        costs["oracle_with_labels"] = process_time() - tick
        metrics = {k: score(v, labels, applies) for k, v in answers.items()}
        for k, w in weights.items():
            metrics[k].update(identify(w, truth))
        kind = "single" if len(world.indices) == 1 else "pair"
        seen = [r.order.flags for r in public.history]
        familiar = all(
            any(flags[j] == source.flags[j] for flags in seen) for j in world.indices
        )
        novel_controls = sum(
            any(
                all(
                    tuple(q.flags[j] for j in pair) != tuple(flags[j] for j in pair)
                    for flags in seen
                )
                for pair in CANDIDATES[6:]
            )
            for q in queries[10:20]
        )
        learned = weights["one_learned"]
        top = int(learned.argmax())
        result = {
            "learned_top_size": len(CANDIDATES[top]),
            "learned_top_history_matches": int(memory.features[top, 1]),
            "learned_contradicted_mass": float(learned[~memory.survivors].sum()),
            "all_trigger_values_familiar": familiar,
            "novel_controls": novel_controls,
            "seed": seed,
            "episode": i,
            "trial": trial,
            "kind": kind,
            "condition": world.indices,
            "history": len(public.history),
            "excluded": excluded,
            "survivors": survivors,
            "extra": extra,
            "metrics": metrics,
            "cpu_s": costs,
            "total_cpu_s": process_time() - start,
        }
        example = None
        category = (kind, survivors == 1, bool(memory.survivors[top]))
        if category not in examples or (
            i > 0
            and survivors > 1
            and metrics["one_learned"]["paired"] < 0.5
            and "miss" not in examples
        ):
            examples.add(category if category not in examples else "miss")
            example = explanation(
                public,
                world,
                memory,
                weights["one_learned"],
                queries,
                labels,
                answers["one_learned"],
                extra,
            )
            example.update(
                seed=seed, episode=i, paired=metrics["one_learned"]["paired"]
            )
        yield result, example
