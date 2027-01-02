"""Paired reflection study. The privileged audit runs after all updates."""

from copy import deepcopy
from dataclasses import asdict
from statistics import mean
from time import perf_counter

import torch

from ..agent import Scopes
from ..envs.protocol import Action
from ..envs.workflow import Job, Workflow, generate, simulate
from .experiment import Cost
from .retrospective import Report
from .rollout import collect
from .routing import FrozenSelection
from .scoped_teacher import reflect
from .single_failure import Learner, freeze_concepts
from .transition import recurrent_input
from .workflow_audit import attribution, completions, grade


@torch.no_grad()
def success_mass(agent, task, routing=None):
    """Sum held-out winning path mass without giving the model a reduced menu."""
    if not task.transfer:
        raise ValueError("cannot enumerate a training project")
    spec, mode, outage = generate(task)
    wins = [
        c for c in completions(spec, ()) if not outage and simulate(spec, mode, c)[0]
    ]
    rng = torch.Generator(device=agent.version.device).manual_seed(task.seed)
    interactions = 0

    def visit(env, obs, state, reference, scopes, paths, previous=None, reward=None):
        nonlocal interactions
        if not paths:
            return 0.0
        menu = env.commands()
        tokens = agent.bridge.tokens(obs.text())
        frame = recurrent_input(agent.bridge, tokens, previous, reward)
        if routing is None:
            u, prefix = agent.advance(frame, state, scopes.stack, rng)
        else:
            u, prefix, reference = routing.advance(
                agent, frame, state, scopes.stack, rng, reference
            )
        p = (
            agent.policy(tokens, menu, prefix).double().softmax(0).tolist()
            if len(menu) > 1
            else [1.0]
        )
        checkpoint = rng.get_state()
        score = 0.0
        for j, command in enumerate(menu):
            suffix = (
                [seq[1:] for seq in paths if seq[0] == j] if len(menu) > 1 else paths
            )
            if not suffix:
                continue
            if not suffix[0]:
                # All remaining commands have unit probability.
                score += p[j]
                continue
            child = deepcopy(env)
            nested = deepcopy(scopes)
            action = Action.parse(command)
            nested.apply(state.step, action)
            next_obs, reward_after, _, _ = child.step(action)
            interactions += 1
            rng.set_state(checkpoint)
            score += p[j] * visit(
                child,
                next_obs,
                u.state,
                reference,
                nested,
                suffix,
                command,
                reward_after,
            )
        return score

    env = Workflow()
    value = visit(
        env,
        env.reset(task.seed, task),
        agent.core.start(),
        routing.core.start() if routing else None,
        Scopes(),
        wins,
    )
    return value, interactions


def evaluate(agent, projects, routing):
    with Cost(agent) as meter:
        paths = [success_mass(agent, t, routing) for t in projects]
    return {
        "success_probability": mean(p for p, _ in paths),
        "eval_tokens": meter.tokens,
        "eval_seconds": meter.seconds,
        "eval_interactions": sum(n for _, n in paths),
    }


def study(
    agent,
    teacher,
    families,
    seed,
    schedule,
    budget=13,
    probes=1,
    log=None,
    two_pass=False,
):
    if len(set(families)) < 2 or probes <= 0:
        raise ValueError(
            "need at least two families to shuffle unrelated parents and a positive probe count"
        )
    freeze_concepts(agent)
    initial = {
        n: p.detach().cpu().clone()
        for n, p in agent.named_parameters()
        if p.requires_grad
    }
    version = int(agent.version)

    def restore():
        with torch.no_grad():
            for n, p in agent.named_parameters():
                if n in initial:
                    p.copy_(initial[n])
                    p.grad = None
            agent.version.fill_(version)

    routing = FrozenSelection(agent)
    sources = []
    for f, family in enumerate(families):
        interactions = 0
        with Cost(agent) as meter:
            for attempt in range(10):
                source = Job(family, seed * 100 + 10 * f + attempt, budget=budget)
                ep = collect(agent, Workflow(), source, source.seed)
                interactions += len(ep.steps)
                if ep.steps[-1].reward < 0:
                    break
            else:
                raise RuntimeError("no failure")
        if log:
            ep.append(log)
        start = perf_counter()
        report, findings = reflect(teacher, ep, "D", two_pass=two_pass)
        sources.append(
            (source, ep, meter, interactions, report, findings, perf_counter() - start)
        )
    for f, (task, ep, collection, interactions, hierarchical, _, duration) in enumerate(
        sources
    ):
        donor = sources[f - 1]
        projects = [
            Job(task.family, 10000000 + seed * 10000 + f * 1000 + i, True, budget)
            for i in range(probes)
        ]
        before = evaluate(agent, projects, None)
        results = []
        try:
            for arm in "ABCDS":
                restore()
                start = perf_counter()
                if arm == "A":
                    report = Report([])
                elif arm == "D":
                    report = hierarchical
                else:
                    report, _ = reflect(
                        teacher,
                        ep,
                        arm,
                        donor[5] if arm == "S" else None,
                        two_pass=two_pass,
                    )
                elapsed = duration if arm == "D" else perf_counter() - start
                learner = Learner(agent, arm if arm != "S" else "D", schedule)
                with Cost(agent) as cost:
                    losses = learner.update(ep, report)
                del learner
                after = evaluate(agent, projects, routing)
                transfer = after["success_probability"] - before["success_probability"]
                results.append(
                    {
                        "arm": arm,
                        "two_pass": two_pass,
                        "seed": seed,
                        "family": task.family,
                        "source": task.id,
                        "donor": donor[0].id if arm == "S" else None,
                        "teacher_calls": report.calls,
                        "teacher_tokens": report.tokens,
                        "teacher_seconds": elapsed,
                        "source_tokens": collection.tokens,
                        "source_seconds": collection.seconds,
                        "source_interactions": interactions,
                        "train_tokens": cost.tokens,
                        "train_seconds": cost.seconds,
                        "before": before,
                        "after": after,
                        "transfer": transfer,
                        "transfer_per_1k_tokens": 1000
                        * transfer
                        / (collection.tokens + report.tokens + cost.tokens),
                        "transfer_per_second": transfer
                        / (collection.seconds + elapsed + cost.seconds),
                        "revisions": report.revisions,
                        **losses,
                    }
                )
        finally:
            restore()
        matched = results[2:]
        if (
            len({r["train_tokens"] for r in results}) != 1
            or len({r["teacher_calls"] for r in matched}) != 1
            or max(r["teacher_tokens"] for r in matched)
            > 1.05 * min(r["teacher_tokens"] for r in matched)
        ):
            raise ValueError("unmatched study budgets")
        truth = attribution(task, ep)
        for r in results:
            if r["arm"] != "A":
                r["audit"] = grade(truth, r["revisions"])
            r["revisions"] = [asdict(item) for item in r["revisions"]]
            r["decision_quality"] = truth
            r["realized_score"] = ep.steps[-1].info["score"]
            yield r
