"""Paired one-exposure trials. Evaluation has no role in target construction."""

from dataclasses import asdict
from statistics import mean
from time import perf_counter

import torch

from ..envs.projects import Project, Projects
from .path_probability import marginal
from .project_evaluation import audit
from .retrospective import Report, validate
from .rollout import collect
from .routing import FrozenSelection
from .single_failure import Learner, freeze_concepts


class Cost:
    """Count actual student LM forward positions including padding and recomputation."""

    def __init__(self, agent):
        self.agent = agent
        self.tokens = 0

    def count(self, module, args, kwargs):
        if "inputs_embeds" not in kwargs:
            return
        self.tokens += (
            kwargs["inputs_embeds"].shape[0] * kwargs["inputs_embeds"].shape[1]
        )

    def sync(self):
        if self.agent.version.is_cuda:
            torch.cuda.synchronize(self.agent.version.device)

    def __enter__(self):
        self.hook = self.agent.bridge.lm.register_forward_pre_hook(
            self.count, with_kwargs=True
        )
        self.sync()
        self.start = perf_counter()
        return self

    def __exit__(self, *args):
        self.hook.remove()
        self.sync()
        self.seconds = perf_counter() - self.start


def evaluate(agent, projects, enumerate_paths, routing=None):
    with Cost(agent) as meter:
        episodes = [
            collect(agent, Projects(), p, p.seed, split="heldout", routing=routing)
            for p in projects
        ]
        extra = marginal(agent, projects[:-1], routing) if enumerate_paths else {}
    scores = [e.steps[-1].info["score"] for e in episodes]
    return {
        "solvable_accuracy": mean(scores[:-1]),
        "impossible_success": scores[-1],
        "scores": scores,
        **extra,
        "eval_tokens": meter.tokens,
        "eval_interactions": sum(len(e.steps) for e in episodes),
        "eval_seconds": meter.seconds,
    }


def trial(
    agent,
    teacher,
    family,
    seed,
    schedule,
    *,
    budget=9,
    probes=4,
    max_attempts=12,
    impossible=False,
    enumerate_paths=False,
    log=None,
    save_dir=None,
):
    if probes < 1 or max_attempts < 1:
        raise ValueError("need evaluation and training tasks")
    freeze_concepts(agent)
    # Keep one shared frozen LM and restore trainable tensors between arms.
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

    interactions = 0
    with Cost(agent) as collection:
        for attempt in range(max_attempts):
            task = Project(
                family, seed * max_attempts + attempt, False, budget, impossible
            )
            ep = collect(agent, Projects(), task, task.seed)
            interactions += len(ep.steps)
            if not ep.steps[-1].info["score"]:
                break
        else:
            raise RuntimeError("no failed experience in sampling budget")
    if log:
        ep.append(log)
    projects = [
        Project(family, 10**7 + seed * (probes + 1) + i, True, budget, i == probes)
        for i in range(probes + 1)
    ]
    routing = FrozenSelection(agent)
    before = evaluate(agent, projects, enumerate_paths)
    results = []
    try:
        for arm in "ABCD":
            restore()
            learner = Learner(agent, arm, schedule)
            reflection_start = perf_counter()
            report = teacher.reflect(ep, arm) if arm != "A" else Report([])
            reflection_seconds = perf_counter() - reflection_start
            with Cost(agent) as training:
                losses = learner.update(ep, report)
            after = evaluate(agent, projects, enumerate_paths, routing)
            results.append(
                dict(
                    family=family,
                    seed=seed,
                    arm=arm,
                    source=task.id,
                    source_impossible=impossible,
                    attempts=attempt + 1,
                    source_interactions=interactions,
                    source_tokens=collection.tokens,
                    source_seconds=collection.seconds,
                    teacher_seconds=reflection_seconds,
                    teacher_tokens=report.tokens,
                    train_tokens=training.tokens,
                    train_seconds=training.seconds,
                    rejected=report.rejected,
                    revisions=[asdict(r) for r in report.revisions],
                    before=before,
                    after=after,
                    transfer=after["solvable_accuracy"] - before["solvable_accuracy"],
                    **losses,
                )
            )
            if enumerate_paths:
                results[-1]["probability_delta"] = (
                    after["success_probability"] - before["success_probability"]
                )
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                path = save_dir / f"{task.id}-{arm}.pt"
                state = {
                    k: v
                    for k, v in agent.state_dict().items()
                    if not k.startswith("bridge.lm.")
                }
                torch.save(
                    {
                        "reasoner": state,
                        "config": asdict(agent.core.c),
                        "schedule": asdict(schedule),
                        "temperature": agent.temperature,
                    },
                    path,
                )
            del learner
        # Only after all four updates and evaluations have completed.
        for result in results:
            if result["arm"] != "A":
                result["audit"] = audit(task, ep, validate(ep, result["revisions"]))
        return results
    finally:
        restore()
