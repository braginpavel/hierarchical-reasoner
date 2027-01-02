"""Public-only teacher contract and decision-time grounding for project tasks."""

import inspect
import json
import re
from dataclasses import asdict, dataclass, field, replace
from string import ascii_lowercase, ascii_uppercase
from typing import Protocol

import torch

from ..envs.projects import PROBE


@dataclass(frozen=True)
class Revision:
    decision_id: int
    failure_type: str
    evidence: list[int]
    proposed_alternative: str
    applicability: str
    confidence: float
    abstain: bool
    contradicted: str = ""
    supporting_context: list[int] = field(default_factory=list)
    contradictory_evidence: list[int] = field(default_factory=list)
    assumption: str = ""
    basis: str = "legacy"


@dataclass
class Report:
    revisions: list[Revision]
    rejected: int = 0
    tokens: int = 0
    calls: int = 0


class Reflector(Protocol):
    def reflect(self, episode, arm: str) -> Report: ...


def public_trace(ep, tree):
    """No seeds, simulator, task identifiers, annotations, scores from info or oracle."""
    trace = []
    for row in ep.steps:
        command = row.menu[row.action]
        if not tree and command.startswith(("BEGIN ", "END")):
            continue
        item = {
            "id": row.decision_id,
            "before": row.observed,
            "options": row.menu.copy(),
            "chosen": command,
            "expected": row.expected,
            "after": row.actual,
            "reward": row.reward,
        }
        if tree:
            item["parent"] = row.parent
        trace.append(item)
    return trace


def grounded(row):
    """Finite action grammar. An unknown resource limit cannot justify a plan swap."""
    if "limits=unknown" in row.observed and PROBE not in row.menu:
        # Workflow plans cannot be swapped based on limits learned at settlement.
        return []
    if PROBE in row.menu:
        return [] if row.menu[row.action] == PROBE else [PROBE]
    return [
        a for a in row.menu if a != row.menu[row.action] and a.startswith("CHOOSE ")
    ]


def condition(row):
    # Extractive applicability. Later evidence can explain a failure but never
    # supplies a new precondition or a previously unobserved resource value.
    return row.observed.split("\nOutput ", 1)[-1].split("\nFeedback ", 1)[0]


def measured(text):
    """Parse only the public after-action feedback channel."""
    feedback = text.partition("\nFeedback ")[2].strip()
    values = {}
    outcome = re.search(r"(?:^| )success=([01])(?: |$)", feedback)
    if outcome:
        values["success"] = outcome[1] == "1"
    usage = re.search(r"peak=(\d+) ticks=(\d+) limits=\((\d+), (\d+)\)", feedback)
    if usage:
        peak, ticks, space, deadline = map(int, usage.groups())
        values.update(capacity_exceeded=peak > space, deadline_missed=ticks > deadline)
    return values


def contradictions(ep, row):
    """A step j names the observation returned by executing action j."""
    for later in ep.steps[row.decision_id :]:
        outcomes = measured(later.actual)
        for p in row.predictions:
            key = p["variable"]
            if key in outcomes and outcomes[key] != p["value"]:
                yield later.decision_id, key


def evidence_valid(ep, row, r):
    i = row.decision_id
    if not row.predictions:
        # Legacy traces have no falsifiable forecasts.
        return (
            not r.contradicted
            and not r.contradictory_evidence
            and not r.assumption
            and not r.supporting_context
            and r.basis == "legacy"
            and any(j >= i for j in r.evidence)
        )
    support, after = r.supporting_context, r.contradictory_evidence
    if not isinstance(support, list) or not support or not isinstance(after, list):
        return False
    if any(type(j) != int or not 0 <= j <= i for j in support):
        return False
    if r.evidence != support + after:
        return False
    if not r.contradicted:
        return not after and not r.assumption and r.basis == "context"
    if not after or r.basis != "contradiction":
        return False
    pairs = set(contradictions(ep, row))
    return (
        any(
            p["variable"] == r.contradicted
            and r.assumption
            == f"{row.menu[row.action]} implies {r.contradicted}={p['value']}"
            for p in row.predictions
        )
        and r.assumption in row.assumptions
        and all((j, r.contradicted) in pairs for j in after)
    )


def validate(ep, raw):
    if not isinstance(raw, list):
        return Report([], 1)
    result = Report([])
    seen = set()
    for item in raw:
        try:
            r = Revision(**item)
            i = r.decision_id
            if type(i) != int or not 0 <= i < len(ep.steps) or i in seen:
                raise ValueError
            row = ep.steps[i]
            if (
                len(row.menu) < 2
                or type(r.abstain) != bool
                or type(r.confidence) not in (int, float)
                or not 0 <= r.confidence <= 1
                or not isinstance(r.evidence, list)
                or not r.evidence
                or any(type(j) != int or not 0 <= j < len(ep.steps) for j in r.evidence)
                or not evidence_valid(ep, row, r)
                or r.contradicted not in ["", *(p["variable"] for p in row.predictions)]
                or r.applicability != condition(row)
                or not r.applicability
            ):
                raise ValueError
            if r.abstain:
                if r.proposed_alternative != "" or r.failure_type not in (
                    "uncertain",
                    "impossible",
                    "correct",
                ):
                    raise ValueError
            elif (
                r.proposed_alternative not in grounded(row)
                or r.failure_type not in ("information", "execution", "strategy")
                or (r.failure_type == "information")
                != (r.proposed_alternative == PROBE)
            ):
                raise ValueError
            seen.add(i)
            result.revisions.append(r)
        except (ValueError, TypeError):
            result.rejected += 1
    return result


class ExternalTeacher:
    """Optional caller-supplied transport. No credentials or network client here."""

    def __init__(self, send, *, enabled=False):
        if not enabled:
            raise PermissionError("external reflection is disabled")
        self.send = send

    def reflect(self, episode, arm):
        raw, tokens = self.send(public_trace(episode, arm != "C"), arm)
        report = validate(episode, raw)
        report.tokens = tokens
        return report


LABELS = ascii_uppercase + ascii_lowercase


class LocalTeacher:
    """Constrained decoding over a finite set of typed proposals, one per decision."""

    def __init__(self, lm, tokenizer):
        self.lm = lm.eval().requires_grad_(False)
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path, quantized=False):
        from ..llm_bridge import pretrained

        return cls(*pretrained(path, quantized))

    @torch.no_grad()
    def rank(self, prompt, n):
        device = self.lm.get_input_embeddings().weight.device

        def encode(t):
            return self.tokenizer.encode(t, add_special_tokens=False)

        tokens = encode(prompt)
        choices = [encode(letter) for letter in LABELS[:n]]
        if any(len(x) != 1 for x in choices) or len({x[0] for x in choices}) != n:
            raise ValueError("teacher needs distinct single-token letter labels")
        if len(tokens) > getattr(
            self.lm.config, "max_position_embeddings", float("inf")
        ):
            raise ValueError(
                "teacher context too short for complete observed trajectory"
            )
        kwargs = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in inspect.signature(self.lm.forward).parameters
            else {}
        )
        output = self.lm(
            input_ids=torch.tensor([tokens], device=device), use_cache=False, **kwargs
        )
        return output.logits[0, -1, [x[0] for x in choices]].float().softmax(0), len(
            tokens
        )

    def reflect(self, episode, arm):
        if arm not in ("B", "C", "D"):
            raise ValueError(arm)
        tree = arm != "C"
        trace = json.dumps(public_trace(episode, tree), separators=(",", ":"))
        instruction = (
            "Review nested decisions by parent scope. Distinguish a bad plan from a bad implementation under a good plan."
            if tree
            else "Review this sequence of actions independently in chronological order."
        )
        prompt = (
            instruction
            + " Use the final outcome as evidence. Judge only what could be known at that decision.\n"
            + trace
        )
        raw = []
        findings = {}
        total = 0
        for row in episode.steps:
            if len(row.menu) == 1:
                continue
            i = row.decision_id
            options = [
                (kind, a)
                for a in grounded(row)
                for kind in (
                    ("information",) if a == PROBE else ("strategy", "execution")
                )
            ]
            if arm != "B" or not options:
                options.extend((k, "") for k in ("correct", "uncertain", "impossible"))
            # Top-down treatment: carry the teacher's actual verdicts for
            # enclosing scopes into descendant queries. No simulator labels.
            ancestors = (
                [
                    entry
                    for scope in row.scopes[:-1]
                    for entry in findings.get(scope, [])
                ]
                if tree
                else []
            )
            context = f"\nOuter scope findings: {ancestors}" if ancestors else ""
            menu = "\n".join(
                f"{chr(65 + j)} {kind} {a or 'leave unchanged'}"
                for j, (kind, a) in enumerate(options)
            )
            query = f"{prompt}{context}\nClassify decision {i} and choose a correction if justified.\n{menu}\nAnswer with one letter:\n"
            probs, count = self.rank(query, len(options))
            total += count
            idx = int(probs.argmax())
            kind, alt = options[idx]
            findings.setdefault(row.parent, []).append((i, kind, alt))
            raw.append(
                asdict(
                    Revision(
                        i,
                        kind,
                        [i, len(episode.steps) - 1],
                        alt,
                        condition(row),
                        float(probs[idx]),
                        not alt,
                    )
                )
            )
        return replace(validate(episode, raw), tokens=total)
