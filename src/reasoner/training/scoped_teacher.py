"""Matched reflection with a single frozen LM and an explicit parent channel."""

import json
from dataclasses import asdict

from .retrospective import (
    LABELS,
    Revision,
    condition,
    contradictions,
    grounded,
    validate,
)


def transcript(ep):
    # The next row's before field is the preceding action's observed consequence.
    rows = []
    for row in ep.steps:
        rows.append(
            [
                row.decision_id,
                row.observed,
                row.menu,
                row.menu[row.action],
                row.assumptions,
                row.predictions,
                row.evidence,
                row.reward,
            ]
        )
    return json.dumps([rows, ep.steps[-1].actual], separators=(",", ":"))


def reflect(teacher, ep, arm, donor=None, *, two_pass=False):
    """Final pass replaces preliminary judgements, never adding duplicate targets."""
    first, findings = _review(teacher, ep, arm, donor)
    if not two_pass:
        return first, findings
    final, findings = _review(teacher, ep, arm, donor, first)
    final.calls += first.calls
    final.tokens += first.tokens
    return final, findings


def child_evidence(ep, preliminary, row, enabled):
    """Fixed slots per public decision. A child points to a measured outcome."""
    if preliminary is None:
        return ""
    labels = {"success": "S", "deadline_missed": "D", "capacity_exceeded": "C"}
    slots = []
    for r in preliminary.revisions:
        child = ep.steps[r.decision_id]
        if enabled and row.parent in child.scopes[:-1] and r.contradicted:
            slots.append(
                f"{child.decision_id:02}{labels[r.contradicted]}{r.contradictory_evidence[0]:02}"
            )
        else:
            slots.append("-----")
    return (
        "Review again. Keep only necessary corrections. Child conflicts "
        "(id, S success / D deadline / C capacity, outcome id): "
        + " ".join(slots)
        + "\n"
    )


def _review(teacher, ep, arm, donor, preliminary=None):
    if arm not in "BCDS" or (arm == "S" and donor is None):
        raise ValueError("invalid reflection condition")
    prompt = (
        "Judge errors from visible evidence. Preserve sound decisions. Distinguish plan errors from execution errors. "
        "Trace columns: id, before, options, chosen, assumptions, predictions, earlier evidence, reward. Last entry is terminal feedback.\n"
        + transcript(ep)
    )
    raw = []
    findings = {}
    tokens = calls = 0
    for row in ep.steps:
        if len(row.menu) == 1:
            continue
        i = row.decision_id
        # The two outer choices are the information and plan decisions. Carry
        # verdict codes only, so no unrelated trajectory or outcome is exposed.
        ancestors = row.scopes[:-1]
        codes = []
        for scope in ancestors:
            source = donor if arm == "S" else findings
            codes.extend(source.get(scope, []))
        slots = ["X", "X"] if arm == "C" else (codes + ["X", "X"])[:2]
        context = (
            prompt
            + child_evidence(ep, preliminary, row, arm in ("D", "B"))
            + f"\nDecision {i}. Enclosing findings {' '.join(slots)}. "
            "X absent, P strategy error, E execution, I information, K correct, U uncertain, F infeasible.\n"
        )

        def select(question, options, context=context):
            nonlocal tokens, calls
            menu = " ".join(f"{LABELS[j]}={opt}" for j, opt in enumerate(options))
            probs, count = teacher.rank(
                context + question + " " + menu + "\nLetter:\n", len(options)
            )
            tokens += count
            calls += 1
            index = int(probs.argmax())
            return index, float(probs[index])

        options = [
            (kind, a)
            for a in grounded(row)
            for kind in ("strategy", "execution", "information")
        ]
        if not options or arm != "B":
            options.extend((k, "") for k in ("uncertain", "correct", "impossible"))
        # Constrain the diagnostic label to diagnostic actions, identically in all arms.
        options = [
            (k, a)
            for k, a in options
            if not a or (k == "information") == a.startswith("CALL ")
        ]
        support, _ = select(
            "Strongest evidence step (before action, supporting context)?", range(i + 1)
        )
        conflicts = [(-1, ""), *contradictions(ep, row)]
        choice, _ = select(
            "Which prediction is contradicted by measurable feedback?",
            ["none", *[f"{j} {v}" for j, v in conflicts[1:]]],
        )
        j, variable = conflicts[choice]
        after = [j] if variable else []
        assumption = next(
            (x for x in row.assumptions if f"implies {variable}=" in x), ""
        )
        idx, confidence = select(
            f"Context {support}. Contradiction {j} {variable or 'none'}. Verdict and action?",
            options,
        )
        kind, action = options[idx]
        code = {
            "strategy": "P",
            "execution": "E",
            "information": "I",
            "correct": "K",
            "uncertain": "U",
            "impossible": "F",
        }[kind]
        findings.setdefault(row.parent, []).append(code)
        raw.append(
            asdict(
                Revision(
                    i,
                    kind,
                    [support] + after,
                    action,
                    condition(row),
                    confidence,
                    not action,
                    variable,
                    [support],
                    after,
                    assumption,
                    "contradiction" if variable else "context",
                )
            )
        )
    report = validate(ep, raw)
    report.tokens = tokens
    report.calls = calls
    if report.rejected:
        raise ValueError("invalid structured model response")
    return report, findings
