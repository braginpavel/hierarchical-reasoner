"""Matched reflection with a single frozen LM and an explicit parent channel."""

import json
from dataclasses import asdict

from .retrospective import LABELS, Revision, condition, grounded, validate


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


def reflect(teacher, ep, arm, donor=None):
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
            prompt + f"\nDecision {i}. Enclosing findings {' '.join(slots)}. "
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
        evidence, _ = select(
            "Strongest evidence step (after its action)?", range(len(ep.steps))
        )
        variables = [""] + [p["variable"] for p in row.predictions]
        violation, _ = select(
            f"Which prediction does the outcome at step {evidence} contradict?",
            ["none", *variables[1:]],
        )
        idx, confidence = select(
            f"Evidence step {evidence}, contradicted prediction {variables[violation] or 'none'}. Verdict and action?",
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
                    [evidence],
                    action,
                    condition(row),
                    confidence,
                    not action,
                    variables[violation],
                )
            )
        )
    report = validate(ep, raw)
    report.tokens = tokens
    report.calls = calls
    if report.rejected:
        raise ValueError("invalid structured model response")
    return report, findings
