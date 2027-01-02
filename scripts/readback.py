"""Measure whether a trained prefix exposes both public request fields."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from reasoner.envs.context import EXCEPTION, FIELDS, MODES, NOISE, NUMBERS
from reasoner.training.contextual import Student
from reasoner.training.foundation import evaluation


@torch.no_grad()
def readback(student):
    cases = list(evaluation("test", 36))
    predicted = []
    for i in range(0, len(cases), 108):
        _, logits = student(student.prepare(cases[i : i + 108]))
        predicted.append(logits)
    field, value = torch.cat(predicted).split([2, 6], dim=-1)
    field_ok = field.argmax(1) == torch.tensor([FIELDS.index(c.field) for c in cases])
    value_ok = value.argmax(1) == torch.tensor([NUMBERS.index(c.value) for c in cases])
    both = (field_ok & value_ok).float()
    return {
        "field": field_ok.float().mean().item(),
        "value": value_ok.float().mean().item(),
        "both": both.mean().item(),
        "memory": both[len(cases) // 2 :].mean().item(),
    }


@torch.no_grad()
def sensitivity(student):
    """Post-hoc one-field interventions, with the operating clause held out."""
    cases = list(evaluation("test", 36))[:216]
    cases = [replace(c, mode=MODES[1]) for c in cases]
    variants = {
        "requested_field": [
            replace(c, field=FIELDS[1 - FIELDS.index(c.field)]) for c in cases
        ],
        "condition": [replace(c, mode=EXCEPTION) for c in cases],
        "noise": [
            replace(c, noise=NOISE[(NOISE.index(c.noise) + 1) % len(NOISE)])
            for c in cases
        ],
    }

    def run(batch):
        values = []
        handle = student.agent.bridge.output.register_forward_hook(
            lambda m, i, out: values.append(out.mean(1))
        )
        try:
            p = student(student.prepare(batch))[0].exp()
        finally:
            handle.remove()
        return p, values[0]

    p, x = run(cases)
    scores = {}
    for name, batch in variants.items():
        q, y = run(batch)
        scores[name] = {
            "policy_tv": float((p - q).abs().sum(1).mean() * 0.5),
            "prefix_distance": float((x - y).norm(dim=1).mean()),
            "greedy_changes": int((p.argmax(1) != q.argmax(1)).sum()),
        }
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--adaptation", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    for mode in ("M0", "M1", "M2", "M3"):
        for seed in range(3):
            s = Student(mode, seed)
            s.load_state_dict(
                torch.load(
                    args.weights / f"{mode}-{seed}-full-16.pt", weights_only=True
                )
            )
            record = {"mode": mode, "seed": seed, **readback(s)}
            if mode == "M1" and args.adaptation:
                s.load_state_dict(
                    torch.load(
                        args.adaptation / f"M1-{seed}-full-16.pt", weights_only=True
                    )
                )
                record["before_adaptation"] = sensitivity(s)
            print(json.dumps(record))
