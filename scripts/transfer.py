"""CPU smoke by default, or supply a local causal LM. Writes one JSON object per arm."""

import argparse
import json
import tomllib
from pathlib import Path

import torch

from reasoner.agent import Agent
from reasoner.config import Config
from reasoner.envs.projects import FAMILIES
from reasoner.llm_bridge import Bytes, pretrained
from reasoner.training.experiment import trial
from reasoner.training.retrospective import LocalTeacher
from reasoner.training.trainer import Schedule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/tiny.toml",
    )
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--lm", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--temperature", type=float, default=12.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--probes", type=int, default=4)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--workflows", action="store_true")
    parser.add_argument("--two-pass", action="store_true")
    parser.add_argument("--menu-head", action="store_true")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--impossible", action="store_true")
    parser.add_argument("--enumerate-paths", action="store_true")
    args = parser.parse_args()
    if args.two_pass and not args.workflows:
        parser.error("--two-pass requires --workflows")
    if args.workflows and (args.impossible or args.save_dir or args.enumerate_paths):
        parser.error(
            "workflow study always enumerates transfer and uses feasible sources without saving arms"
        )
    if args.budget is None:
        args.budget = 13 if args.workflows else 9
    torch.set_num_threads(1)
    cfg = Config(**tomllib.loads(args.config.read_text()))
    schedule = (
        Schedule(**tomllib.loads(args.schedule.read_text()))
        if args.schedule
        else Schedule()
    )
    if args.quantized and (not args.lm or args.device != "cuda:0"):
        parser.error("4-bit requires --lm and --device cuda:0")
    torch.manual_seed(0)
    agent = Agent(
        cfg,
        *(pretrained(args.lm, args.quantized) if args.lm else ()),
        temperature=args.temperature,
    )
    if args.menu_head:
        from reasoner.training.action_head import MenuHead

        agent.menu_head = MenuHead(agent.bridge, cfg.width)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if "reasoner" in state:
            partial = state["reasoner"]
            required = {k for k in agent.state_dict() if not k.startswith("bridge.lm.")}
            if set(partial) != required:
                parser.error("incompatible reasoner checkpoint")
            agent.load_state_dict(partial, strict=False)
        else:
            agent.load_state_dict(state["model"])
    # Quantized weights are already placed. Move only trainable modules and buffers.
    for name, module in agent.named_modules():
        if not args.quantized or not name.startswith("bridge.lm"):
            module._apply(lambda t: t.to(args.device), recurse=False)
    if args.teacher:
        teacher = LocalTeacher.load(args.teacher)
        teacher.lm.to(args.device)
    elif args.lm:
        teacher = LocalTeacher(agent.bridge.lm, agent.bridge.tokenizer)
    else:
        from transformers import GPT2Config, GPT2LMHeadModel

        teacher = LocalTeacher(
            GPT2LMHeadModel(
                GPT2Config(
                    n_layer=1,
                    n_head=1,
                    n_embd=16,
                    n_positions=16384,
                    vocab_size=257,
                    bos_token_id=256,
                    eos_token_id=256,
                )
            ).to(args.device),
            Bytes(),
        )
    for seed in args.seeds:
        if args.workflows:
            from reasoner.training.workflow_study import study

            for record in study(
                agent,
                teacher,
                args.families,
                seed,
                schedule,
                args.budget,
                args.probes,
                args.log,
                args.two_pass,
            ):
                print(json.dumps(record), flush=True)
            continue
        for family in args.families:
            for record in trial(
                agent,
                teacher,
                family,
                seed,
                schedule,
                budget=args.budget,
                probes=args.probes,
                log=args.log,
                impossible=args.impossible,
                enumerate_paths=args.enumerate_paths,
                save_dir=args.save_dir,
            ):
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
