import argparse
import tomllib
from pathlib import Path

import torch

from reasoner.agent import Agent
from reasoner.config import Config
from reasoner.envs.toy import RECALL, TASKS, RecallToy, Toy
from reasoner.training.evaluation import drift, evaluate, metrics
from reasoner.training.rollout import collect
from reasoner.training.trainer import Schedule, Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/tiny.toml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--schedule", type=Path, help="TOML fields for Schedule")
    parser.add_argument("--temperature", type=float, default=12.0)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = Config(**tomllib.loads(args.config.read_text()))
    if args.steps < 1 or config.retrieval != "learned" or config.epsilon == 1:
        parser.error("smoke requires at least one update and a trainable selector")
    agent = Agent(config, temperature=args.temperature)
    with torch.no_grad():
        for b in agent.core.blocks:
            if config.concepts <= config.width:
                b.bank.weight.copy_(torch.eye(*b.bank.weight.shape))
    env = Toy()
    schedule = (
        Schedule(**tomllib.loads(args.schedule.read_text()))
        if args.schedule
        else Schedule(bank_interval=2)
    )
    trainer = Trainer(agent, {"linear"}, schedule, args.seed)
    reference = [b.bank.weight.clone() for b in agent.core.blocks]
    before = agent.bridge.output.weight.detach().clone()
    print(
        "bootstrap",
        trainer.bootstrap(
            [
                collect(agent, RecallToy(), t, args.seed + i)
                for i, t in enumerate(RECALL)
            ]
        ),
    )
    selector = agent.core.blocks[0].selector.net[-1].weight
    old = selector.detach().clone()
    for i in range(args.steps):
        episodes, losses = trainer.batch(env, TASKS[:2], args.seed + 10 * i, args.log)
        print(i, losses, metrics(episodes))
    print(
        "bridge delta",
        float((agent.bridge.output.weight.detach() - before).norm()),
        "selector delta",
        float((selector.detach() - old).norm()),
        "bank drift",
        drift(agent, reference),
    )
    assert not torch.equal(before, agent.bridge.output.weight) and not torch.equal(
        old, selector
    )
    for seed, m in evaluate(
        trainer, env, TASKS[2:], [args.seed, args.seed + 1]
    ).items():
        print("heldout", seed, m["score"], m["cost"])


if __name__ == "__main__":
    main()
