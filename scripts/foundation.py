import argparse
import json
from pathlib import Path

import torch

from reasoner.training.foundation import fit

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=["M0", "M1", "M2", "M3"],
        choices=["M0", "M1", "M2", "M3"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ablation", nargs="+", default=["full"])
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--save", type=Path)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for mode in args.modes:
            for ablation in args.ablation:
                path = (
                    args.save / f"{mode}-{seed}-{ablation}-{args.width}.pt"
                    if args.save
                    else None
                )
                resume = (
                    args.resume / f"{mode}-{seed}-{ablation}-{args.width}.pt"
                    if args.resume
                    else None
                )
                for record in fit(
                    mode,
                    seed,
                    ablation,
                    args.width,
                    args.split,
                    args.limit,
                    args.lr,
                    args.batch,
                    path,
                    resume,
                ):
                    print(json.dumps(record), flush=True)
