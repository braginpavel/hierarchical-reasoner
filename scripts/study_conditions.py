import argparse
import json
from pathlib import Path

import torch

from reasoner.training.condition_study import study

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--examples", required=True, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args()
    torch.set_num_threads(1)
    with args.examples.open("w") as out:
        for seed in args.seeds:
            for record, example in study(args.weights, args.models, seed, args.n):
                print(json.dumps(record), flush=True)
                if example:
                    print(json.dumps(example), file=out)
