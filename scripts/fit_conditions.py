import argparse
import json
from pathlib import Path
from time import process_time

import torch

from reasoner.training.condition_fit import dataset, fit, load_solver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=50000)
    parser.add_argument("--dev", type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    models = [load_solver(args.weights, i) for i in range(3)]
    start = process_time()
    train = dataset(models, "train", args.train)
    dev = dataset(models, "dev", args.dev)
    record = {
        "train": args.train,
        "dev": args.dev,
        "prepare_cpu_s": process_time() - start,
        "runs": [],
    }
    for seed in range(3):
        model, curve, seconds = fit(train[seed], dev[seed], seed)
        torch.save(model.state_dict(), args.out / f"selector-{seed}.pt")
        record["runs"].append({"seed": seed, "curve": curve, "fit_cpu_s": seconds})
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
