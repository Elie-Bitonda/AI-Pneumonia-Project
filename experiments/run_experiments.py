"""I expose validation and one bounded benchmark, never a full-grid command."""

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.experiment_training import SavedRoles, benchmark


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="Check saved membership and roles without opening X-rays.")
    bench = sub.add_parser("benchmark", help="Requires separate explicit authorization; no outer access.")
    bench.add_argument("--authorize-benchmark", action="store_true")
    bench.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    bench.add_argument("--epochs", type=int, choices=[1], required=True)
    bench.add_argument("--architecture", choices=["DenseNet-121"], required=True)
    bench.add_argument("--geometry", choices=["G1"], required=True)
    bench.add_argument("--contrast", choices=["C1"], required=True)
    bench.add_argument("--augmentation", choices=["A1"], required=True)
    bench.add_argument("--seed", type=int, choices=[42], required=True)
    bench.add_argument("--optimizer", choices=["AdamW"], required=True)
    bench.add_argument("--learning-rate", type=float, required=True)
    bench.add_argument("--weight-decay", type=float, required=True)
    bench.add_argument("--scheduler", choices=["none"], required=True)
    bench.add_argument("--batch-size", type=int, required=True)
    bench.add_argument("--fine-tuning", choices=["full", "head-only"], required=True)
    bench.add_argument("--workers", type=int, choices=[0], required=True)
    bench.add_argument("--precision", choices=["fp32"], required=True)
    bench.add_argument("--device", choices=["cuda"], required=True)
    bench.add_argument("--weights-path", type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "validate":
        roles = SavedRoles(PROJECT)
        print(json.dumps({"checks": roles.checks, "graph": roles.graph,
                          "outer_image_access": "LOCKED", "training_performed": False}, indent=2))
        return
    decisions = {key: getattr(args, key) for key in ["optimizer", "learning_rate", "weight_decay",
                 "scheduler", "batch_size", "fine_tuning", "workers", "precision"]}
    result = benchmark(PROJECT, authorized=args.authorize_benchmark, fold=args.fold,
                       epochs=args.epochs, architecture=args.architecture, geometry=args.geometry,
                       contrast=args.contrast, augmentation=args.augmentation, seed=args.seed,
                       decisions=decisions, weights_path=args.weights_path, device=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
