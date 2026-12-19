"""Single-run entry point. See README.md for the full experiment workflow."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sam_study.config import Config, load_config
from sam_study.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the controlled SAM/SGD/RP experiments")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--method", choices=["sgd", "sam", "rp", "early_sam", "late_sam", "swa"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rho", type=float)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--download", action="store_true", default=None)
    parser.add_argument("--measure-every", type=int)
    parser.add_argument("--measure-final", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-epoch", type=int,
                        help="Pause at an epoch boundary without changing the total cosine schedule")
    args = parser.parse_args()
    if args.resume and not args.config:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = Config.from_dict(saved["config"])
    else:
        config = load_config(args.config)
    for key in ("method", "seed", "rho", "device", "workers", "epochs", "batch_size", "data_dir",
                "output_dir", "download", "measure_every", "measure_final", "checkpoint_every"):
        value = getattr(args, key)
        if value is not None:
            setattr(config, key, value)
    run_dir = args.run_dir or (args.resume.parent if args.resume else None)
    train(config, run_dir, args.resume, args.stop_after_epoch)


if __name__ == "__main__":
    main()
