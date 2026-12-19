"""Measure saved models under one fixed protocol, independently of training rho."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from sam_study.config import Config, load_config
from sam_study.data import build_data
from sam_study.measurement import evaluate, measure_model
from sam_study.models import build_model
from sam_study.training import comparison_protocol, synchronize
from sam_study.utils import atomic_json, fingerprint, seed_everything, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="Explicit final.pt or epoch checkpoint paths")
    parser.add_argument("--protocol-config", type=Path,
                        help="Read only its measurement settings; keep each checkpoint's dataset/model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-name", default="remeasured.json", help="Output filename beside each checkpoint")
    args = parser.parse_args()
    if (Path(args.output_name).name != args.output_name or Path(args.output_name).suffix != ".json"
            or args.output_name in {"summary.json", "config.json", "metadata.json"}):
        parser.error("output-name must be a separate filename, for example remeasured.json")
    measurement_config = load_config(args.protocol_config).measurement if args.protocol_config else None
    device = select_device(args.device)
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = Config.from_dict(saved["config"])
        if measurement_config:
            config.measurement = measurement_config
        config.device, config.workers, config.download = str(device), args.workers, args.download
        config.validate()
        torch.set_num_threads(config.cpu_threads)
        seed_everything(config.seed, config.deterministic)
        data = build_data(config)
        model = build_model(config.model, data.metadata["classes"]).to(device)
        model.load_state_dict(saved["model"])
        started = time.perf_counter()
        clean, test = evaluate(model, data.train_full, device), evaluate(model, data.test, device)
        result = dict(saved.get("summary", {}))
        protocol = comparison_protocol(config, saved["metadata"]["source_sha256"])
        result.update(run_id=path.parent.name, run_dir=str(path.parent.resolve()), checkpoint=path.name,
                      dataset=config.dataset, model=config.model, method=config.method, seed=config.seed,
                      epoch=saved["epoch"], training_rho=config.rho if config.method in {
                          "sam", "rp", "early_sam", "late_sam"} else None,
                      model_role="swa-average" if config.method == "swa" and saved["kind"] == "inference" else "base",
                      comparison_protocol=protocol, comparison_sha256=fingerprint(protocol),
                      train_loss=clean["loss"], train_accuracy=clean["accuracy"], test_loss=test["loss"],
                      test_accuracy=test["accuracy"], loss_gap=test["loss"] - clean["loss"],
                      accuracy_gap=clean["accuracy"] - test["accuracy"],
                      train_loss_count=clean["count"], test_count=test["count"],
                      initial_state_sha256=saved["metadata"]["initial_state_sha256"])
        result.update(measure_model(model, data.probe, device, config, data.metadata))
        synchronize(device)
        result["remeasurement_seconds"] = time.perf_counter() - started
        output = path.parent / args.output_name
        atomic_json(output, result)
        print(f"Saved {output}: sharpness={result['sharpness']:.6g}, normalized={result['normalized_sharpness']:.6g}")


if __name__ == "__main__":
    main()
