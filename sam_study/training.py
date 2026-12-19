from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, update_bn

from .config import Config, run_name, sam_active
from .data import build_data
from .measurement import evaluate, measure_model
from .models import build_model
from .optimization import optimization_step
from .utils import (append_jsonl, atomic_checkpoint, atomic_json, capture_rng, fingerprint,
                    preserve_rng, read_jsonl, restore_rng, seed_everything, select_device,
                    source_fingerprint, state_fingerprint)


def comparison_protocol(config: Config, source_sha256: str) -> dict:
    # Method/radius/seed are the planned interventions; everything else is controlled.
    return {key: getattr(config, key) for key in (
        "dataset", "model", "epochs", "batch_size", "lr", "momentum", "weight_decay",
        "sam_fraction", "swa_start", "deterministic",
    )} | {"source_sha256": source_sha256, "lr_schedule": "cosine-per-epoch-no-reset",
         "swa_schedule": "same-cosine-as-sgd; average-final-fraction; clean-bn-recalibration"}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(config: Config, run_dir: Path | None = None, resume: Path | None = None,
          stop_after_epoch: int | None = None) -> dict | None:
    """Train through the configured schedule; stop_after_epoch is for staged runs."""
    config.validate()
    torch.set_num_threads(config.cpu_threads)
    device = select_device(config.device)
    config.device = str(device)
    seed_everything(config.seed, config.deterministic)
    run_dir = Path(run_dir or Path(config.output_dir) / run_name(config))
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume is None and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run_dir}. Choose another --run-dir or --resume.")
    checkpoint = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if checkpoint:
        if checkpoint.get("kind") != "training":
            raise ValueError("Resume requires last.pt or an epoch checkpoint, not final.pt")
        ignored = {"device", "cpu_threads", "workers", "output_dir", "data_dir", "download", "checkpoint_every"}
        previous = {k: v for k, v in checkpoint["config"].items() if k not in ignored}
        current = {k: v for k, v in config.to_dict().items() if k not in ignored}
        if previous != current:
            raise ValueError("Resume configuration differs from the checkpoint's experiment settings")

    data = build_data(config)
    model = build_model(config.model, data.metadata["classes"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum,
                                weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    swa_model = AveragedModel(model) if config.method == "swa" else None
    perturbation_generator = torch.Generator(device=device).manual_seed(config.seed + 1000003)
    counters = {"optimizer_updates": 0, "train_forward_batches": 0, "train_backward_batches": 0,
                "train_forward_examples": 0, "train_backward_examples": 0,
                "train_seconds": 0.0, "evaluation_seconds": 0.0, "measurement_seconds": 0.0}
    start_epoch = 0
    metadata = {"initial_state_sha256": state_fingerprint(model), "source_sha256": source_fingerprint(),
                "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                "device": str(device), "cuda": torch.version.cuda},
                "data": data.metadata}
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if swa_model is not None:
            swa_model.load_state_dict(checkpoint["swa_model"])
        perturbation_generator.set_state(checkpoint["perturbation_rng"].cpu())
        restore_rng(checkpoint["rng"])
        counters = checkpoint["counters"]
        metadata = checkpoint["metadata"]
        start_epoch = checkpoint["epoch"]
        if metadata["source_sha256"] != source_fingerprint():
            raise ValueError("Experiment source changed since the checkpoint; restore the original source to resume")
        if metadata["data"] != data.metadata:
            raise ValueError("Dataset/subset changed since the checkpoint")
        # A process can die after logging a row but before checkpoint replacement.
        for name in ("history.jsonl", "sharpness_history.jsonl"):
            rows = [row for row in read_jsonl(run_dir / name) if row["epoch"] <= start_epoch]
            with (run_dir / name).open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
        del checkpoint

    atomic_json(run_dir / "config.json", config.to_dict())
    atomic_json(run_dir / "metadata.json", metadata)

    def save_training(epoch: int, path: Path) -> None:
        atomic_checkpoint(path, {
            "kind": "training", "epoch": epoch, "config": config.to_dict(), "metadata": metadata,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "swa_model": swa_model.state_dict() if swa_model else None,
            "rng": capture_rng(), "perturbation_rng": perturbation_generator.get_state(), "counters": counters,
        })

    for epoch in range(start_epoch, config.epochs):
        # Epoch-local worker/shuffle seeds allow exact epoch-boundary resume.
        data.train.generator.manual_seed(config.seed + 104729 * epoch)
        model.train()
        mode = "sam" if sam_active(config.method, epoch, config.epochs, config.sam_fraction) else (
            "rp" if config.method == "rp" else "sgd")
        lr = optimizer.param_groups[0]["lr"]
        synchronize(device)
        started = time.perf_counter()
        total_loss, correct, count, norm_sum, batches = 0.0, 0, 0, 0.0, 0
        for inputs, targets in data.train:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            batch = optimization_step(model, optimizer, inputs, targets, mode, config.rho,
                                      perturbation_generator)
            size = targets.numel()
            total_loss += batch["loss"] * size
            correct += batch["correct"]
            count += size
            batches += 1
            norm_sum += batch["perturbation_norm"]
            counters["optimizer_updates"] += 1
            counters["train_forward_batches"] += batch["forwards"]
            counters["train_backward_batches"] += batch["backwards"]
            counters["train_forward_examples"] += batch["forwards"] * size
            counters["train_backward_examples"] += batch["backwards"] * size
        # Parameter gradients are unnecessary during potentially expensive probes.
        optimizer.zero_grad(set_to_none=True)
        if swa_model is not None and epoch >= int(config.epochs * config.swa_start):
            swa_model.update_parameters(model)
        scheduler.step()
        synchronize(device)
        epoch_seconds = time.perf_counter() - started
        counters["train_seconds"] += epoch_seconds
        row = {"epoch": epoch + 1, "active_optimizer": mode, "lr": lr,
               "online_loss": total_loss / count, "online_accuracy": 100.0 * correct / count,
               "online_loss_at": "perturbed-weights" if mode == "rp" else "clean-weights",
               "mean_perturbation_norm": norm_sum / batches, "epoch_train_seconds": epoch_seconds,
               **counters}
        if (epoch + 1) % config.eval_every == 0 or epoch + 1 == config.epochs:
            started = time.perf_counter()
            with preserve_rng():
                clean = evaluate(model, data.train_eval, device)
                test = evaluate(model, data.test, device)
            synchronize(device)
            counters["evaluation_seconds"] += time.perf_counter() - started
            row.update(train_loss=clean["loss"], train_accuracy=clean["accuracy"],
                       test_loss=test["loss"], test_accuracy=test["accuracy"],
                       loss_gap=test["loss"] - clean["loss"])
        if config.measure_every and (epoch + 1) % config.measure_every == 0:
            started = time.perf_counter()
            measurements = measure_model(model, data.probe, device, config, data.metadata, include_hessian=False)
            synchronize(device)
            counters["measurement_seconds"] += time.perf_counter() - started
            append_jsonl(run_dir / "sharpness_history.jsonl", {"epoch": epoch + 1, "model_role": "base",
                                                              **measurements})
            row.update(sharpness=measurements["sharpness"],
                       normalized_sharpness=measurements["normalized_sharpness"])
        row.update(counters)
        append_jsonl(run_dir / "history.jsonl", row)
        save_training(epoch + 1, run_dir / "last.pt")
        if config.checkpoint_every and (epoch + 1) % config.checkpoint_every == 0:
            save_training(epoch + 1, run_dir / f"epoch_{epoch + 1:04d}.pt")
        accuracy = f" test_acc={row['test_accuracy']:.2f}%" if "test_accuracy" in row else ""
        print(f"[{run_dir.name}] {epoch + 1}/{config.epochs} {mode} lr={lr:.5f}"
              f" loss={row['online_loss']:.4f}{accuracy} time={epoch_seconds:.1f}s", flush=True)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch and epoch + 1 < config.epochs:
            print(f"Stopped at epoch {epoch + 1}; resume from {run_dir / 'last.pt'}", flush=True)
            return None

    with preserve_rng():
        started = time.perf_counter()
        if swa_model is not None:
            # Preserve the common cosine schedule; this comparator isolates averaging
            # under that schedule rather than introducing SWALR as another change.
            update_bn(data.calibration, swa_model, device=device)
            final_model = swa_model.module
        else:
            final_model = model
        clean = evaluate(final_model, data.train_full, device)
        test = evaluate(final_model, data.test, device)
        synchronize(device)
        counters["evaluation_seconds"] += time.perf_counter() - started
        protocol = comparison_protocol(config, metadata["source_sha256"])
        summary = {"run_id": run_dir.name, "run_dir": str(run_dir.resolve()),
                   "dataset": config.dataset, "model": config.model, "method": config.method,
                   "seed": config.seed, "training_rho": config.rho if config.method in {
                       "sam", "rp", "early_sam", "late_sam"} else None,
                   "epoch": config.epochs, "train_loss": clean["loss"], "train_accuracy": clean["accuracy"],
                   "test_loss": test["loss"], "test_accuracy": test["accuracy"],
                   "loss_gap": test["loss"] - clean["loss"],
                   "accuracy_gap": clean["accuracy"] - test["accuracy"],
                   "train_loss_count": clean["count"], "test_count": test["count"],
                   "model_role": "swa-average" if swa_model else "base",
                   "comparison_protocol": protocol, "comparison_sha256": fingerprint(protocol),
                   "initial_state_sha256": metadata["initial_state_sha256"]}
        if config.measure_final:
            started = time.perf_counter()
            summary.update(measure_model(final_model, data.probe, device, config, data.metadata))
            synchronize(device)
            counters["measurement_seconds"] += time.perf_counter() - started
        summary.update(counters)
        for key in ("train_loss", "test_loss", "test_accuracy"):
            if not math.isfinite(summary[key]):
                raise FloatingPointError(f"Non-finite final metric: {key}")
        atomic_checkpoint(run_dir / "final.pt", {"kind": "inference", "epoch": config.epochs,
                          "model": final_model.state_dict(), "config": config.to_dict(),
                          "metadata": metadata, "summary": summary})
        atomic_json(run_dir / "summary.json", summary)
    print(f"Saved {run_dir / 'summary.json'}", flush=True)
    return summary
