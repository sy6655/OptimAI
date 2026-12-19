from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, Subset

from sam_study.config import Config, MeasurementConfig
from sam_study.data import build_data, fixed_indices, seed_worker
from sam_study.measurement import evaluate, measure_model
from sam_study.models import build_model
from sam_study.optimization import optimization_step
from sam_study.training import synchronize
from sam_study.utils import (append_jsonl, atomic_checkpoint, atomic_json, capture_rng, fingerprint,
                            preserve_rng, read_jsonl, restore_rng, seed_everything, state_fingerprint)


class BudgetStop(RuntimeError):
    pass


def make_config(spec: dict, dataset: str, seed: int, device: str) -> Config:
    return Config.from_dict({
        "dataset": dataset, "model": spec["model"], "data_dir": str(Path(spec["data_dir"]).resolve()),
        "seed": seed, "method": "sgd", "epochs": spec["epochs"], "batch_size": spec["batch_size"],
        "eval_batch_size": spec["eval_batch_size"], "workers": spec["loader_workers"],
        "cpu_threads": spec["cpu_threads"], "device": device, "lr": spec["lr"],
        "momentum": spec["momentum"], "weight_decay": spec["weight_decay"], "rho": spec["rho"],
        "deterministic": True, "download": False, "train_eval_size": spec["train_eval_size"],
        "fake_train_size": spec.get("fake_train_size", 64), "fake_test_size": spec.get("fake_test_size", 32),
        "measurement": {"subset_size": spec["selection_size"], "subset_seed": spec["selection_seed"],
                        "batch_size": spec["measurement_batch_size"], "steps": spec["pga_steps"][1],
                        "restarts": spec["restarts"], "hessian_steps": spec["hessian_steps"],
                        "hessian_tolerance": spec["hessian_tolerance"], "probe_seed": spec["probe_seed"]},
    })


def loaders(config: Config, spec: dict):
    data = build_data(config)
    count = len(data.train_full.dataset)
    selected = fixed_indices(count, spec["selection_size"], spec["selection_seed"])
    excluded = set(selected)
    remaining = [i for i in fixed_indices(count, count, spec["confirmation_seed"]) if i not in excluded]
    confirmation = remaining[:spec["confirmation_size"]]

    def make(dataset, batch, seed=0):
        return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=config.workers,
                          worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed),
                          pin_memory=config.device.startswith("cuda"), persistent_workers=False)

    probes = {"selection": make(Subset(data.train_full.dataset, selected), spec["measurement_batch_size"]),
              "confirmation": make(Subset(data.train_full.dataset, confirmation), spec["measurement_batch_size"])}
    calibration = {"clean": make(data.train_full.dataset, config.batch_size, spec["calibration_seed"]),
                   "augmented": make(data.train.dataset, config.batch_size, spec["calibration_seed"])}
    indices = {"selection": selected, "confirmation": confirmation}
    return data, probes, calibration, indices


def calibrate(model, loader, device, spec):
    with preserve_rng():
        seed_everything(spec["calibration_seed"], True)
        loader.generator.manual_seed(spec["calibration_seed"])
        update_bn(loader, model, device=device)
    model.eval()


def relative_gap(a, b):
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale else 0.0


def measured(model, config, data, loader, indices, spec, steps, *, hessian=True, radius=0.05):
    cfg = copy.deepcopy(config)
    cfg.measurement = MeasurementConfig(
        subset_size=len(indices), subset_seed=spec["selection_seed"] if indices == data.metadata["probe_indices"] else spec["confirmation_seed"],
        batch_size=spec["measurement_batch_size"], rho=radius, normalized_rho=radius,
        steps=steps, restarts=spec["restarts"], step_size=radius / 10,
        normalized_step_size=radius / 10, hessian_steps=spec["hessian_steps"] if hessian else 0,
        hessian_tolerance=spec["hessian_tolerance"], probe_seed=spec["probe_seed"],
    )
    metadata = dict(data.metadata)
    metadata.update(probe_indices=indices, probe_indices_sha256=fingerprint(indices))
    return measure_model(model, loader, torch.device(config.device), cfg, metadata, include_hessian=hessian)


def measure_stability(model, config, data, loader, indices, spec, steps, *, test=False, radius=0.05):
    started = time.perf_counter()
    reference_steps = max(1, steps // 2)
    reference = measured(model, config, data, loader, indices, spec, reference_steps, hessian=False, radius=radius)
    result = measured(model, config, data, loader, indices, spec, steps, radius=radius)
    gaps = {key: relative_gap(reference[key], result[key]) for key in ("sharpness", "normalized_sharpness")}
    clean = evaluate(model, data.train_full, torch.device(config.device))
    result.update(train_loss=clean["loss"], train_accuracy=clean["accuracy"],
                  train_loss_count=clean["count"], pga_steps=steps, reference_steps=reference_steps,
                  stability_relative_gaps=gaps,
                  pga_stable=all(g <= spec["stability_tolerance"] for g in gaps.values()),
                  hessian_converged=result.get("hessian_details", {}).get("converged", False))
    result["eligible_measurement"] = result["pga_stable"] and result["hessian_converged"]
    if test:
        evaluation = evaluate(model, data.test, torch.device(config.device))
        result.update(test_loss=evaluation["loss"], test_accuracy=evaluation["accuracy"], test_count=evaluation["count"])
    synchronize(torch.device(config.device))
    result["measurement_seconds"] = time.perf_counter() - started
    return result


def fit(config, spec, directory: Path, arm: dict, *, parent: Path | None = None,
        target_epoch: int | None = None, test: bool = False, check_budget=lambda: None,
        stop_after_epoch: int | None = None):
    """Train a prefix or an explicit branch, preserving momentum/schedule/RNG."""
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / "training_complete.json"
    if complete.exists(): return directory / "endpoint.pt"
    seed_everything(config.seed, True)
    torch.set_num_threads(config.cpu_threads)
    device = torch.device(config.device)
    data, _, _, _ = loaders(config, spec)
    model = build_model(config.model, data.metadata["classes"]).to(device)
    initial_hash = state_fingerprint(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum,
                                weight_decay=config.weight_decay)
    swa_model = AveragedModel(model) if arm["kind"] == "swa" else None
    generator = torch.Generator(device=device).manual_seed(config.seed + 1000003)
    saved = directory / "last.pt"
    checkpoint = torch.load(saved if saved.exists() else parent, map_location="cpu", weights_only=True) if saved.exists() or parent else None
    resumed = saved.exists()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    start = 0; sam_updates = 0; parent_hash = None
    if checkpoint:
        if checkpoint["config"] != config.to_dict():
            raise ValueError(f"Changed training config: {directory}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, sam_updates = checkpoint["epoch"], checkpoint["sam_updates"]
        initial_hash = checkpoint["initial_state_sha256"]
        parent_hash = checkpoint.get("parent_sha256") if resumed else hashlib.sha256(parent.read_bytes()).hexdigest()
    if arm["kind"] == "swa":
        scheduler = SWALR(optimizer, swa_lr=arm["swa_lr"], anneal_epochs=spec["swa_anneal_epochs"])
    if checkpoint:
        if resumed:
            if checkpoint["arm"] != arm: raise ValueError(f"Changed branch: {directory}")
            scheduler.load_state_dict(checkpoint["scheduler"])
            # Scheduler construction must never change the resumed optimizer state.
            optimizer.load_state_dict(checkpoint["optimizer"])
            if swa_model is not None: swa_model.load_state_dict(checkpoint["swa_model"])
        elif arm["kind"] != "swa":
            scheduler.load_state_dict(checkpoint["scheduler"])
        generator.set_state(checkpoint["perturbation_rng"].cpu())
        restore_rng(checkpoint["rng"])
        del checkpoint
    history = directory / "history.jsonl"
    if resumed:
        rows = [r for r in read_jsonl(history) if r["epoch"] <= start]
        history.write_text("".join(json.dumps(r) + "\n" for r in rows))
    atomic_json(directory / "config.json", {"config": config.to_dict(), "arm": arm,
                "parent": str(parent) if parent else None, "initial_state_sha256": initial_hash})

    def save(epoch, destination):
        # SWALR stores a Python function in state_dict. Recreate that function
        # from the fixed constructor, keeping checkpoints weights-only loadable.
        scheduler_state = {k: v for k, v in scheduler.state_dict().items() if k != "anneal_func"}
        atomic_checkpoint(destination, {"epoch": epoch, "config": config.to_dict(), "arm": arm,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler_state,
            "swa_model": swa_model.state_dict() if swa_model is not None else None,
            "rng": capture_rng(), "perturbation_rng": generator.get_state(), "sam_updates": sam_updates,
            "initial_state_sha256": initial_hash, "parent_sha256": parent_hash})

    final_epoch = target_epoch if target_epoch is not None else config.epochs
    for epoch in range(start, final_epoch):
        check_budget()
        data.train.generator.manual_seed(config.seed + 104729 * epoch)
        model.train(); synchronize(device)
        started = time.perf_counter(); size_total = 0; total_loss = 0.0; correct = 0
        lr = optimizer.param_groups[0]["lr"]
        for batch_index, (inputs, targets) in enumerate(data.train):
            if arm["kind"] == "prefix_sam": mode = "sam"
            elif arm["kind"] == "late": mode = "sam" if epoch >= config.epochs - arm["k"] else "sgd"
            elif arm["kind"] == "updates":
                step = epoch * len(data.train) + batch_index
                mode = "sam" if step >= config.epochs * len(data.train) - arm["updates"] else "sgd"
            else: mode = "sgd"
            inputs, targets = inputs.to(device), targets.to(device)
            result = optimization_step(model, optimizer, inputs, targets, mode, config.rho, generator)
            count = targets.numel(); size_total += count; total_loss += result["loss"] * count; correct += result["correct"]
            sam_updates += int(mode == "sam")
        optimizer.zero_grad(set_to_none=True)
        if swa_model is not None: swa_model.update_parameters(model)
        scheduler.step(); synchronize(device)
        row = {"epoch": epoch + 1, "lr": lr, "online_loss": total_loss / size_total,
               "online_accuracy": 100 * correct / size_total, "sam_updates": sam_updates,
               "epoch_train_seconds": time.perf_counter() - started}
        if (epoch + 1) % spec["eval_every"] == 0 or epoch + 1 == final_epoch:
            with preserve_rng():
                clean = evaluate(model, data.train_eval, device)
                row.update(train_loss=clean["loss"], train_accuracy=clean["accuracy"])
                if test:
                    evaluation = evaluate(model, data.test, device)
                    row.update(test_loss=evaluation["loss"], test_accuracy=evaluation["accuracy"])
        append_jsonl(history, row)
        save(epoch + 1, saved)
        if epoch + 1 in spec["keep_epochs"]:
            atomic_checkpoint(directory / f"epoch_{epoch+1:04d}.pt", {"model": model.state_dict(),
                              "epoch": epoch+1, "config": config.to_dict(), "arm": arm})
        print(f"[{config.dataset}/seed{config.seed}/{arm['id']}] {epoch+1}/{config.epochs}"
              f" loss={row['online_loss']:.5f} time={row['epoch_train_seconds']:.1f}s"
              + (f" test_acc={row['test_accuracy']:.2f}%" if test and 'test_accuracy' in row else ""), flush=True)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch and epoch + 1 < final_epoch:
            return None
    if swa_model is not None:
        atomic_checkpoint(directory / "base_endpoint.pt", {"model": model.state_dict(), "epoch": final_epoch,
                          "initial_state_sha256": initial_hash, "parent_sha256": parent_hash, "arm": arm})
    endpoint_model = swa_model.module if swa_model is not None else model
    atomic_checkpoint(directory / "endpoint.pt", {"model": endpoint_model.state_dict(), "epoch": final_epoch,
                      "initial_state_sha256": initial_hash, "parent_sha256": parent_hash,
                      "sam_updates": sam_updates, "arm": arm, "config": config.to_dict()})
    atomic_json(complete, {"epoch": final_epoch, "sam_updates": sam_updates})
    return directory / "endpoint.pt"


def finalize(config, spec, directory, steps, split, *, test, check_budget=lambda: None, refine=False):
    destination = directory / (f"covariates_{split}_refined.json" if refine else f"covariates_{split}.json")
    if destination.exists(): return json.loads(destination.read_text())
    check_budget()
    saved = torch.load(directory / "endpoint.pt", map_location="cpu", weights_only=True)
    data, probes, calibration, indices = loaders(config, spec)
    model = build_model(config.model, data.metadata["classes"]).to(config.device)
    final_path = directory / "final.pt"
    if refine and final_path.exists():
        model.load_state_dict(torch.load(final_path, map_location="cpu", weights_only=True)["model"])
    else:
        model.load_state_dict(saved["model"])
        calibrate(model, calibration["augmented"], torch.device(config.device), spec)
        atomic_checkpoint(final_path, {"model": model.state_dict(), "epoch": saved["epoch"],
                          "arm": saved["arm"], "initial_state_sha256": saved["initial_state_sha256"]})
    cov = measure_stability(model, config, data, probes[split], indices[split], spec, steps, test=test, radius=spec["rho"])
    cov.update(dataset=config.dataset, seed=config.seed, condition=saved["arm"]["id"], arm=saved["arm"],
               epoch=saved["epoch"], initial_state_sha256=saved["initial_state_sha256"],
               parent_sha256=saved["parent_sha256"], sam_updates=saved["sam_updates"],
               run_dir=str(directory.resolve()), bn_policy="fixed_augmented_training_recalibration")
    # Only confirmation covariates contain outcomes; pilot covariates stay blinded.
    atomic_json(destination, cov)
    print(f"Measured {config.dataset}/seed{config.seed}/{cov['condition']}:"
          f" S={cov['sharpness']:.6g} normalized={cov['normalized_sharpness']:.6g}"
          f" lambda={cov['hessian_lambda_max']:.6g} stable={cov['eligible_measurement']}", flush=True)
    return cov


def tree(root, dataset, seed, spec, device, conditions, *, phase, steps, check_budget=lambda: None,
         training=True, refine=False):
    config = make_config(spec, dataset, seed, device)
    torch.set_num_threads(config.cpu_threads)
    directory = root / phase / dataset / f"seed{seed}"
    split = "confirmation" if phase == "confirmation" else "selection"
    for parent_name in sorted({a["parent"] for a in conditions}):
        if training:
            parent_arm = {"id": parent_name + "_prefix", "parent": parent_name,
                          "kind": "prefix_sam" if parent_name == "sam" else "sgd", "has_sam": parent_name == "sam"}
            fit(config, spec, directory / "parents" / parent_name, parent_arm,
                target_epoch=spec["prefix_epochs"], test=phase == "confirmation", check_budget=check_budget)
    for arm in conditions:
        check_budget()
        child = directory / "conditions" / arm["id"]
        if training:
            fit(config, spec, child, arm, parent=directory / "parents" / arm["parent"] / "last.pt",
                test=phase == "confirmation", check_budget=check_budget)
        finalize(config, spec, child, steps, split, test=phase == "confirmation", check_budget=check_budget, refine=refine)


def diagnose(root, dataset, seed, spec, device, check_budget=lambda: None):
    config = make_config(spec, dataset, seed, device)
    seed_everything(config.seed, config.deterministic)
    torch.set_num_threads(config.cpu_threads)
    data, probes, calibration, indices = loaders(config, spec)
    original = Path(spec["original_runs"]) / dataset
    for method in ("sgd", "swa", "sam", "rp", "early_sam", "late_sam"):
        run = original / (f"{dataset}_{spec['model']}_{method}" + ("_rho0.05" if method in ("sam", "rp", "early_sam", "late_sam") else "") + f"_seed{seed}")
        if not (run / "last.pt").exists(): raise FileNotFoundError(f"Original checkpoint missing: {run}")
        for policy in (["native", "clean", "augmented"] if method in ("sgd", "swa") else ["augmented"]):
            destination = root / "diagnostics" / dataset / f"seed{seed}" / f"{method}_{policy}.json"
            if destination.exists(): continue
            check_budget()
            saved = torch.load(run / ("last.pt" if method == "swa" else "final.pt"),
                               map_location="cpu", weights_only=True, mmap=True)
            state = {key.removeprefix("module."): value for key, value in saved["swa_model"].items()
                     if key.startswith("module.")} if method == "swa" else saved["model"]
            model = build_model(config.model, data.metadata["classes"]).to(device)
            model.load_state_dict(state)
            del saved, state
            if policy != "native": calibrate(model, calibration[policy], torch.device(device), spec)
            result = measure_stability(model, config, data, probes["selection"], indices["selection"],
                                       spec, spec["pga_steps"][1], test=True, radius=spec["rho"])
            if not result["pga_stable"]:
                result["stronger"] = measure_stability(model, config, data, probes["selection"], indices["selection"],
                                         spec, spec["pga_max_steps"], test=False, radius=spec["rho"])
            result.update(dataset=dataset, seed=seed, method=method, bn_policy=policy)
            atomic_json(destination, result)
            print(f"Diagnostic {dataset}/seed{seed}/{method}/{policy}: test_acc={result['test_accuracy']:.2f}%", flush=True)
            del model


def robustness(root, dataset, seed, spec, device, conditions, check_budget=lambda: None):
    config = make_config(spec, dataset, seed, device)
    seed_everything(config.seed, config.deterministic)
    torch.set_num_threads(config.cpu_threads)
    data, probes, calibration, indices = loaders(config, spec)
    for arm in conditions:
        directory = root / "confirmation" / dataset / f"seed{seed}" / "conditions" / arm["id"]
        for policy, radius in [("augmented", r) for r in spec["secondary_radii"]] + [("native", spec["rho"]), ("clean", spec["rho"])]:
            destination = directory / "robustness" / f"{policy}_rho{radius:g}.json"
            if destination.exists(): continue
            check_budget()
            filename = "final.pt" if policy == "augmented" else "endpoint.pt"
            state = torch.load(directory / filename, map_location="cpu", weights_only=True, mmap=True)
            model = build_model(config.model, data.metadata["classes"]).to(device)
            model.load_state_dict(state["model"]); del state
            if policy == "clean": calibrate(model, calibration[policy], torch.device(device), spec)
            result = measure_stability(model, config, data, probes["confirmation"], indices["confirmation"],
                                       spec, spec["effective_steps"], test=True, radius=radius)
            result.update(dataset=dataset, seed=seed, condition=arm["id"], bn_policy=policy, radius=radius)
            atomic_json(destination, result)
