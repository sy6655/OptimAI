from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class MeasurementConfig:
    subset_size: int = 1024
    subset_seed: int = 1729
    batch_size: int = 256
    rho: float = 0.05
    normalized_rho: float = 0.05
    scale_floor: float = 1e-3
    steps: int = 10
    restarts: int = 3
    step_size: float | None = None
    normalized_step_size: float | None = None
    hessian_steps: int = 20
    hessian_tolerance: float = 1e-3
    probe_seed: int = 2718

    def validate(self) -> None:
        for key in ("subset_size", "batch_size", "steps", "restarts"):
            if getattr(self, key) < 1:
                raise ValueError(f"measurement.{key} must be positive")
        for key in ("rho", "normalized_rho", "scale_floor", "hessian_tolerance"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"measurement.{key} must be finite and positive")
        for key in ("step_size", "normalized_step_size"):
            value = getattr(self, key)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"measurement.{key} must be finite and positive")
        if self.hessian_steps < 0:
            raise ValueError("hessian_steps must be nonnegative (0 disables it)")


@dataclass
class Config:
    dataset: str = "cifar10"
    model: str = "resnet18"
    data_dir: str = "data"
    output_dir: str = "runs"
    download: bool = False
    method: str = "sam"
    seed: int = 0
    epochs: int = 200
    batch_size: int = 128
    eval_batch_size: int = 256
    workers: int = 4
    device: str = "auto"
    cpu_threads: int = 4
    deterministic: bool = True
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    rho: float = 0.05
    sam_fraction: float = 0.5
    swa_start: float = 0.75
    eval_every: int = 1
    train_eval_size: int = 5000
    measure_every: int = 25
    measure_final: bool = True
    checkpoint_every: int = 0
    fake_train_size: int = 64
    fake_test_size: int = 32
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)

    def validate(self) -> None:
        if self.dataset not in {"cifar10", "cifar100", "fake"}:
            raise ValueError("dataset must be cifar10, cifar100, or fake")
        if self.model not in {"resnet18", "tiny"}:
            raise ValueError("model must be resnet18 or tiny")
        if self.method not in {"sgd", "sam", "rp", "early_sam", "late_sam", "swa"}:
            raise ValueError(f"Unknown method: {self.method}")
        for key in ("epochs", "batch_size", "eval_batch_size", "cpu_threads", "train_eval_size",
                    "eval_every", "fake_train_size", "fake_test_size"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.workers < 0 or self.measure_every < 0 or self.checkpoint_every < 0:
            raise ValueError("workers and measurement/checkpoint intervals must be nonnegative")
        for key in ("lr", "rho"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= self.momentum < 1 or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid momentum or weight_decay")
        if not 0 < self.sam_fraction < 1 or not 0 <= self.swa_start < 1:
            raise ValueError("sam_fraction must be in (0, 1), swa_start in [0, 1)")
        self.measurement.validate()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        values = dict(values)
        values["measurement"] = MeasurementConfig(**values.get("measurement", {}))
        config = cls(**values)
        config.validate()
        return config


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    with open(path, encoding="utf-8") as handle:
        return Config.from_dict(json.load(handle))


def sam_active(method: str, epoch: int, epochs: int, fraction: float) -> bool:
    """epoch is zero based; early and late use exactly the same number of epochs."""
    count = max(1, min(epochs, int(epochs * fraction)))
    return method == "sam" or (method == "early_sam" and epoch < count) or (
        method == "late_sam" and epoch >= epochs - count
    )


def run_name(config: Config) -> str:
    radius = f"_rho{config.rho:g}" if config.method in {"sam", "rp", "early_sam", "late_sam"} else ""
    return f"{config.dataset}_{config.model}_{config.method}{radius}_seed{config.seed}"
