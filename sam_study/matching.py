"""Matching only uses prespecified covariates, never accuracy or test loss."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

from .utils import atomic_json, fingerprint


DEFAULT_PLAN = {
    "version": 1, "sharpness_metric": "normalized_sharpness",
    "sharpness_atol": 0.0005, "sharpness_rtol": 0.1,
    "train_loss_atol": 0.02, "train_loss_rtol": 0.0,
    "same_seed": True, "same_initialization": True,
    "selection": "greedy-distance-without-replacement-per-method-pair", "require_completed_training": True,
}


def validate_plan(plan: dict) -> None:
    if set(plan) != set(DEFAULT_PLAN):
        raise ValueError("Matching plan has missing or unsupported fields")
    if plan["version"] != 1 or plan["selection"] != DEFAULT_PLAN["selection"]:
        raise ValueError("Unsupported matching plan version or selection strategy")
    if plan["sharpness_metric"] not in {"sharpness", "normalized_sharpness"}:
        raise ValueError("Invalid sharpness_metric")
    for key in ("sharpness_atol", "sharpness_rtol", "train_loss_atol", "train_loss_rtol"):
        if not isinstance(plan[key], (int, float)) or not math.isfinite(plan[key]) or plan[key] < 0:
            raise ValueError(f"Invalid tolerance: {key}")
    if plan["sharpness_atol"] == plan["sharpness_rtol"] == 0:
        raise ValueError("Sharpness tolerances cannot both be zero")
    if plan["train_loss_atol"] == plan["train_loss_rtol"] == 0:
        raise ValueError("Training loss tolerances cannot both be zero")
    for key in ("same_seed", "same_initialization", "require_completed_training"):
        if not isinstance(plan[key], bool):
            raise ValueError(f"{key} must be boolean")


def freeze_plan(runs: Path, plan: dict, allow_existing_results: bool = False) -> Path:
    validate_plan(plan)
    path = runs / "analysis_plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"A different matching plan is already frozen at {path}")
        return path
    if not allow_existing_results and runs.exists() and (
        next(runs.rglob("summary.json"), None) or next(runs.rglob("history.jsonl"), None)
    ):
        raise ValueError("Results already exist. A newly created plan would be exploratory; "
                         "use analyze.py --init-plan --exploratory to label it explicitly.")
    runs.mkdir(parents=True, exist_ok=True)
    atomic_json(path, plan)
    atomic_json(runs / "analysis_plan_registration.json", {
        "plan_sha256": fingerprint(plan), "exploratory": allow_existing_results,
        "note": "Local registration only; this is not a tamper-proof public preregistration.",
    })
    return path


def select_pairs(rows: list[dict], plan: dict) -> list[dict]:
    """Return selected IDs and covariate distances without reading test outcomes."""
    validate_plan(plan)
    metric = plan["sharpness_metric"]
    eligible = [row for row in rows if all(key in row for key in (
        metric, "train_loss", "protocol_sha256", "comparison_sha256", "seed", "method", "run_id",
    ))]
    methods = sorted({row["method"] for row in eligible})
    pairs = []
    for method_a, method_b in itertools.combinations(methods, 2):
        candidates = []
        left = [row for row in eligible if row["method"] == method_a]
        right = [row for row in eligible if row["method"] == method_b]
        for a, b in itertools.product(left, right):
            if a["protocol_sha256"] != b["protocol_sha256"] or a["comparison_sha256"] != b["comparison_sha256"]:
                continue
            if plan["same_seed"] and a["seed"] != b["seed"]:
                continue
            if plan["same_initialization"] and (
                not a.get("initial_state_sha256") or a["initial_state_sha256"] != b.get("initial_state_sha256")
            ):
                continue
            if plan["require_completed_training"] and any(
                row.get("epoch") != row.get("comparison_protocol", {}).get("epochs") for row in (a, b)
            ):
                continue
            s_tol = plan["sharpness_atol"] + plan["sharpness_rtol"] * max(abs(a[metric]), abs(b[metric]))
            l_tol = plan["train_loss_atol"] + plan["train_loss_rtol"] * max(abs(a["train_loss"]), abs(b["train_loss"]))
            s_distance, l_distance = abs(a[metric] - b[metric]), abs(a["train_loss"] - b["train_loss"])
            if s_distance <= s_tol and l_distance <= l_tol:
                score = s_distance / max(s_tol, 1e-15) + l_distance / max(l_tol, 1e-15)
                candidates.append({"run_a": a["run_id"], "run_b": b["run_id"],
                                   "method_a": method_a, "method_b": method_b,
                                   "seed_a": a["seed"], "seed_b": b["seed"], "distance_score": score,
                                   "sharpness_difference": s_distance, "train_loss_difference": l_distance})
        used_a, used_b = set(), set()
        for candidate in sorted(candidates, key=lambda item: (item["distance_score"], item["run_a"], item["run_b"])):
            if candidate["run_a"] in used_a or candidate["run_b"] in used_b:
                continue
            pairs.append(candidate)
            used_a.add(candidate["run_a"])
            used_b.add(candidate["run_b"])
    return pairs
