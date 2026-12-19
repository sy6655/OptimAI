from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path

from .core import relative_gap


METRICS = ("sharpness", "normalized_sharpness", "hessian_lambda_max", "train_loss")


def eligible_pair(a, b, tolerance):
    if not a["eligible_measurement"] or not b["eligible_measurement"]: return False
    if any(a[k] != b[k] for k in ("dataset", "seed", "epoch", "initial_state_sha256", "protocol_sha256", "bn_policy")):
        return False
    return all(relative_gap(a[k], b[k]) <= tolerance for k in METRICS)


def pilot_covariates(root: Path, refined: bool) -> list[dict]:
    filename = "covariates_selection_refined.json" if refined else "covariates_selection.json"
    rows = [json.loads(p.read_text()) for p in sorted((root / "pilot").glob(f"*/seed*/conditions/*/{filename}"))]
    if any("test_accuracy" in r or "test_loss" in r for r in rows):
        raise ValueError("Pilot selection input contains forbidden test outcomes")
    return rows


def select_conditions(rows: list[dict], spec: dict) -> dict:
    names = sorted({r["condition"] for r in rows})
    by_key = {(r["dataset"], r["seed"], r["condition"]): r for r in rows}
    arm_by_name = {r["condition"]: r["arm"] for r in rows}
    controls = [n for n in names if not arm_by_name[n]["has_sam"]]
    treated = [n for n in names if arm_by_name[n]["has_sam"]]
    ranked = []
    for a, b in itertools.product(controls, treated):
        count = {ds: 0 for ds in spec["datasets"]}; scores = []; exposures = []
        for ds, seed in itertools.product(spec["datasets"], spec["pilot_seeds"]):
            left, right = by_key.get((ds, seed, a)), by_key.get((ds, seed, b))
            if not left or not right or not eligible_pair(left, right, spec["matching_tolerance"]): continue
            count[ds] += 1
            scores.append(sum(relative_gap(left[k], right[k]) / spec["matching_tolerance"] for k in METRICS))
            exposures.append(right["sam_updates"])
        acceptable = all(n >= spec["pilot_required_matches_per_dataset"] for n in count.values())
        ranked.append({"control": a, "sam_condition": b, "matched_seeds": count, "acceptable": acceptable,
                       "total_matches": sum(count.values()),
                       "mean_distance": statistics.mean(scores) if scores else None,
                       "mean_sam_updates": statistics.mean(exposures) if exposures else 0})
    ranked.sort(key=lambda r: (-int(r["acceptable"]), -r["total_matches"],
                              r["mean_distance"] if r["mean_distance"] is not None else float("inf"),
                              -r["mean_sam_updates"], r["control"], r["sam_condition"]))
    acceptable = [r for r in ranked if r["acceptable"]]
    return {"status": "selected" if acceptable else "no_overlap", "candidates": ranked,
            "chosen": acceptable[0] if acceptable else None,
            "arms": [arm_by_name[acceptable[0]["control"]], arm_by_name[acceptable[0]["sam_condition"]]] if acceptable else [],
            "test_outcomes_used": False,
            "caveat": "Follow-up covariate calibration; margins are operational, not statistical equivalence bounds."}
