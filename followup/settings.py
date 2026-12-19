from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_settings(path: Path) -> dict:
    spec = json.loads(path.read_text())
    if spec["prefix_epochs"] >= spec["epochs"] or spec["prefix_epochs"] < 1:
        raise ValueError("prefix_epochs must be between 1 and epochs-1")
    tail = spec["epochs"] - spec["prefix_epochs"]
    if any(k < 0 or k > tail for k in spec["late_epochs"]):
        raise ValueError("late_epochs exceeds the shared tail")
    if spec["selection_size"] + spec["confirmation_size"] > spec.get("fake_train_size", 50000):
        raise ValueError("Measurement subsets must be disjoint and fit the training set")
    return spec


def code_hash() -> str:
    digest = hashlib.sha256()
    paths = [ROOT / "run_followup.py", *sorted(ROOT.glob("run_focused.py")),
             *sorted((ROOT / "followup").glob("*.py")),
             *sorted((ROOT / "sam_study").glob("*.py"))]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def arms(spec: dict, fine: bool = False) -> list[dict]:
    result = [{"id": "sgd", "parent": "sgd", "kind": "sgd", "has_sam": False}]
    result += [{"id": f"late_{k}", "parent": "sgd", "kind": "late", "k": k, "has_sam": True}
               for k in spec["late_epochs"] if k]
    result += [{"id": f"swa_{lr:g}", "parent": "sgd", "kind": "swa", "swa_lr": lr, "has_sam": False}
               for lr in spec["swa_lrs"]]
    result += [{"id": "sam_then_sgd", "parent": "sam", "kind": "sgd", "has_sam": True}]
    if fine:
        result += [{"id": f"last_updates_{n}", "parent": "sgd", "kind": "updates", "updates": n, "has_sam": True}
                   for n in spec["fallback_updates"]]
    return result
