from __future__ import annotations

import contextlib
import fcntl
import importlib.metadata
import json
import os
import time
import traceback
from pathlib import Path

from sam_study.utils import atomic_json, fingerprint

from .core import BudgetStop, diagnose, robustness, tree
from .selection import pilot_covariates, select_conditions
from .settings import arms, code_hash


@contextlib.contextmanager
def guard(root):
    with (root / ".coordination.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(handle, fcntl.LOCK_UN)


def active_worker(root, worker):
    with (root / "workers" / f"worker{worker}.lock").open("a+") as handle:
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return True
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False


def register(root, spec, index, count, hours):
    root.mkdir(parents=True, exist_ok=True)
    (root / "workers").mkdir(exist_ok=True)
    payload = {"settings": spec, "code_sha256": code_hash(), "proposal_sha256": hashlib_plan(spec.get("proposal_path")),
               "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy")}}
    signature = fingerprint(payload)
    with guard(root):
        path = root / "protocol.json"
        if path.exists():
            registration = json.loads(path.read_text())
            if registration["signature"] != signature:
                raise ValueError(f"Settings/code/environment changed since registration at {root}; use a separate output directory")
        else:
            registration = {"signature": signature, "started_unix": time.time(), "payload": payload,
                            "study_status": "prospective_followup_after_original_results"}
            atomic_json(path, registration)
        lock = (root / "workers" / f"worker{index}.lock").open("a+")
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close(); raise RuntimeError(f"Worker {index} is already running")
        failed = root / "FAILED.json"
        if failed.exists():
            if any(active_worker(root, n) for n in range(count) if n != index):
                lock.close(); raise RuntimeError("Previous workers are still stopping after a failure; retry after they exit")
            failed.unlink()
        return registration, lock


def hashlib_plan(proposal_path=None):
    from .settings import ROOT
    path = ROOT / (proposal_path or "analysis/followup/experiment_plan.json")
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tasks_for(spec, seeds):
    return [(ds, seed) for ds in spec["datasets"] for seed in seeds]


class Pipeline:
    def __init__(self, root, spec, device, index, count, hours):
        self.root, self.spec, self.device = root, spec, device
        self.index, self.count = index, count
        self.registration, self.worker_lock = register(root, spec, index, count, hours)
        self.deadline = self.registration["started_unix"] + hours * 3600
        self.update_status("starting")

    def update_status(self, stage, task=None):
        atomic_json(self.root / "workers" / f"worker{self.index}.json", {
            "worker": self.index, "pid": os.getpid(), "stage": stage, "task": task,
            "updated_unix": time.time(), "deadline_unix": self.deadline,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")})

    def check(self):
        if (self.root / "FAILED.json").exists():
            raise RuntimeError("Another worker failed. Inspect FAILED.json and the per-worker logs, then restart the batch.")
        if time.time() >= self.deadline:
            raise BudgetStop("Follow-up time budget reached; completed epoch checkpoints were retained")

    def run_tasks(self, stage, tasks, callback):
        directory = self.root / "coordination" / stage
        directory.mkdir(parents=True, exist_ok=True)
        while True:
            self.check(); claimed = None; complete = True
            with guard(self.root):
                for dataset, seed in tasks:
                    name = f"{dataset}_seed{seed}"
                    if (directory / f"{name}.done.json").exists(): continue
                    complete = False
                    marker = directory / f"{name}.claim.json"
                    if marker.exists():
                        owner = json.loads(marker.read_text())["worker"]
                        if owner != self.index and active_worker(self.root, owner): continue
                    atomic_json(marker, {"worker": self.index, "dataset": dataset, "seed": seed, "claimed_unix": time.time()})
                    claimed = dataset, seed, name
                    break
            if complete:
                self.update_status(stage + "_complete")
                return
            if claimed is None:
                self.update_status(stage + "_waiting")
                time.sleep(2)
                continue
            dataset, seed, name = claimed
            self.update_status(stage, name)
            print(f"[worker {self.index}] {stage}: {name}", flush=True)
            callback(dataset, seed)
            atomic_json(directory / f"{name}.done.json", {"worker": self.index, "finished_unix": time.time()})

    def decision(self, name, factory):
        self.check()
        path = self.root / name
        with guard(self.root):
            if not path.exists(): atomic_json(path, factory())
            return json.loads(path.read_text())

    def diagnostic_settings(self):
        desired = self.spec["pga_steps"][1]
        upgraded = []
        for p in (self.root / "diagnostics").glob("*/seed*/*_augmented.json"):
            r = json.loads(p.read_text())
            if not r["pga_stable"]: upgraded.append(str(p.relative_to(self.root)))
        return {"steps": self.spec["pga_max_steps"] if upgraded else desired,
                "upgraded_because": upgraded, "bn_policy": "fixed_augmented_training_recalibration",
                "test_outcomes_used_for_decision": False}

    def pilot_stage(self, settings):
        tasks = tasks_for(self.spec, self.spec["pilot_seeds"])
        self.run_tasks("pilot", tasks, lambda ds, seed: tree(self.root, ds, seed, self.spec, self.device,
                       arms(self.spec), phase="pilot", steps=settings["steps"], check_budget=self.check))
        refinement = self.decision("pilot_refinement.json", lambda: {
            "required": settings["steps"] < self.spec["pga_max_steps"] and any(
                not r["pga_stable"] for r in pilot_covariates(self.root, False))})
        refined = refinement["required"]
        steps = self.spec["pga_max_steps"] if refined else settings["steps"]
        if refined:
            self.run_tasks("pilot_refinement", tasks, lambda ds, seed: tree(self.root, ds, seed, self.spec,
                           self.device, arms(self.spec), phase="pilot", steps=steps,
                           check_budget=self.check, training=False, refine=True))
        preliminary = self.decision("pilot_candidate_scan.json", lambda: select_conditions(
            pilot_covariates(self.root, refined), self.spec))
        fallback = preliminary["status"] != "selected" and bool(self.spec["fallback_updates"])
        if fallback:
            fine = [a for a in arms(self.spec, True) if a["kind"] == "updates"]
            self.run_tasks("fine_dose_fallback", tasks, lambda ds, seed: tree(self.root, ds, seed, self.spec,
                           self.device, fine, phase="pilot", steps=steps, check_budget=self.check, refine=refined))

        def freeze():
            result = select_conditions(pilot_covariates(self.root, refined), self.spec)
            result.update(effective_steps=steps, refined=refined, fallback_used=fallback,
                          frozen_unix=time.time(), protocol_signature=self.registration["signature"])
            result["selection_sha256"] = fingerprint(result)
            return result
        selection = self.decision("selection.json", freeze)
        if selection["status"] == "selected":
            print(f"Frozen comparison: {selection['chosen']['control']} vs {selection['chosen']['sam_condition']}", flush=True)
        else:
            print("No stable cross-dataset matching pair met the prespecified gate. Confirmation is skipped; no pair is forced.", flush=True)
        return selection

    def execute(self, stage):
        pilot_tasks = tasks_for(self.spec, self.spec["pilot_seeds"])
        if stage in ("all", "diagnostics"):
            if self.spec["diagnostics"]:
                self.run_tasks("diagnostics", pilot_tasks, lambda ds, seed: diagnose(
                    self.root, ds, seed, self.spec, self.device, self.check))
            self.decision("measurement_settings.json", self.diagnostic_settings)
            if stage == "diagnostics": return
        path = self.root / "measurement_settings.json"
        if not path.exists(): raise ValueError("Run the diagnostics stage first, or use --stage all")
        settings = json.loads(path.read_text())
        if stage in ("all", "pilot"):
            selection = self.pilot_stage(settings)
            if stage == "pilot": return
        else:
            selection = json.loads((self.root / "selection.json").read_text())
        if selection["status"] != "selected":
            self.write_report()
            self.update_status("complete_no_overlap")
            return
        conditions = list(selection["arms"])
        if not any(a["id"] == "sgd" for a in conditions):
            conditions.append(next(a for a in arms(self.spec) if a["id"] == "sgd"))
        confirm_tasks = tasks_for(self.spec, self.spec["confirmation_seeds"])
        if stage in ("all", "confirmation"):
            self.run_tasks("confirmation", confirm_tasks, lambda ds, seed: tree(
                self.root, ds, seed, self.spec, self.device, conditions, phase="confirmation",
                steps=selection["effective_steps"], check_budget=self.check))
            if stage == "confirmation": return
        if stage in ("all", "robustness"):
            spec = dict(self.spec, effective_steps=selection["effective_steps"])
            self.run_tasks("robustness", confirm_tasks, lambda ds, seed: robustness(
                self.root, ds, seed, spec, self.device, selection["arms"], self.check))
        self.write_report()
        self.update_status("complete")

    def write_report(self):
        from .report import report
        with guard(self.root): report(self.root)


def run(root, spec, device, index, count, hours, stage):
    pipeline = Pipeline(root, spec, device, index, count, hours)
    try:
        pipeline.execute(stage)
    except BudgetStop as exc:
        pipeline.update_status("budget_stopped", str(exc))
        atomic_json(root / f"worker{index}_budget_stop.json", {"reason": str(exc), "time": time.time()})
        pipeline.write_report()
        print(str(exc), flush=True)
        return 75
    except BaseException as exc:
        with guard(root):
            if not (root / "FAILED.json").exists():
                atomic_json(root / "FAILED.json", {"worker": index, "type": type(exc).__name__,
                            "message": str(exc), "traceback": traceback.format_exc(), "time": time.time()})
        pipeline.update_status("failed", str(exc))
        raise
    finally:
        pipeline.worker_lock.close()
    return 0
