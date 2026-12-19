from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
import traceback

import torch

from sam_study.measurement import evaluate
from sam_study.models import build_model
from sam_study.utils import atomic_json, fingerprint, seed_everything
from .core import BudgetStop, calibrate, finalize, fit, loaders, make_config
from .pipeline import Pipeline, guard
from .selection import pilot_covariates, select_conditions
from .settings import arms


class StageStop(RuntimeError):
    pass


def select_pair(rows, spec):
    result = select_conditions(rows, dict(spec, datasets=[spec["primary_dataset"]]))
    result["candidates"].sort(key=lambda r: (-int(r["acceptable"]), -r["total_matches"],
        -r["mean_sam_updates"], r["mean_distance"] if r["mean_distance"] is not None else float("inf"),
        r["control"], r["sam_condition"]))
    accepted = [r for r in result["candidates"] if r["acceptable"]]
    lookup = {r["condition"]: r["arm"] for r in rows}
    result.update(chosen=accepted[0] if accepted else None,
        arms=[lookup[accepted[0]["control"]], lookup[accepted[0]["sam_condition"]]] if accepted else [])
    return result


def forward_model(model, data, device):
    train, test = evaluate(model, data.train_full, device), evaluate(model, data.test, device)
    return {"train_loss":train["loss"], "train_accuracy":train["accuracy"],
            "test_loss":test["loss"], "test_accuracy":test["accuracy"]}


def legacy_bn(root, dataset, seed, spec, device, check):
    config = make_config(spec, dataset, seed, device)
    seed_everything(seed, True); torch.set_num_threads(config.cpu_threads)
    data, _, calibration, _ = loaders(config, spec)
    for method in ("sgd", "swa"):
        original = Path(spec["original_runs"])/dataset/f"{dataset}_{config.model}_{method}_seed{seed}"
        for policy in ("native", "clean", "augmented"):
            destination = root/"diagnostics"/dataset/f"seed{seed}"/f"{method}_{policy}.json"
            if destination.exists(): continue
            check()
            saved = torch.load(original/("last.pt" if method=="swa" else "final.pt"),
                               map_location="cpu", weights_only=True, mmap=True)
            state = {k.removeprefix("module."):v for k,v in saved["swa_model"].items() if k.startswith("module.")} if method=="swa" else saved["model"]
            model = build_model(config.model, data.metadata["classes"]).to(device)
            model.load_state_dict(state); del saved, state
            if policy!="native": calibrate(model, calibration[policy], torch.device(device), spec)
            row = forward_model(model, data, torch.device(device))
            row.update(dataset=dataset,seed=seed,method=method,bn_policy=policy,diagnostic_kind="forward_only")
            atomic_json(destination,row);del model
            print(f"BN check {dataset}/seed{seed}/{method}/{policy}: {row['test_accuracy']:.2f}%",flush=True)


class Focused(Pipeline):
    def __init__(self, *args):
        super().__init__(*args)
        if self.spec.get("deadline_KST"):
            self.deadline=min(self.deadline,datetime.fromisoformat(self.spec["deadline_KST"]).timestamp())
        self.update_status("starting")

    def cap_check(self, cap):
        self.check()
        if time.time()>=cap: raise StageStop("Stage time allowance reached")

    def block(self, phase, dataset, seed, conditions, steps, *, train=True, refine=False, check=None):
        check = check or self.check
        config=make_config(self.spec,dataset,seed,self.device)
        directory=self.root/phase/dataset/f"seed{seed}"
        test=phase=="replication"
        if train:
            for parent in sorted({a["parent"] for a in conditions}):
                arm={"id":parent+"_prefix","parent":parent,"kind":"prefix_sam" if parent=="sam" else "sgd","has_sam":parent=="sam"}
                fit(config,self.spec,directory/"parents"/parent,arm,target_epoch=self.spec["prefix_epochs"],
                    test=test,check_budget=check)
        for arm in conditions:
            child=directory/"conditions"/arm["id"]
            if train:
                fit(config,self.spec,child,arm,parent=directory/"parents"/arm["parent"]/"last.pt",test=test,check_budget=check)
            finalize(config,self.spec,child,steps,"selection",test=test,check_budget=check,refine=refine)

    def rows(self, phase, refined):
        filename="covariates_selection_refined.json" if refined else "covariates_selection.json"
        return [json.loads(p.read_text()) for p in (self.root/phase).glob(f"*/seed*/conditions/*/{filename}")]

    def outcomes(self, dataset, seed):
        config=make_config(self.spec,dataset,seed,self.device)
        seed_everything(seed,True);torch.set_num_threads(config.cpu_threads)
        data,_,calibration,_=loaders(config,self.spec)
        for child in sorted((self.root/"pilot"/dataset/f"seed{seed}"/"conditions").iterdir()):
            if not (child/"final.pt").exists(): continue
            for filename,destination,needs_bn in (("final.pt","test_outcome.json",False),
                                                 ("base_endpoint.pt","base_test_outcome.json",True)):
                if not (child/filename).exists() or (child/destination).exists():continue
                self.check()
                saved=torch.load(child/filename,map_location="cpu",weights_only=True,mmap=True)
                model=build_model(config.model,data.metadata["classes"]).to(self.device)
                model.load_state_dict(saved["model"]);del saved
                if needs_bn:calibrate(model,calibration["augmented"],torch.device(self.device),self.spec)
                row=forward_model(model,data,torch.device(self.device))
                row.update(dataset=dataset,seed=seed,condition=child.name,selection_frozen=True)
                atomic_json(child/destination,row);del model

    def execute_focused(self):
        spec=self.spec; seeds=spec["pilot_seeds"];primary=spec["primary_dataset"]; replication=spec["replication_dataset"]
        primary_tasks=[(primary,seed) for seed in seeds]
        if spec["diagnostics"]:
            cap=self.decision("bn_time_allowance.json",lambda:{"until":time.time()+spec["bn_hours_cap"]*3600})["until"]
            def diagnostic(ds,seed):
                try:legacy_bn(self.root,ds,seed,spec,self.device,lambda:self.cap_check(cap))
                except StageStop:atomic_json(self.root/"bn_budget_limited.json",{"stopped_unix":time.time()})
            self.run_tasks("bn_forward",[(ds,s) for ds in spec["datasets"] for s in seeds],diagnostic)
        conditions=arms(spec);steps=spec["pga_steps"][1]
        self.run_tasks("primary",primary_tasks,lambda ds,s:self.block("pilot",ds,s,conditions,steps))
        refinement=self.decision("primary_refinement.json",lambda:{"required":steps<spec["pga_max_steps"] and any(not r["pga_stable"] for r in self.rows("pilot",False))})["required"]
        if refinement:
            steps=spec["pga_max_steps"]
            self.run_tasks("primary_refinement",primary_tasks,lambda ds,s:self.block("pilot",ds,s,conditions,steps,train=False,refine=True))
        scan=self.decision("primary_scan.json",lambda:select_pair(pilot_covariates(self.root,refinement),spec))
        fallback=self.decision("fallback_gate.json",lambda:{"run":scan["status"]!="selected" and self.deadline-time.time()>spec["fallback_min_remaining_hours"]*3600,
            "until":time.time()+spec["fallback_hours_cap"]*3600})
        if fallback["run"]:
            condition={"id":"late_1","parent":"sgd","kind":"late","k":1,"has_sam":True}
            def fine(ds,seed):
                try:self.block("pilot",ds,seed,[condition],steps,refine=refinement,check=lambda:self.cap_check(fallback["until"]))
                except StageStop:atomic_json(self.root/"fallback_budget_limited.json",{"stopped_unix":time.time()})
            self.run_tasks("fallback",primary_tasks,fine)

        def freeze():
            rows=pilot_covariates(self.root,refinement)
            # A partially completed fallback is never eligible for selection.
            if len([r for r in rows if r["condition"]=="late_1"])!=len(seeds):
                rows=[r for r in rows if r["condition"]!="late_1"]
            result=select_pair(rows,spec)
            result.update(effective_steps=steps,refined=refinement,frozen_unix=time.time(),
                protocol_signature=self.registration["signature"],fallback_used=fallback["run"])
            result["selection_sha256"]=fingerprint(result)
            return result
        selection=self.decision("selection.json",freeze)
        # Test evaluation starts only after the comparison has been frozen.
        self.run_tasks("primary_outcomes",primary_tasks,self.outcomes)
        if selection["status"]!="selected":
            self.write_report();self.update_status("complete_no_overlap");return
        print(f"Frozen pair: {selection['chosen']['control']} vs {selection['chosen']['sam_condition']}",flush=True)
        gate=self.decision("replication_gate.json",lambda:{"run":self.deadline-time.time()>=spec["replication_min_remaining_hours"]*3600,
            "remaining_hours":(self.deadline-time.time())/3600})
        if not gate["run"]:
            self.write_report();self.update_status("primary_complete_replication_skipped");return
        tasks=[(replication,seed) for seed in seeds]
        self.run_tasks("replication",tasks,lambda ds,s:self.block("replication",ds,s,selection["arms"],steps))
        rep_refine=self.decision("replication_refinement.json",lambda:{"required":steps<spec["pga_max_steps"] and any(not r["pga_stable"] for r in self.rows("replication",False))})["required"]
        if rep_refine:
            self.run_tasks("replication_refinement",tasks,lambda ds,s:self.block("replication",ds,s,selection["arms"],spec["pga_max_steps"],train=False,refine=True))
        optional=self.decision("optional_gate.json",lambda:{"run":spec["optional_probe"] and self.deadline-time.time()>=spec["optional_min_remaining_hours"]*3600,
            "remaining_hours":(self.deadline-time.time())/3600,
            "until":min(self.deadline-spec["report_reserve_hours"]*3600,time.time()+spec["optional_hours_cap"]*3600)})
        if optional["run"]:
            def extra(ds,seed):
                config=make_config(spec,ds,seed,self.device)
                try:
                    for arm in selection["arms"]:
                        directory=self.root/"pilot"/ds/f"seed{seed}"/"conditions"/arm["id"]
                        finalize(config,spec,directory,spec["pga_max_steps"],"confirmation",test=True,refine=True,
                                 check_budget=lambda:self.cap_check(optional["until"]))
                except StageStop:atomic_json(self.root/"optional_budget_limited.json",{"stopped_unix":time.time()})
            self.run_tasks("optional_disjoint_probe",primary_tasks,extra)
        self.write_report();self.update_status("complete")

    def write_report(self):
        from .focused_report import report
        with guard(self.root):report(self.root)


def run(root,spec,device,index,count,hours):
    pipeline=Focused(root,spec,device,index,count,hours)
    try:pipeline.execute_focused()
    except BudgetStop as exc:
        pipeline.update_status("budget_stopped",str(exc));pipeline.write_report();return 75
    except BaseException as exc:
        with guard(root):
            if not (root/"FAILED.json").exists():
                atomic_json(root/"FAILED.json",{"worker":index,"message":str(exc),"traceback":traceback.format_exc()})
        pipeline.update_status("failed",str(exc));raise
    finally:pipeline.worker_lock.close()
    return 0
