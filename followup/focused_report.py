from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

from sam_study.utils import atomic_json
from .report import export
from .selection import eligible_pair
from .settings import arms


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def report(root):
    spec=read(root/"protocol.json")["payload"]["settings"]
    selection=read(root/"selection.json",{"status":"incomplete"})
    output=root/"analysis";output.mkdir(exist_ok=True)
    rows=[];missing=[]
    fallback=read(root/"fallback_gate.json",{}).get("run",False)
    for phase,dataset in (("pilot",spec["primary_dataset"]),("replication",spec["replication_dataset"])):
        refined=read(root/("primary_refinement.json" if phase=="pilot" else "replication_refinement.json"),{}).get("required",False)
        steps=spec["pga_max_steps"] if refined else selection.get("effective_steps",spec["pga_steps"][1]) if phase=="replication" else spec["pga_steps"][1]
        names=[a["id"] for a in arms(spec)] + (["late_1"] if fallback else []) if phase=="pilot" else [a["id"] for a in selection.get("arms",[])]
        for seed in spec["pilot_seeds"]:
            for name in names:
                directory=root/phase/dataset/f"seed{seed}"/"conditions"/name
                cov=read(directory/"covariates_selection_refined.json") or read(directory/"covariates_selection.json")
                if cov is None:
                    missing.append({"phase":phase,"dataset":dataset,"seed":seed,"condition":name,"reason":"final metrics missing"});continue
                row=dict(cov,phase=phase)
                outcome=read(directory/"test_outcome.json")
                if outcome:row.update({k:v for k,v in outcome.items() if k.startswith("test_")})
                row["expected_measurement_steps"]=steps
                if cov["pga_steps"]!=steps:row["eligible_measurement"]=False
                if "test_accuracy" not in row:missing.append({"phase":phase,"dataset":dataset,"seed":seed,"condition":name,"reason":"test outcome not yet evaluated"})
                rows.append(row)
    scalar=lambda r:{k:v for k,v in r.items() if not isinstance(v,(dict,list))}
    export(output/"runs.csv",[scalar(r) for r in rows])
    diagnostics=[read(p) for p in sorted((root/"diagnostics").glob("*/seed*/*.json"))]
    export(output/"bn_diagnostics.csv",diagnostics)
    base=[]
    for directory in (root/"pilot").glob("*/seed*/conditions/*"):
        saved=read(directory/"base_test_outcome.json")
        if saved:base.append(saved)
    export(output/"swa_base_outcomes.csv",base)
    optional=[read(p) for p in (root/"pilot").glob("*/seed*/conditions/*/covariates_confirmation_refined.json")]
    export(output/"optional_probe.csv",[scalar(r) for r in optional])
    paired=[];summary=[]
    if selection["status"]=="selected":
        control,treated=selection["chosen"]["control"],selection["chosen"]["sam_condition"]
        lookup={(r["phase"],r["seed"],r["condition"]):r for r in rows}
        for phase,dataset in (("pilot",spec["primary_dataset"]),("replication",spec["replication_dataset"])):
            for seed in spec["pilot_seeds"]:
                a,b=lookup.get((phase,seed,control)),lookup.get((phase,seed,treated))
                if not a or not b or "test_accuracy" not in a or "test_accuracy" not in b:continue
                paired.append({"phase":phase,"dataset":dataset,"seed":seed,"control":control,"sam_condition":treated,
                    "matched20":eligible_pair(a,b,spec["matching_tolerance"]),"matched10":eligible_pair(a,b,0.1),
                    "control_accuracy":a["test_accuracy"],"sam_accuracy":b["test_accuracy"],
                    "difference_pp":b["test_accuracy"]-a["test_accuracy"]})
            for scope in ("all","matched20","matched10"):
                values=[r["difference_pp"] for r in paired if r["phase"]==phase and (scope=="all" or r[scope])]
                n=len(values);mean=statistics.mean(values) if n else None;sd=statistics.stdev(values) if n>1 else None
                t={2:12.7062047364,3:4.3026527299}.get(n)
                margin=t*sd/math.sqrt(n) if t and sd is not None else None
                summary.append({"phase":phase,"dataset":dataset,"scope":scope,"n":n,"mean_difference_pp":mean,
                    "sample_sd_pp":sd,"t95_low":mean-margin if margin is not None else None,"t95_high":mean+margin if margin is not None else None})
    export(output/"paired_seeds.csv",paired);export(output/"summary.csv",summary)
    completeness={"selection_status":selection["status"],"models_with_covariates":len(rows),
        "models_with_test_outcomes":sum("test_accuracy" in r for r in rows),"missing":missing,
        "BN_cases_completed":len(diagnostics),"replication_gate":read(root/"replication_gate.json"),
        "optional_gate":read(root/"optional_gate.json"),"absolute_deadline_KST":spec.get("deadline_KST")}
    atomic_json(output/"completion.json",completeness)
    atomic_json(output/"analysis.json",{"generated_KST":datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        "selection":selection,"paired":paired,"summary":summary,"completion":completeness,
        "caveats":["CIFAR10 condition selection is exploratory; CIFAR100 evaluates the frozen pair.",
                   "Operational matching is not statistical equivalence or unique causal identification.",
                   "Seed intervals assume Gaussian independent seed effects and exclude test-set sampling uncertainty."]})
    observed=[r for r in rows if "test_accuracy" in r]
    if observed:
        os.environ.setdefault("MPLCONFIGDIR",str(output/".matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for ax,phase in zip(axes,("pilot","replication")):
            names=sorted({r["condition"] for r in observed if r["phase"]==phase})
            values=[[r["test_accuracy"] for r in observed if r["phase"]==phase and r["condition"]==name] for name in names]
            ax.errorbar(range(len(names)),[statistics.mean(v) for v in values],yerr=[statistics.stdev(v) if len(v)>1 else 0 for v in values],fmt="o",capsize=4)
            ax.set_xticks(range(len(names)),names,rotation=35,ha="right");ax.set_title(phase);ax.set_ylabel("Final accuracy (%)");ax.grid(alpha=.2)
        fig.savefig(output/"accuracy.png",dpi=180);fig.savefig(output/"accuracy.pdf");plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for phase in ("pilot","replication"):
            for name in sorted({r["condition"] for r in observed if r["phase"]==phase}):
                grouped=defaultdict(list)
                for r in observed:
                    if r["phase"]!=phase or r["condition"]!=name:continue
                    for line in (Path(r["run_dir"])/"history.jsonl").read_text().splitlines():
                        item=json.loads(line);grouped[item["epoch"]].append(item)
                for ax,key in zip(axes,("train_loss","test_accuracy")):
                    xs=[e for e in sorted(grouped) if key in grouped[e][0]]
                    if xs:ax.plot(xs,[statistics.mean(r[key] for r in grouped[e] if key in r) for e in xs],label=f"{phase}/{name}")
                    ax.set_xlabel("Epoch");ax.set_ylabel(key);ax.grid(alpha=.2)
        for ax in axes:
            if ax.lines:ax.legend(fontsize=6)
        fig.savefig(output/"curves.png",dpi=180);plt.close(fig)
    body=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>SAM 집중 실험 분석</title>
<style>body{{font-family:system-ui;max-width:1000px;margin:35px auto;line-height:1.8;padding:20px}}img{{max-width:100%}}</style>
<h1>SAM 집중 실험 분석</h1><p>조건 선택 상태: {html.escape(selection['status'])} · 최종 지표 {len(rows)}개 · Test 평가 {len(observed)}개 · 미완료 항목 {len(missing)}개입니다.</p>
<p>CIFAR-10에서 조건을 선택하고 CIFAR-100에서 고정한 두 조건을 재현합니다. Test 결과는 조건 선택에 사용하지 않았습니다. 매칭되지 않은 seed도 보고합니다. 20/10%는 운영상 기준이며 통계적 동등성이나 perturbation의 인과 효과를 증명하지 않습니다.</p>
<p>파일럿에는 train 곡선을, 조건 고정 후 재현 단계에는 train/test 곡선을 기록합니다. SWA 학습 중 곡선은 비평균 base 모델의 값이며 최종 정확도는 공통 BN 보정 모델의 값입니다.</p>
<p><a href="runs.csv">전체 모델</a> · <a href="paired_seeds.csv">Seed별 차이</a> · <a href="summary.csv">집계</a> · <a href="bn_diagnostics.csv">BN 진단</a> · <a href="swa_base_outcomes.csv">SWA base 평가</a> · <a href="optional_probe.csv">별도 표본 측정</a> · <a href="completion.json">완료·누락 현황</a></p>'''
    if (output/"accuracy.png").exists():body+='<img src="accuracy.png"><img src="curves.png">'
    (output/"report.html").write_text(body+"</html>",encoding="utf-8")
    print(f"Report: {output/'report.html'}",flush=True)
