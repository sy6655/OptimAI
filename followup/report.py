"""Describe every confirmation seed, including unmatched and negative results."""
from __future__ import annotations

import csv
import html
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sam_study.utils import atomic_json
from .selection import eligible_pair


def export(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def report(root: Path):
    registration = json.loads((root / "protocol.json").read_text())
    spec = registration["payload"]["settings"]
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {"status": "pilot_incomplete"}
    output = root / "analysis"; output.mkdir(exist_ok=True)
    rows = [json.loads(p.read_text()) for p in sorted((root / "confirmation").glob("*/seed*/conditions/*/covariates_confirmation.json"))]
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    export(output / "confirmation_runs.csv", flat)
    pilot_rows = [json.loads(p.read_text()) for p in sorted((root / "pilot").glob("*/seed*/conditions/*/covariates_selection*.json"))]
    export(output / "pilot_covariates.csv", [{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in pilot_rows])
    diagnostics = [json.loads(p.read_text()) for p in sorted((root / "diagnostics").glob("*/seed*/*.json"))]
    export(output / "bn_diagnostics.csv", [{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in diagnostics])
    robust = [json.loads(p.read_text()) for p in sorted((root / "confirmation").glob("*/seed*/conditions/*/robustness/*.json"))]
    export(output / "robustness.csv", [{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in robust])
    paired, aggregates = [], []
    if selection["status"] == "selected":
        control, treated = selection["chosen"]["control"], selection["chosen"]["sam_condition"]
        lookup = {(r["dataset"], r["seed"], r["condition"]):r for r in rows}
        for ds in spec["datasets"]:
            for seed in spec["confirmation_seeds"]:
                a,b=lookup.get((ds,seed,control)),lookup.get((ds,seed,treated))
                if a is None or b is None:continue
                paired.append({"dataset":ds,"seed":seed,"control":control,"sam_condition":treated,
                    "matched_primary20":eligible_pair(a,b,spec["matching_tolerance"]),
                    "matched_secondary10":eligible_pair(a,b,0.1),
                    "control_accuracy":a["test_accuracy"],"sam_accuracy":b["test_accuracy"],
                    "accuracy_difference_pp":b["test_accuracy"]-a["test_accuracy"]})
            for scope in ("all_seeds","matched_primary20","matched_secondary10"):
                members=[p for p in paired if p["dataset"]==ds and (scope=="all_seeds" or p[scope])]
                values=[p["accuracy_difference_pp"] for p in members]
                n=len(values);mean=statistics.mean(values) if values else None
                sd=statistics.stdev(values) if n>1 else None
                critical={2:12.7062047364,3:4.3026527299,4:3.1824463053,5:2.7764451052}.get(n)
                margin=critical*sd/math.sqrt(n) if critical and sd is not None else None
                aggregates.append({"dataset":ds,"scope":scope,"n_seeds":n,"mean_difference_pp":mean,
                    "sample_sd_pp":sd,"model_based_t95_low":mean-margin if margin is not None else None,
                    "model_based_t95_high":mean+margin if margin is not None else None})
    export(output / "paired_seeds.csv", paired);export(output / "summary.csv", aggregates)
    atomic_json(output / "analysis.json", {"generated_KST":datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        "selection":selection,"n_confirmed_models":len(rows),"paired":paired,"summary":aggregates,
        "caveats":["Operational matching is not statistical equivalence or causal identification.",
                   "Pilot and confirmation are separate. All unmatched seeds are reported.",
                   "Confidence intervals assume Gaussian independent seed effects; test-set sampling uncertainty is not included."]})
    if rows:
        os.environ.setdefault("MPLCONFIGDIR",str(output/".matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(spec["datasets"]),figsize=(6*len(spec["datasets"]),4),squeeze=False,constrained_layout=True)
        for ax,ds in zip(axes[0],spec["datasets"]):
            subset=[p for p in paired if p["dataset"]==ds]
            for p in subset:
                ax.scatter(p["seed"],p["accuracy_difference_pp"],color="#1768ac" if p["matched_primary20"] else "#999999",
                           marker="o" if p["matched_primary20"] else "x",s=60)
            ax.axhline(0,color="black",lw=0.8);ax.set_title(ds.upper());ax.set_xlabel("Fresh training seed")
            ax.set_ylabel("SAM-history minus control accuracy (pp)");ax.grid(alpha=0.2)
        fig.savefig(output/"paired_accuracy.png",dpi=180);fig.savefig(output/"paired_accuracy.pdf");plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for ds in spec["datasets"]:
            for condition in sorted({r["condition"] for r in rows}):
                members=[r for r in rows if r["dataset"]==ds and r["condition"]==condition]
                grouped=defaultdict(list)
                for r in members:
                    history=Path(r["run_dir"])/"history.jsonl"
                    for line in history.read_text().splitlines():
                        item=json.loads(line)
                        if 'test_accuracy' in item:grouped[item['epoch']].append(item)
                xs=sorted(grouped)
                for ax,key in zip(axes,('test_accuracy','test_loss')):
                    if xs:ax.plot(xs,[statistics.mean(r[key] for r in grouped[e]) for e in xs],label=f'{ds}/{condition}')
                    ax.set_xlabel('Epoch');ax.set_ylabel(key.replace('_',' '));ax.grid(alpha=0.2)
        axes[0].legend(fontsize=7);fig.savefig(output/'test_curves.png',dpi=180);plt.close(fig)
    header="<tr><th>데이터</th><th>범위</th><th>seed 수</th><th>SAM 이력 − 기준 (%p)</th></tr>"
    table="".join(f"<tr><td>{r['dataset']}</td><td>{r['scope']}</td><td>{r['n_seeds']}</td><td>{r['mean_difference_pp']:+.4f}</td></tr>" if r['mean_difference_pp'] is not None else f"<tr><td>{r['dataset']}</td><td>{r['scope']}</td><td>0</td><td>매칭된 쌍이 없습니다.</td></tr>" for r in aggregates)
    text=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>SAM 후속 실험 분석</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:35px auto;line-height:1.8;padding:20px}}td,th{{padding:10px;border-bottom:1px solid #ddd}}img{{max-width:100%}}code{{background:#eee;padding:3px}}</style>
<h1>SAM 후속 실험 분석</h1><p>선택 상태: <strong>{html.escape(selection['status'])}</strong> · 확인한 최종 모델: {len(rows)}개입니다.</p>
<p>파일럿 조건 선택에는 test 정확도를 사용하지 않았습니다. 확인 단계의 모든 seed와 매칭되지 않은 결과도 함께 보고합니다. 아래 20/10%는 공변량 비교를 위한 운영상 기준이며 통계적 동등성의 증명은 아닙니다.</p>
<table>{header}{table}</table><p>실험 조건과 선택 근거는 <a href="../selection.json">selection.json</a>에서 확인하실 수 있습니다.</p>
<p><a href="confirmation_runs.csv">개별 모델</a> · <a href="paired_seeds.csv">모든 seed 쌍</a> · <a href="summary.csv">집계</a> · <a href="bn_diagnostics.csv">BN 진단</a> · <a href="robustness.csv">측정 반경·BN 민감도</a></p>
<p>매칭 후 정확도 차이가 남아도 선택한 flatness 지표만으로 차이가 설명되지 않는다는 근거입니다. 특정 perturbation 메커니즘의 인과적 입증으로 확대하지 않습니다. 새 seed도 같은 CIFAR test set을 사용합니다.</p>"""
    if (output/'paired_accuracy.png').exists():text+='<img src="paired_accuracy.png" alt="Seed별 accuracy 차이"><img src="test_curves.png" alt="확인 단계의 test 곡선">'
    (output/'report.html').write_text(text+'</html>',encoding='utf-8')
    print(f"Report saved: {output/'report.html'}",flush=True)
