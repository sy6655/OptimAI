"""Aggregate final results, match covariates, and export the three research figures."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from sam_study.matching import DEFAULT_PLAN, freeze_plan, select_pairs, validate_plan
from sam_study.utils import atomic_json, fingerprint, read_jsonl


METHOD_ORDER = ["sgd", "sam", "rp", "early_sam", "late_sam", "swa"]
LABELS = {"sgd": "SGD", "sam": "Full SAM", "rp": "Random perturbation", "early_sam": "Early SAM",
          "late_sam": "Late SAM", "swa": "SGD + SWA"}
COLORS = dict(zip(METHOD_ORDER, ["#666666", "#2878b5", "#e07b39", "#5b9b59", "#a45fa2", "#b39724"]))


def write_csv(path: Path, rows: list[dict], fallback_fields: list[str] | None = None) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else fallback_fields or []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float | None]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row.get("training_rho"))].append(row)
    results = []
    for (method, rho), members in sorted(groups.items(), key=lambda item: (METHOD_ORDER.index(item[0][0]), item[0][1] or 0)):
        group = {"method": method, "training_rho": rho, "n": len(members),
                 "seeds": ",".join(str(row["seed"]) for row in members)}
        for metric in ("test_accuracy", "train_accuracy", "test_loss", "train_loss", "loss_gap", "sharpness",
                       "normalized_sharpness", "hessian_lambda_max", "optimizer_updates", "train_forward_batches",
                       "train_backward_batches", "train_seconds", "evaluation_seconds", "measurement_seconds"):
            values = [row[metric] for row in members if row.get(metric) is not None]
            if values:
                group[f"{metric}_mean"], group[f"{metric}_std"] = mean_std(values)
        results.append(group)
    return results


def plot_figures(rows: list[dict], pairs: list[dict], output: Path, metric: str) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for method in METHOD_ORDER:
        members = [row for row in rows if row["method"] == method]
        if not members:
            continue
        for axis, sharpness_metric in zip(axes, ("sharpness", "normalized_sharpness")):
            available = [row for row in members if sharpness_metric in row]
            axis.scatter([row[sharpness_metric] for row in available], [row["test_accuracy"] for row in available],
                         label=LABELS[method], color=COLORS[method], s=38, alpha=0.85)
            axis.set_xlabel(sharpness_metric.replace("_", " ").capitalize())
            axis.set_ylabel("Test accuracy (%)")
            axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.savefig(output / "accuracy_vs_sharpness.png")
    fig.savefig(output / "accuracy_vs_sharpness.pdf")
    plt.close(fig)

    trajectories = defaultdict(lambda: defaultdict(list))
    for row in rows:
        path = Path(row["run_dir"])
        records = {record["epoch"]: record for record in read_jsonl(path / "history.jsonl")}
        for record in read_jsonl(path / "sharpness_history.jsonl"):
            records.setdefault(record["epoch"], {"epoch": record["epoch"]}).update(
                {key: record[key] for key in ("sharpness", "normalized_sharpness") if key in record})
        # SWA trajectories are base SGD; the final averaged model is a separate marker.
        if row["method"] != "swa":
            final = records.setdefault(row["epoch"], {"epoch": row["epoch"]})
            final.update({key: row[key] for key in ("sharpness", "normalized_sharpness", "test_accuracy") if key in row})
        for epoch, record in records.items():
            trajectories[(row["method"], row.get("training_rho"))][epoch].append(record)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for (method, rho), epochs in sorted(trajectories.items(), key=lambda item: (METHOD_ORDER.index(item[0][0]), item[0][1] or 0)):
        label = LABELS[method] + (f" (rho={rho:g})" if rho is not None else "")
        if method == "swa":
            label += " base trajectory"
        for axis, key in zip(axes, ("test_accuracy", metric)):
            points = []
            for epoch, records in sorted(epochs.items()):
                values = [record[key] for record in records if key in record]
                if values:
                    mean, std = mean_std(values)
                    points.append((epoch, mean, std or 0.0))
            if points:
                x, y, sd = map(np.array, zip(*points))
                axis.plot(x, y, label=label, color=COLORS[method], linewidth=1.5,
                          marker="o" if key == metric else None, markersize=3,
                          linestyle="--" if rho is not None and rho != 0.05 else "-")
                axis.fill_between(x, y - sd, y + sd, color=COLORS[method], alpha=0.09)
    swa_rows = [row for row in rows if row["method"] == "swa"]
    for axis, key in zip(axes, ("test_accuracy", metric)):
        for i, row in enumerate(swa_rows):
            if key in row:
                axis.scatter(row["epoch"], row[key], color=COLORS["swa"], marker="*", s=80,
                             label="SWA final average" if i == 0 else None, zorder=4)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_ylabel(metric.replace("_", " ").capitalize())
    axes[1].set_xlabel("Epoch")
    axes[0].legend(fontsize=7, ncol=2)
    fig.savefig(output / "metrics_vs_epoch.png")
    fig.savefig(output / "metrics_vs_epoch.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(max(7, min(15, len(pairs) * 0.65)), 4), constrained_layout=True)
    if pairs:
        for i, pair in enumerate(pairs):
            axis.plot([i, i], [pair["test_accuracy_a"], pair["test_accuracy_b"]], color="#bbbbbb", zorder=1)
            axis.scatter(i, pair["test_accuracy_a"], color=COLORS[pair["method_a"]], marker="o", zorder=3)
            axis.scatter(i, pair["test_accuracy_b"], color=COLORS[pair["method_b"]], marker="s", zorder=3)
        axis.set_xticks(range(len(pairs)))
        axis.set_xticklabels([f"{p['method_a']} / {p['method_b']}\ns={p['seed_a']}" for p in pairs],
                             rotation=60, ha="right", fontsize=7)
        axis.set_ylabel("Test accuracy (%)")
        axis.set_title("Covariate-matched pairs (circle=A, square=B)")
    else:
        axis.text(0.5, 0.5, "No pairs satisfy the prespecified tolerances.\nNo forced matching.",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
    axis.grid(axis="y", alpha=0.2)
    fig.savefig(output / "matched_accuracy.png")
    fig.savefig(output / "matched_accuracy.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/cifar10"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--result-name", default="summary.json")
    parser.add_argument("--init-plan", action="store_true", help="Register criteria before running single-run training")
    parser.add_argument("--matching-plan", type=Path)
    parser.add_argument("--exploratory", action="store_true", help="Explicitly label a plan registered after results exist")
    args = parser.parse_args()
    if args.init_plan:
        plan = json.loads(args.matching_plan.read_text(encoding="utf-8")) if args.matching_plan else DEFAULT_PLAN
        path = freeze_plan(args.runs, plan, args.exploratory)
        print(f"Registered {path}")
        return
    if args.matching_plan or args.exploratory:
        parser.error("--matching-plan and --exploratory apply only to --init-plan")
    plan_path = args.runs / "analysis_plan.json"
    if not plan_path.exists():
        parser.error("No frozen analysis_plan.json. Run --init-plan before training; "
                     "for existing data, use --init-plan --exploratory.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_plan(plan)
    registration = json.loads((args.runs / "analysis_plan_registration.json").read_text(encoding="utf-8"))
    if fingerprint(plan) != registration["plan_sha256"]:
        parser.error("The matching plan changed after registration")
    if Path(args.result_name).name != args.result_name:
        parser.error("result-name must be a filename")
    paths = sorted(args.runs.rglob(args.result_name))
    rows = []
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        if "method" in row and "test_accuracy" in row:
            row["run_dir"] = str(path.parent.resolve())
            rows.append(row)
    if not rows:
        parser.error("No experiment results found")
    if len({row["run_id"] for row in rows}) != len(rows):
        parser.error("Duplicate run IDs: analyze separate experiment roots")
    if len({row.get("comparison_sha256") for row in rows}) > 1 or len({row.get("protocol_sha256") for row in rows}) > 1:
        parser.error("Incompatible training or measurement protocols; analyze each protocol in a separate directory")
    if not all(plan["sharpness_metric"] in row for row in rows):
        parser.error("Some results lack sharpness. Measure final.pt and use --result-name remeasured.json")
    output = args.output or args.runs / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    selected = select_pairs(rows, plan)
    atomic_json(output / "selected_pairs_covariates.json", selected)
    by_id = {row["run_id"]: row for row in rows}
    pairs = []
    for selection in selected:
        a, b = by_id[selection["run_a"]], by_id[selection["run_b"]]
        pairs.append({**selection, "training_rho_a": a.get("training_rho"), "training_rho_b": b.get("training_rho"),
                      "test_accuracy_a": a["test_accuracy"], "test_accuracy_b": b["test_accuracy"],
                      "accuracy_difference_b_minus_a_pp": b["test_accuracy"] - a["test_accuracy"],
                      "sharpness_a": a[plan["sharpness_metric"]], "sharpness_b": b[plan["sharpness_metric"]],
                      "train_loss_a": a["train_loss"], "train_loss_b": b["train_loss"]})
    flat_rows = [{key: value for key, value in row.items() if not isinstance(value, (dict, list))} for row in rows]
    grouped = aggregate(rows)
    write_csv(output / "runs.csv", flat_rows)
    write_csv(output / "summary.csv", grouped)
    write_csv(output / "matched_pairs.csv", pairs, ["run_a", "run_b", "accuracy_difference_b_minus_a_pp"])
    contrasts = []
    for key, members in itertools.groupby(sorted(pairs, key=lambda p: (p["method_a"], p["method_b"])),
                                          key=lambda p: (p["method_a"], p["method_b"])):
        members = list(members)
        mean, std = mean_std([p["accuracy_difference_b_minus_a_pp"] for p in members])
        contrasts.append({"method_a": key[0], "method_b": key[1], "n_pairs": len(members),
                          "n_distinct_seeds": len({(p["seed_a"], p["seed_b"]) for p in members}),
                          "mean_accuracy_difference_b_minus_a_pp": mean, "std_accuracy_difference_pp": std})
    write_csv(output / "matched_contrasts.csv", contrasts, ["method_a", "method_b", "n_pairs"])
    # Correlation is descriptive and secondary to the covariate-matched comparisons.
    x = np.array([row[plan["sharpness_metric"]] for row in rows])
    y = np.array([row["test_accuracy"] for row in rows])
    correlation = float(np.corrcoef(x, y)[0, 1]) if len(rows) > 2 and np.std(x) > 0 and np.std(y) > 0 else None
    analysis = {"n_runs": len(rows), "n_matched_pairs": len(pairs), "exploratory_plan": registration["exploratory"],
                "plan": plan, "plan_sha256": fingerprint(plan), "pearson_sharpness_accuracy": correlation,
                "summary": grouped, "matched_contrasts": contrasts,
                "interpretation": "Descriptive association only. Matching cannot establish a causal perturbation effect. "
                                  "Pairs can share models across method contrasts and are not independent replicates. "
                                  "Default tolerances are starting choices, not validated equivalence margins."}
    atomic_json(output / "analysis.json", analysis)
    plot_figures(rows, pairs, output, plan["sharpness_metric"])
    print(f"Analyzed {len(rows)} runs; {len(pairs)} matched pairs. Saved CSV, JSON, PNG, PDF to {output}")
    if not pairs:
        print("No matches: collect more radii under the frozen criteria; do not force pairs or tune to accuracy.")


if __name__ == "__main__":
    main()
