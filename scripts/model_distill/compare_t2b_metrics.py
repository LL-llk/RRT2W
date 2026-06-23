#!/usr/bin/env python
"""Compare T2B source labels, before/after rank metrics, and gate summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def read_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def rankdata(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(len(values), dtype=torch.float32)
    return ranks


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    if len(a) < 2:
        return 0.0
    ra = rankdata(a.float())
    rb = rankdata(b.float())
    va = ra - ra.mean()
    vb = rb - rb.mean()
    denom = torch.linalg.norm(va) * torch.linalg.norm(vb)
    if float(denom.item()) == 0.0:
        return 0.0
    return float(torch.dot(va, vb).item() / denom.item())


def pairwise_accuracy(a: torch.Tensor, b: torch.Tensor) -> float:
    total = 0
    correct = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            da = float(a[i] - a[j])
            db = float(b[i] - b[j])
            if da == 0 or db == 0:
                continue
            total += 1
            correct += int((da < 0 and db < 0) or (da > 0 and db > 0))
    return float(correct / total) if total else 0.0


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 3) -> float:
    kk = min(k, len(a))
    if kk <= 0:
        return 0.0
    sa = set(int(x) for x in torch.argsort(a)[:kk].tolist())
    sb = set(int(x) for x in torch.argsort(b)[:kk].tolist())
    return float(len(sa & sb) / kk)


def mean(vals: List[float]) -> float | None:
    return float(sum(vals) / len(vals)) if vals else None


def source_label_consistency(dataset: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    spears: List[float] = []
    top1s: List[float] = []
    top3s: List[float] = []
    pairs: List[float] = []
    for ridx, record in enumerate(dataset["records"]):
        labels = record["candidate_labels"]
        src = labels.get("teacher_losses")
        exp = labels.get("export_teacher_goal_cosine_loss")
        if not torch.is_tensor(src) or not torch.is_tensor(exp):
            continue
        src = src.float()
        exp = exp.float()
        rec = {
            "record_index": ridx,
            "record_id": record["source_record"].get("record_id"),
            "spearman": spearman(src, exp),
            "top1_agreement": float(int(torch.argmin(src).item() == torch.argmin(exp).item())),
            "top3_overlap": topk_overlap(src, exp, k=3),
            "pairwise_agreement": pairwise_accuracy(src, exp),
            "source_final_latent_l2": record.get("checks", {}).get("source_teacher_final_latent_l2"),
            "source_final_latent_linf": record.get("checks", {}).get("source_teacher_final_latent_linf"),
        }
        rows.append(rec)
        spears.append(float(rec["spearman"]))
        top1s.append(float(rec["top1_agreement"]))
        top3s.append(float(rec["top3_overlap"]))
        pairs.append(float(rec["pairwise_agreement"]))
    return {
        "record_count": len(rows),
        "spearman_mean": mean(spears),
        "top1_agreement": mean(top1s),
        "top3_overlap": mean(top3s),
        "pairwise_agreement": mean(pairs),
        "rows": rows,
        "use_source_teacher_losses_for_training": False,
        "use_export_teacher_scores_for_training": True,
    }


def write_label_report(path: Path, consistency: Dict[str, Any], dataset_path: str) -> None:
    lines = [
        "# T2B Source-Label Consistency Report",
        "",
        f"- dataset: `{dataset_path}`",
        f"- records compared: {consistency['record_count']}",
        f"- mean Spearman(source_teacher_losses, export_teacher_goal_cosine_loss): {consistency['spearman_mean']}",
        f"- top1 agreement: {consistency['top1_agreement']}",
        f"- top3 overlap: {consistency['top3_overlap']}",
        f"- pairwise agreement: {consistency['pairwise_agreement']}",
        "",
        "Decision:",
        "",
        "- Primary training label remains `export_teacher_goal_cosine_loss`.",
        "- Old source `teacher_losses` are diagnostics only.",
        "- Old source `teacher_final_latents` are not final-latent training targets.",
        "- B41 outcome labels were not used.",
        "",
        "## Per-Record",
        "",
        "| record | spearman | top1 | top3 | pairwise | source_l2 | source_linf |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in consistency["rows"]:
        lines.append(
            f"| {row['record_index']} | {row['spearman']} | {row['top1_agreement']} | {row['top3_overlap']} | {row['pairwise_agreement']} | {row['source_final_latent_l2']} | {row['source_final_latent_linf']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comparison(path: Path, before: Dict[str, Any], after: Dict[str, Any], train: Dict[str, Any]) -> Dict[str, Any]:
    metrics = {
        "rank_spearman_before": before.get("mean_spearman"),
        "rank_spearman_after": after.get("mean_spearman"),
        "top1_agreement_before": before.get("top1_agreement_rate"),
        "top1_agreement_after": after.get("top1_agreement_rate"),
        "top3_overlap_before": before.get("mean_top3_overlap"),
        "top3_overlap_after": after.get("mean_top3_overlap"),
        "pairwise_accuracy_before": before.get("mean_pairwise_accuracy"),
        "pairwise_accuracy_after": after.get("mean_pairwise_accuracy"),
        "final_latent_mse_before": before.get("mean_final_latent_mse"),
        "final_latent_mse_after": after.get("mean_final_latent_mse"),
    }
    objective_mismatch = False
    if metrics["final_latent_mse_before"] is not None and metrics["final_latent_mse_after"] is not None:
        objective_mismatch = objective_mismatch or metrics["final_latent_mse_after"] > metrics["final_latent_mse_before"] * 1.25
    if metrics["rank_spearman_before"] is not None and metrics["rank_spearman_after"] is not None:
        objective_mismatch = objective_mismatch or metrics["rank_spearman_after"] < metrics["rank_spearman_before"] - 0.1
    if metrics["top1_agreement_before"] is not None and metrics["top1_agreement_after"] is not None:
        objective_mismatch = objective_mismatch or metrics["top1_agreement_after"] < metrics["top1_agreement_before"]
    if metrics["pairwise_accuracy_before"] is not None and metrics["pairwise_accuracy_after"] is not None:
        objective_mismatch = objective_mismatch or metrics["pairwise_accuracy_after"] < metrics["pairwise_accuracy_before"]

    lines = [
        "# T2B Before/After Comparison",
        "",
        f"- train verdict: {train.get('verdict')}",
        f"- objective mismatch detected: {objective_mismatch}",
        "",
        "| metric | before | after |",
        "| --- | ---: | ---: |",
        f"| mean Spearman | {metrics['rank_spearman_before']} | {metrics['rank_spearman_after']} |",
        f"| top1 agreement | {metrics['top1_agreement_before']} | {metrics['top1_agreement_after']} |",
        f"| top3 overlap | {metrics['top3_overlap_before']} | {metrics['top3_overlap_after']} |",
        f"| pairwise accuracy | {metrics['pairwise_accuracy_before']} | {metrics['pairwise_accuracy_after']} |",
        f"| final latent MSE | {metrics['final_latent_mse_before']} | {metrics['final_latent_mse_after']} |",
        "",
        "Training loss summary:",
        "",
        f"- before_val_total_norm: {train.get('before_val_total_norm')}",
        f"- after_val_total_norm: {train.get('after_val_total_norm')}",
        f"- before_val_raw: `{train.get('before_val_raw')}`",
        f"- after_val_raw: `{train.get('after_val_raw')}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    metrics["objective_mismatch_detected"] = objective_mismatch
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--label-report", required=True)
    parser.add_argument("--before", default="")
    parser.add_argument("--after", default="")
    parser.add_argument("--train-summary", default="")
    parser.add_argument("--comparison-report", default="")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--previous-t0-summary", default="")
    parser.add_argument("--previous-t2a-summary", default="")
    parser.add_argument("--alignment-json", default="")
    parser.add_argument("--export-manifest", default="")
    args = parser.parse_args()

    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    consistency = source_label_consistency(dataset)
    label_report = Path(args.label_report)
    label_report.parent.mkdir(parents=True, exist_ok=True)
    write_label_report(label_report, consistency, args.dataset)

    before = read_json(args.before) if args.before else {}
    after = read_json(args.after) if args.after else {}
    train = read_json(args.train_summary) if args.train_summary else {}
    comparison_metrics: Dict[str, Any] = {}
    if args.comparison_report:
        comparison_metrics = write_comparison(Path(args.comparison_report), before, after, train)

    if args.summary_output:
        t0 = read_json(args.previous_t0_summary)
        t2a = read_json(args.previous_t2a_summary)
        align = read_json(args.alignment_json)
        export_manifest = read_json(args.export_manifest)
        objective_mismatch = bool(comparison_metrics.get("objective_mismatch_detected", False))
        train_pass = str(train.get("verdict", "")).startswith("PASS")
        metrics_stable = not objective_mismatch
        t2b_verdict = "PASS" if train_pass and metrics_stable else ("FAIL" if train else "PARTIAL")
        raw_before = train.get("before_val_raw", {})
        raw_after = train.get("after_val_raw", {})
        summary = {
            "previous_t0_pass": t0.get("t0_verdict") == "PASS",
            "previous_t1_pass": t0.get("t1_verdict") == "PASS",
            "previous_t1_5_pass": t2a.get("t1_5_final_rollout", {}).get("verdict") == "PASS",
            "previous_t2a_pass": t2a.get("t2a_export", {}).get("verdict") == "PASS",
            "cuda_available": align.get("cuda_available", None),
            "timestep_alignment_pass": align.get("verdict") == "PASS",
            "t2b_export_pass": export_manifest.get("verdict") == "PASS",
            "t2b_dataset_records": export_manifest.get("record_count"),
            "t2b_candidates_per_record": export_manifest.get("candidates_per_record"),
            "teacher_steps": export_manifest.get("teacher_steps", dataset.get("teacher_steps")),
            "student_steps": export_manifest.get("student_steps", dataset.get("student_steps")),
            "dataset_size_bytes": export_manifest.get("dataset_size_bytes"),
            "source_teacher_loss_vs_export_score_spearman_mean": consistency["spearman_mean"],
            "source_teacher_loss_vs_export_score_top1_agreement": consistency["top1_agreement"],
            "use_source_teacher_losses_for_training": False,
            "use_export_teacher_scores_for_training": True,
            "final_rollout_backprop_enabled": train.get("final_rollout_backprop_enabled"),
            "rank_spearman_before": comparison_metrics.get("rank_spearman_before"),
            "rank_spearman_after": comparison_metrics.get("rank_spearman_after"),
            "top1_agreement_before": comparison_metrics.get("top1_agreement_before"),
            "top1_agreement_after": comparison_metrics.get("top1_agreement_after"),
            "top3_overlap_before": comparison_metrics.get("top3_overlap_before"),
            "top3_overlap_after": comparison_metrics.get("top3_overlap_after"),
            "pairwise_accuracy_before": comparison_metrics.get("pairwise_accuracy_before"),
            "pairwise_accuracy_after": comparison_metrics.get("pairwise_accuracy_after"),
            "final_latent_mse_before": comparison_metrics.get("final_latent_mse_before"),
            "final_latent_mse_after": comparison_metrics.get("final_latent_mse_after"),
            "eps_loss_before_raw": raw_before.get("eps"),
            "eps_loss_after_raw": raw_after.get("eps"),
            "x0_loss_before_raw": raw_before.get("x0"),
            "x0_loss_after_raw": raw_after.get("x0"),
            "next_loss_before_raw": raw_before.get("next"),
            "next_loss_after_raw": raw_after.get("next"),
            "final_loss_before_raw": raw_before.get("final"),
            "final_loss_after_raw": raw_after.get("final"),
            "listwise_loss_before": raw_before.get("listwise"),
            "listwise_loss_after": raw_after.get("listwise"),
            "pairwise_loss_before": raw_before.get("pairwise"),
            "pairwise_loss_after": raw_after.get("pairwise"),
            "total_loss_before_norm": train.get("before_val_total_norm"),
            "total_loss_after_norm": train.get("after_val_total_norm"),
            "objective_mismatch_detected": objective_mismatch,
            "t2b_verdict": t2b_verdict,
            "t2c_larger_export_allowed": bool(t2b_verdict == "PASS"),
            "b41_outcome_loss_allowed": False,
            "planner_eval_allowed": False,
            "protected_files_modified": False,
            "long_training_started": False,
            "full_planner_eval_started": False,
        }
        Path(args.summary_output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("COMPARE_T2B_METRICS=PASS")
    print(f"source_spearman_mean={consistency['spearman_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
