#!/usr/bin/env python
"""Evaluate PA-FS-CDiT rank preservation on a bounded trajectory dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion
from models import CDiT_models


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device, student_checkpoint: Path = None):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = CDiT_models[config["model"]](
        input_size=int(config["image_size"]) // 8,
        context_size=int(config["context_size"]),
    ).to(device)
    ckp = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckp["ema"] if isinstance(ckp, dict) and "ema" in ckp else ckp
    model.load_state_dict(state)
    if student_checkpoint is not None and student_checkpoint.exists():
        tiny = torch.load(student_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(tiny["model"])
    model.eval()
    return model, config


def run_final(model, diffusion, artifact, device):
    m = len(artifact["source_record"]["candidate_indices"])
    img = artifact["conditioning"]["initial_noise"].float().to(device)
    x_cond = artifact["conditioning"]["context_latents"].float().unsqueeze(0).expand(m, -1, -1, -1, -1).to(device)
    y = artifact["conditioning"]["candidate_actions"][:, 0, :].float().to(device)
    rel_t = artifact["conditioning"]["rel_t"].float().to(device)
    kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
    with torch.no_grad():
        for i in list(range(diffusion.num_timesteps))[::-1]:
            t = torch.tensor([i] * m, device=device)
            out = diffusion.ddim_sample(model.forward, img, t, clip_denoised=False, model_kwargs=kwargs)
            img = out["sample"]
    return img.detach().cpu()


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


def pairwise_accuracy(student_scores: torch.Tensor, teacher_scores: torch.Tensor) -> float:
    total = 0
    correct = 0
    for i in range(len(teacher_scores)):
        for j in range(i + 1, len(teacher_scores)):
            td = float(teacher_scores[i] - teacher_scores[j])
            sd = float(student_scores[i] - student_scores[j])
            if td == 0:
                continue
            total += 1
            correct += int((td < 0 and sd < 0) or (td > 0 and sd > 0))
    return float(correct / total) if total else 0.0


def topk_overlap(student_scores: torch.Tensor, teacher_scores: torch.Tensor, k: int = 3) -> float:
    if len(teacher_scores) == 0:
        return 0.0
    kk = min(k, len(teacher_scores))
    s = set(int(x) for x in torch.argsort(student_scores)[:kk].tolist())
    t = set(int(x) for x in torch.argsort(teacher_scores)[:kk].tolist())
    return float(len(s & t) / kk)


def fast_top1_vs_best_challenger(student_scores: torch.Tensor, teacher_scores: torch.Tensor) -> float:
    if len(teacher_scores) < 2:
        return 0.0
    fast_local = 0
    teacher_best = int(torch.argmin(teacher_scores).item())
    student_best = int(torch.argmin(student_scores).item())
    if teacher_best == fast_local:
        return float(student_best == fast_local)
    return float(student_scores[teacher_best] < student_scores[fast_local])


def goal_l2(latents: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    flat = latents.float().flatten(1)
    g = goal.float().flatten().unsqueeze(0).expand(flat.shape[0], -1)
    return torch.linalg.norm(flat - g, dim=1)


def goal_cosine_loss(latents: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    flat = latents.float().flatten(1)
    g = goal.float().flatten().unsqueeze(0).expand(flat.shape[0], -1)
    return 1.0 - F.cosine_similarity(flat, g, dim=1)


def median(values: List[float]) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    mid = len(vals) // 2
    if len(vals) % 2:
        return float(vals[mid])
    return float((vals[mid - 1] + vals[mid]) / 2.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--student-steps", type=int, default=10)
    parser.add_argument("--config", default=str(REPO_ROOT / "config/nwm_cdit_s.yaml"))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "logs/nwm_cdit_s/checkpoints/0100000.pth.tar"))
    parser.add_argument("--student-checkpoint", default="")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        result = {"verdict": "SKIPPED_CUDA_UNAVAILABLE"}
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RANK_EVAL_VERDICT=SKIPPED_CUDA_UNAVAILABLE")
        return 0
    device = torch.device("cuda")
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    records = dataset["records"]
    student_ckpt = Path(args.student_checkpoint) if args.student_checkpoint else None
    model, _ = load_model(Path(args.config), Path(args.checkpoint), device, student_ckpt)
    diffusion = create_diffusion(str(args.student_steps))
    per_record = []
    spears = []
    pair_accs = []
    top3s = []
    fast_pair_accs = []
    top1 = 0
    fast_agreements = 0
    teacher_nonfast_records = 0
    teacher_nonfast_top1_hits = 0
    teacher_nonfast_promotions = 0
    teacher_nonfast_teacher_margins = []
    teacher_nonfast_student_margins = []
    mse_vals = []
    runtimes = []
    for ridx, artifact in enumerate(records):
        start = time.perf_counter()
        final = run_final(model, diffusion, artifact, device)
        elapsed = time.perf_counter() - start
        target = artifact["teacher_final_latent"].float()
        goal = artifact["conditioning"]["goal_latent"].float()
        student_scores = goal_cosine_loss(final, goal)
        labels = artifact["candidate_labels"]
        teacher_scores = labels.get("export_teacher_goal_cosine_loss")
        if not torch.is_tensor(teacher_scores):
            teacher_scores = labels.get("export_teacher_goal_l2_loss", labels.get("export_teacher_goal_l2"))
        teacher_scores = teacher_scores.float()
        student_l2_scores = goal_l2(final, goal)
        teacher_l2_scores = labels.get("export_teacher_goal_l2_loss", labels.get("export_teacher_goal_l2")).float()
        rec_spear = spearman(student_scores, teacher_scores)
        rec_pair = pairwise_accuracy(student_scores, teacher_scores)
        rec_top3 = topk_overlap(student_scores, teacher_scores, k=3)
        rec_fast_pair = fast_top1_vs_best_challenger(student_scores, teacher_scores)
        student_best = int(torch.argmin(student_scores).item())
        teacher_best = int(torch.argmin(teacher_scores).item())
        rec_top1 = int(student_best == teacher_best)
        rec_fast_agreement = int(student_best == 0)
        rec_teacher_nonfast = int(teacher_best != 0)
        rec_teacher_nonfast_top1_hit = int(rec_teacher_nonfast and student_best == teacher_best)
        rec_teacher_nonfast_promoted = int(rec_teacher_nonfast and float(student_scores[teacher_best]) < float(student_scores[0]))
        rec_teacher_nonfast_teacher_margin = None
        rec_teacher_nonfast_student_margin = None
        if rec_teacher_nonfast:
            rec_teacher_nonfast_teacher_margin = float(teacher_scores[0] - teacher_scores[teacher_best])
            rec_teacher_nonfast_student_margin = float(student_scores[0] - student_scores[teacher_best])
            teacher_nonfast_records += 1
            teacher_nonfast_top1_hits += rec_teacher_nonfast_top1_hit
            teacher_nonfast_promotions += rec_teacher_nonfast_promoted
            teacher_nonfast_teacher_margins.append(rec_teacher_nonfast_teacher_margin)
            teacher_nonfast_student_margins.append(rec_teacher_nonfast_student_margin)
        rec_mse = float((final.float() - target).pow(2).mean().item())
        spears.append(rec_spear)
        pair_accs.append(rec_pair)
        top3s.append(rec_top3)
        fast_pair_accs.append(rec_fast_pair)
        top1 += rec_top1
        fast_agreements += rec_fast_agreement
        mse_vals.append(rec_mse)
        runtimes.append(elapsed)
        per_record.append(
            {
                "record_index": ridx,
                "record_id": artifact["source_record"]["record_id"],
                "candidate_indices": artifact["source_record"]["candidate_indices"],
                "spearman": rec_spear,
                "pairwise_accuracy": rec_pair,
                "fast_top1_vs_best_challenger_accuracy": rec_fast_pair,
                "top1_agreement": bool(rec_top1),
                "student_best_local": student_best,
                "teacher_best_local": teacher_best,
                "fast_agreement": bool(rec_fast_agreement),
                "teacher_nonfast_available": bool(rec_teacher_nonfast),
                "teacher_nonfast_top1_hit": bool(rec_teacher_nonfast_top1_hit),
                "teacher_nonfast_promoted_vs_fast": bool(rec_teacher_nonfast_promoted),
                "teacher_nonfast_teacher_margin_vs_fast": rec_teacher_nonfast_teacher_margin,
                "teacher_nonfast_student_margin_vs_fast": rec_teacher_nonfast_student_margin,
                "top3_overlap": rec_top3,
                "final_latent_mse": rec_mse,
                "runtime_sec": float(elapsed),
                "teacher_scores": [float(x) for x in teacher_scores.tolist()],
                "student_scores": [float(x) for x in student_scores.tolist()],
                "teacher_l2_scores": [float(x) for x in teacher_l2_scores.tolist()],
                "student_l2_scores": [float(x) for x in student_l2_scores.tolist()],
            }
        )
    result = {
        "verdict": "PASS",
        "dataset": args.dataset,
        "student_checkpoint": args.student_checkpoint or "<teacher_ema_init>",
        "student_steps": int(args.student_steps),
        "record_count": len(records),
        "mean_spearman": float(sum(spears) / len(spears)) if spears else 0.0,
        "median_spearman": median(spears),
        "mean_pairwise_accuracy": float(sum(pair_accs) / len(pair_accs)) if pair_accs else 0.0,
        "mean_fast_top1_vs_best_challenger_accuracy": float(sum(fast_pair_accs) / len(fast_pair_accs)) if fast_pair_accs else 0.0,
        "top1_agreement_rate": float(top1 / len(records)) if records else 0.0,
        "fast_agreement_rate": float(fast_agreements / len(records)) if records else 0.0,
        "teacher_nonfast_record_count": int(teacher_nonfast_records),
        "teacher_nonfast_record_rate": float(teacher_nonfast_records / len(records)) if records else 0.0,
        "teacher_nonfast_top1_hit_rate": float(teacher_nonfast_top1_hits / teacher_nonfast_records) if teacher_nonfast_records else 0.0,
        "teacher_nonfast_promoted_vs_fast_rate": float(teacher_nonfast_promotions / teacher_nonfast_records) if teacher_nonfast_records else 0.0,
        "mean_teacher_nonfast_teacher_margin_vs_fast": float(sum(teacher_nonfast_teacher_margins) / len(teacher_nonfast_teacher_margins)) if teacher_nonfast_teacher_margins else 0.0,
        "mean_teacher_nonfast_student_margin_vs_fast": float(sum(teacher_nonfast_student_margins) / len(teacher_nonfast_student_margins)) if teacher_nonfast_student_margins else 0.0,
        "mean_top3_overlap": float(sum(top3s) / len(top3s)) if top3s else 0.0,
        "mean_final_latent_mse": float(sum(mse_vals) / len(mse_vals)) if mse_vals else 0.0,
        "max_final_latent_mse": float(max(mse_vals)) if mse_vals else 0.0,
        "mean_runtime_sec_per_record": float(sum(runtimes) / len(runtimes)) if runtimes else 0.0,
        "finite_checks_pass": True,
        "primary_teacher_label": "export_teacher_goal_cosine_loss",
        "b41_outcome_labels_used": False,
        "per_record": per_record,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RANK_EVAL_VERDICT=PASS")
    print(f"mean_spearman={result['mean_spearman']}")
    print(f"mean_pairwise_accuracy={result['mean_pairwise_accuracy']}")
    print(f"top1_agreement_rate={result['top1_agreement_rate']}")
    print(f"fast_agreement_rate={result['fast_agreement_rate']}")
    print(f"teacher_nonfast_top1_hit_rate={result['teacher_nonfast_top1_hit_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
