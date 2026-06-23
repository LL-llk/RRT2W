#!/usr/bin/env python
"""Rank-aware bounded PA-FS-CDiT training smoke with final-rollout loss."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion
from models import CDiT_models


def load_student(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = CDiT_models[config["model"]](
        input_size=int(config["image_size"]) // 8,
        context_size=int(config["context_size"]),
    ).to(device)
    ckp = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckp, dict) and "model" in ckp:
        state = ckp["model"]
    elif isinstance(ckp, dict) and "ema" in ckp:
        state = ckp["ema"]
    else:
        state = ckp
    model.load_state_dict(state)
    return model, config


def split_eps(out: torch.Tensor, channels: int) -> torch.Tensor:
    if out.shape[1] == channels * 2:
        eps, _ = torch.split(out, channels, dim=1)
        return eps
    return out


def goal_cosine_loss(latents: torch.Tensor, goal_latent: torch.Tensor) -> torch.Tensor:
    flat = latents.float().flatten(1)
    goal = goal_latent.float().flatten().unsqueeze(0).expand(flat.shape[0], -1)
    return 1.0 - F.cosine_similarity(flat, goal, dim=1)


def rankdata(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(len(values), dtype=torch.float32)
    return ranks


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    if len(a) < 2:
        return 0.0
    ra = rankdata(a.detach().cpu().float())
    rb = rankdata(b.detach().cpu().float())
    va = ra - ra.mean()
    vb = rb - rb.mean()
    denom = torch.linalg.norm(va) * torch.linalg.norm(vb)
    if float(denom.item()) == 0.0:
        return 0.0
    return float(torch.dot(va, vb).item() / denom.item())


def build_alignment(student_diffusion, trajectory: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    teacher_originals = [int(step["t_original"]) for step in trajectory]
    rows = []
    for student_t_respaced in list(range(student_diffusion.num_timesteps))[::-1]:
        student_t_original = int(student_diffusion.timestep_map[student_t_respaced])
        best_idx = min(range(len(teacher_originals)), key=lambda idx: abs(teacher_originals[idx] - student_t_original))
        rows.append(
            {
                "student_t_respaced": int(student_t_respaced),
                "student_t_original": int(student_t_original),
                "teacher_step_index": int(best_idx),
                "teacher_t_original": int(teacher_originals[best_idx]),
                "abs_difference": int(abs(teacher_originals[best_idx] - student_t_original)),
            }
        )
    return rows


def conditioning(artifact: Dict[str, Any], device: torch.device, indices: torch.Tensor | None = None):
    actions = artifact["conditioning"]["candidate_actions"]
    noise = artifact["conditioning"]["initial_noise"]
    final = artifact["teacher_final_latent"]
    if indices is not None:
        actions = actions[indices]
        noise = noise[indices]
        final = final[indices]
    m = int(actions.shape[0])
    y = actions[:, 0, :].float().to(device)
    x_cond = artifact["conditioning"]["context_latents"].float().unsqueeze(0).expand(m, -1, -1, -1, -1).to(device)
    rel_t = artifact["conditioning"]["rel_t"].float()
    if indices is not None:
        rel_t = rel_t[indices]
    rel_t = rel_t.to(device)
    return y, x_cond, rel_t, noise.float().to(device), final.float().to(device)


def run_final(model, diffusion, artifact: Dict[str, Any], device: torch.device, indices: torch.Tensor | None = None):
    y, x_cond, rel_t, img, _ = conditioning(artifact, device, indices)
    kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
    for i in list(range(diffusion.num_timesteps))[::-1]:
        t = torch.tensor([i] * img.shape[0], device=device)
        out = diffusion.ddim_sample(model.forward, img, t, clip_denoised=False, model_kwargs=kwargs)
        img = out["sample"]
    return img


def aligned_step_losses(model, diffusion, artifact: Dict[str, Any], align_row: Dict[str, int], device: torch.device, indices: torch.Tensor | None = None):
    step = artifact["trajectory"][align_row["teacher_step_index"]]
    x_t = step["x_t"].float()
    teacher_eps = step["teacher_eps"].float()
    teacher_x0 = step["teacher_pred_x0"].float()
    teacher_next = step["x_next"].float()
    if indices is not None:
        x_t = x_t[indices]
        teacher_eps = teacher_eps[indices]
        teacher_x0 = teacher_x0[indices]
        teacher_next = teacher_next[indices]
    x_t = x_t.to(device)
    teacher_eps = teacher_eps.to(device)
    teacher_x0 = teacher_x0.to(device)
    teacher_next = teacher_next.to(device)
    y, x_cond, rel_t, _, _ = conditioning(artifact, device, indices)
    t_respaced = torch.tensor([align_row["student_t_respaced"]] * x_t.shape[0], device=device)
    t_original = torch.tensor([align_row["student_t_original"]] * x_t.shape[0], device=device)
    kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
    direct_out = model(x_t, t_original, **kwargs)
    eps = split_eps(direct_out, x_t.shape[1])
    student_x0 = diffusion._predict_xstart_from_eps(x_t, t_respaced, eps)
    next_out = diffusion.ddim_sample(model.forward, x_t, t_respaced, clip_denoised=False, model_kwargs=kwargs)
    return {
        "eps": F.mse_loss(eps.float(), teacher_eps.float()),
        "x0": F.mse_loss(student_x0.float(), teacher_x0.float()),
        "next": F.mse_loss(next_out["sample"].float(), teacher_next.float()),
    }


def listwise_loss(student_scores: torch.Tensor, teacher_scores: torch.Tensor, tau: float) -> torch.Tensor:
    target = torch.softmax(-teacher_scores.float() / tau, dim=0).detach()
    pred_log = torch.log_softmax(-student_scores.float() / tau, dim=0)
    return -(target * pred_log).sum()


def pairwise_margin_loss(student_scores: torch.Tensor, teacher_scores: torch.Tensor, margin: float = 0.01) -> torch.Tensor:
    losses = []
    n = len(teacher_scores)
    for i in range(n):
        for j in range(i + 1, n):
            if float(teacher_scores[i]) == float(teacher_scores[j]):
                continue
            better, worse = (i, j) if teacher_scores[i] < teacher_scores[j] else (j, i)
            losses.append(F.relu(torch.tensor(margin, device=student_scores.device) + student_scores[better] - student_scores[worse]))
    if not losses:
        return torch.zeros((), device=student_scores.device)
    return torch.stack(losses).mean()


def action_geometry(candidate_actions: torch.Tensor) -> Dict[str, torch.Tensor]:
    actions = candidate_actions.detach().float()
    xy_norm = torch.linalg.norm(actions[..., :2], dim=-1)
    yaw = actions[..., 2] if actions.shape[-1] > 2 else actions.new_zeros(actions.shape[:-1])
    if yaw.shape[1] > 1:
        yaw_diff = torch.remainder(yaw[:, 1:] - yaw[:, :-1] + math.pi, 2 * math.pi) - math.pi
        yaw_smooth = yaw_diff.abs().mean(dim=1)
    else:
        yaw_smooth = yaw.new_zeros(yaw.shape[0])
    return {
        "yaw_abs_max": yaw.abs().amax(dim=1),
        "yaw_abs_mean": yaw.abs().mean(dim=1),
        "yaw_smooth": yaw_smooth,
        "xy_norm_mean": xy_norm.mean(dim=1),
        "xy_norm_max": xy_norm.amax(dim=1),
    }


def hard_negative_reference_scores(
    artifact: Dict[str, Any],
    indices: torch.Tensor | None,
    args,
) -> torch.Tensor:
    labels = artifact.get("candidate_labels", {})
    source = str(args.hard_negative_score_source)
    if source == "teacher_goal":
        scores = labels.get("export_teacher_goal_cosine_loss")
    elif source == "fast_loss":
        scores = labels.get("fast_losses")
    elif source == "planner_rerank_loss":
        scores = labels.get("planner_rerank_losses")
    else:
        raise ValueError(f"unsupported hard_negative_score_source={source}")
    if not torch.is_tensor(scores):
        raise ValueError(f"candidate_labels missing tensor for hard_negative_score_source={source}")
    scores = scores.float()
    if indices is not None:
        scores = scores[indices.cpu()]
    return scores


def hard_negative_loss(
    student_scores: torch.Tensor,
    reference_scores: torch.Tensor,
    candidate_actions: torch.Tensor,
    args,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    zero = torch.zeros((), device=student_scores.device)
    n = int(student_scores.numel())
    debug = {
        "hard_negative_count": 0,
        "hard_negative_fraction": 0.0,
        "score_source": str(args.hard_negative_score_source),
        "mode": str(args.hard_negative_mode),
        "reference_regret_norm_threshold": float(args.hard_negative_teacher_regret_norm_threshold),
        "yaw_abs_margin": float(args.hard_negative_yaw_abs_margin),
        "yaw_smooth_margin": float(args.hard_negative_yaw_smooth_margin),
        "action_norm_margin": float(args.hard_negative_action_norm_margin),
        "action_norm_ratio": float(args.hard_negative_action_norm_ratio),
        "selected_local": None,
        "selected_reject_reason": None,
    }
    if n < 2 or float(args.hard_negative_weight) <= 0:
        return zero, debug

    reference = reference_scores.detach().float().to(student_scores.device)
    reference_regret = reference - reference[0]
    reference_scale = reference.std(unbiased=False).clamp_min(1e-6)
    reference_regret_norm = reference_regret / reference_scale

    geom = action_geometry(candidate_actions.to(student_scores.device))
    checks = [
        ("yaw_abs_max", float(args.hard_negative_yaw_abs_margin), None),
        ("yaw_abs_mean", float(args.hard_negative_yaw_abs_margin), None),
        ("yaw_smooth", float(args.hard_negative_yaw_smooth_margin), None),
        ("xy_norm_mean", float(args.hard_negative_action_norm_margin), float(args.hard_negative_action_norm_ratio)),
        ("xy_norm_max", float(args.hard_negative_action_norm_margin), float(args.hard_negative_action_norm_ratio)),
    ]

    def geometry_reject_mask() -> torch.Tensor:
        reject = torch.zeros(n, dtype=torch.bool, device=student_scores.device)
        for key, margin, ratio in checks:
            if not math.isfinite(margin):
                continue
            values = geom[key]
            limit = values[0] + values.new_tensor(margin)
            if ratio is not None and math.isfinite(ratio) and ratio > 0:
                limit = torch.maximum(limit, values[0] * ratio + values.new_tensor(margin))
            reject |= values > limit
        return reject

    mode = str(args.hard_negative_mode)
    hard = torch.zeros(n, dtype=torch.bool, device=student_scores.device)
    if mode == "dense":
        if math.isfinite(float(args.hard_negative_teacher_regret_threshold)):
            hard |= reference_regret > float(args.hard_negative_teacher_regret_threshold)
        if math.isfinite(float(args.hard_negative_teacher_regret_norm_threshold)):
            hard |= reference_regret_norm > float(args.hard_negative_teacher_regret_norm_threshold)
        hard |= geometry_reject_mask()
    elif mode == "selected_gate":
        selected = int(torch.argmin(student_scores.detach()).cpu().item())
        debug["selected_local"] = selected
        if selected != 0:
            reject_reasons = []
            if (
                math.isfinite(float(args.hard_negative_teacher_regret_threshold))
                and float(reference_regret[selected].detach().cpu()) > float(args.hard_negative_teacher_regret_threshold)
            ):
                reject_reasons.append("reference_regret")
            if (
                math.isfinite(float(args.hard_negative_teacher_regret_norm_threshold))
                and float(reference_regret_norm[selected].detach().cpu()) > float(args.hard_negative_teacher_regret_norm_threshold)
            ):
                reject_reasons.append("reference_regret_norm")
            geom_reject = geometry_reject_mask()
            if bool(geom_reject[selected].detach().cpu().item()):
                reject_reasons.append("geometry")
            if reject_reasons:
                hard[selected] = True
                debug["selected_reject_reason"] = "+".join(reject_reasons)
    else:
        raise ValueError(f"unsupported hard_negative_mode={mode}")

    hard[0] = False
    count = int(hard.sum().detach().cpu().item())
    debug["hard_negative_count"] = count
    debug["hard_negative_fraction"] = float(count / max(1, n - 1))
    if count == 0:
        return zero, debug

    # Lower score is better. Hard negatives should stay worse than the fast-top1 anchor.
    margin = student_scores.new_tensor(float(args.hard_negative_margin))
    losses = F.relu(margin - (student_scores[hard] - student_scores[0]))
    return losses.mean(), debug


def gate_label_loss(student_scores: torch.Tensor, gate_label: Dict[str, Any] | None, args) -> tuple[torch.Tensor, Dict[str, Any]]:
    zero = torch.zeros((), device=student_scores.device)
    debug = {
        "gate_hard_count": 0,
        "gate_safe_count": 0,
        "gate_selected_local": None,
        "gate_reject_reason": None,
    }
    if not gate_label or float(args.gate_label_weight) <= 0:
        return zero, debug
    hard = [int(x) for x in gate_label.get("hard_local_indices", []) if 0 <= int(x) < int(student_scores.numel())]
    safe = [int(x) for x in gate_label.get("safe_local_indices", []) if 0 <= int(x) < int(student_scores.numel())]
    hard = sorted(set(x for x in hard if x != 0))
    safe = sorted(set(safe))
    debug["gate_hard_count"] = len(hard)
    debug["gate_safe_count"] = len(safe)
    debug["gate_selected_local"] = gate_label.get("selected_local")
    debug["gate_reject_reason"] = gate_label.get("reject_reason")
    margin = student_scores.new_tensor(float(args.gate_label_margin))
    losses = []
    if hard:
        # Lower score is better. Gate-labeled hard negatives should stay worse
        # than the fast-top1 anchor. This uses same-source labels mined before
        # training, avoiding eval-runtime leakage.
        hard_t = torch.tensor(hard, dtype=torch.long, device=student_scores.device)
        losses.append(F.relu(margin - (student_scores[hard_t] - student_scores[0])).mean())
    if safe:
        # Safe teacher-nonfast positives teach when a non-fast-top1 candidate is reliable:
        # if planner replay says a non-fast teacher choice is safe, explicitly
        # teach the student to score it ahead of the fast-top1 anchor. This is
        # still a training-only label and is not used by the planner at runtime.
        safe_t = torch.tensor(sorted(set(x for x in safe if x != 0)), dtype=torch.long, device=student_scores.device)
        if int(safe_t.numel()) > 0:
            losses.append(F.relu(margin + student_scores[safe_t] - student_scores[0]).mean())
    if not losses:
        return zero, debug
    return torch.stack(losses).mean(), debug


def teacher_nonfast_positive_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    args,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    zero = torch.zeros((), device=student_scores.device)
    debug = {
        "teacher_best_local": None,
        "teacher_nonfast_positive": 0,
        "teacher_nonfast_promoted": 0,
    }
    if float(args.teacher_nonfast_positive_weight) <= 0 or int(student_scores.numel()) < 2:
        return zero, debug
    teacher_best = int(torch.argmin(teacher_scores.detach()).cpu().item())
    debug["teacher_best_local"] = teacher_best
    if teacher_best == 0:
        return zero, debug
    debug["teacher_nonfast_positive"] = 1
    debug["teacher_nonfast_promoted"] = int(float(student_scores[teacher_best].detach().cpu()) < float(student_scores[0].detach().cpu()))
    margin = student_scores.new_tensor(float(args.teacher_nonfast_positive_margin))
    # Lower score is better. If the teacher's best candidate is not the fast
    # anchor, explicitly teach the student to rank it ahead of the anchor.
    return F.relu(margin + student_scores[teacher_best] - student_scores[0]), debug


def record_losses(model, diffusion, artifact: Dict[str, Any], alignment: List[Dict[str, int]], device: torch.device, tau: float, args=None, indices: torch.Tensor | None = None):
    step_vals = {"eps": [], "x0": [], "next": []}
    for row in alignment:
        vals = aligned_step_losses(model, diffusion, artifact, row, device, indices)
        for key in step_vals:
            step_vals[key].append(vals[key])
    eps = torch.stack(step_vals["eps"]).mean()
    x0 = torch.stack(step_vals["x0"]).mean()
    nxt = torch.stack(step_vals["next"]).mean()
    final = run_final(model, diffusion, artifact, device, indices)
    _, _, _, _, target_final = conditioning(artifact, device, indices)
    goal = artifact["conditioning"]["goal_latent"].float().to(device)
    student_scores = goal_cosine_loss(final, goal)
    teacher_scores = artifact["candidate_labels"]["export_teacher_goal_cosine_loss"].float()
    if indices is not None:
        teacher_scores = teacher_scores[indices.cpu()]
    teacher_scores = teacher_scores.to(device)
    final_loss = F.mse_loss(final.float(), target_final.float())
    lw = listwise_loss(student_scores, teacher_scores, tau)
    pw = pairwise_margin_loss(student_scores, teacher_scores)
    candidate_actions = artifact["conditioning"]["candidate_actions"]
    if indices is not None:
        candidate_actions = candidate_actions[indices.cpu()]
    hn = torch.zeros((), device=device)
    hn_debug = {"hard_negative_count": 0, "hard_negative_fraction": 0.0}
    if args is not None and float(args.hard_negative_weight) > 0:
        reference_scores = hard_negative_reference_scores(artifact, indices, args).to(device)
        hn, hn_debug = hard_negative_loss(student_scores, reference_scores, candidate_actions.float().to(device), args)
    gate = torch.zeros((), device=device)
    gate_debug = {"gate_hard_count": 0, "gate_safe_count": 0}
    if args is not None and float(args.gate_label_weight) > 0:
        gate_label = artifact.get("_gate_label")
        if gate_label is not None and indices is not None:
            old_to_new = {int(old): new for new, old in enumerate(indices.cpu().tolist())}
            gate_label = dict(gate_label)
            gate_label["hard_local_indices"] = [old_to_new[int(x)] for x in gate_label.get("hard_local_indices", []) if int(x) in old_to_new]
            gate_label["safe_local_indices"] = [old_to_new[int(x)] for x in gate_label.get("safe_local_indices", []) if int(x) in old_to_new]
            if gate_label.get("selected_local") is not None and int(gate_label["selected_local"]) in old_to_new:
                gate_label["selected_local"] = old_to_new[int(gate_label["selected_local"])]
        gate, gate_debug = gate_label_loss(student_scores, gate_label, args)
    nonfast = torch.zeros((), device=device)
    nonfast_debug = {"teacher_nonfast_positive": 0, "teacher_nonfast_promoted": 0}
    if args is not None and float(args.teacher_nonfast_positive_weight) > 0:
        nonfast, nonfast_debug = teacher_nonfast_positive_loss(student_scores, teacher_scores, args)
    return {
        "eps": eps,
        "x0": x0,
        "next": nxt,
        "final": final_loss,
        "listwise": lw,
        "pairwise": pw,
        "hard_negative": hn,
        "hard_negative_count": hn_debug["hard_negative_count"],
        "hard_negative_fraction": hn_debug["hard_negative_fraction"],
        "gate_label": gate,
        "gate_hard_count": gate_debug["gate_hard_count"],
        "gate_safe_count": gate_debug["gate_safe_count"],
        "teacher_nonfast_positive": nonfast,
        "teacher_nonfast_positive_count": nonfast_debug["teacher_nonfast_positive"],
        "teacher_nonfast_promoted": nonfast_debug["teacher_nonfast_promoted"],
        "spearman": spearman(student_scores, teacher_scores),
    }


def average_losses(model, diffusion, records: List[Dict[str, Any]], alignment: List[Dict[str, int]], device: torch.device, tau: float, args=None):
    acc: Dict[str, List[float]] = {k: [] for k in ["eps", "x0", "next", "final", "listwise", "pairwise", "hard_negative", "hard_negative_count", "hard_negative_fraction", "gate_label", "gate_hard_count", "gate_safe_count", "teacher_nonfast_positive", "teacher_nonfast_positive_count", "teacher_nonfast_promoted", "spearman"]}
    model.eval()
    with torch.no_grad():
        for artifact in records:
            vals = record_losses(model, diffusion, artifact, alignment, device, tau, args=args)
            for key in acc:
                val = vals[key]
                acc[key].append(float(val.item()) if torch.is_tensor(val) else float(val))
    return {key: float(sum(vals) / len(vals)) if vals else 0.0 for key, vals in acc.items()}


def split_group_value(artifact: Dict[str, Any], idx: int, key: str) -> str:
    source = artifact.get("source_record", {})
    if key == "eval_index":
        return str(source.get("eval_index", idx))
    if key == "seed_eval":
        return f"{source.get('seed', 'none')}:{source.get('eval_index', idx)}"
    if key == "record_id":
        return str(source.get("record_id", idx))
    raise ValueError(f"Unsupported split group key: {key}")


def split_records(records: List[Dict[str, Any]], args) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    if args.split_mode == "manifest":
        if not args.split_manifest:
            raise ValueError("--split-manifest is required when --split-mode manifest")
        manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
        rows = {int(row["record_index"]): row for row in manifest.get("records", [])}
        train_indices = sorted(idx for idx, row in rows.items() if row.get("split") == "train_mining")
        val_indices = sorted(idx for idx, row in rows.items() if row.get("split") == "val")
        if not train_indices or not val_indices:
            raise ValueError("manifest split must contain train_mining and val records")
        for idx, artifact in enumerate(records):
            row = rows.get(idx)
            if row:
                artifact["_gate_label"] = row
        return [records[i] for i in train_indices], [records[i] for i in val_indices], {
            "split_mode": args.split_mode,
            "split_manifest": str(args.split_manifest),
            "train_record_indices": train_indices,
            "val_record_indices": val_indices,
            "blind_record_indices": sorted(idx for idx, row in rows.items() if row.get("split") == "blind_test"),
            "group_count": len(set(row.get("group_id") for row in rows.values())),
        }
    if args.split_mode == "sequential":
        split_at = max(1, int(math.ceil(len(records) * (1.0 - float(args.val_fraction)))))
        train_records = records[:split_at]
        val_records = records[split_at:] or records[-1:]
        return train_records, val_records, {
            "split_mode": args.split_mode,
            "train_record_indices": list(range(split_at)),
            "val_record_indices": list(range(split_at, len(records))) or [len(records) - 1],
            "val_fraction": float(args.val_fraction),
        }
    if args.split_mode != "group_hash":
        raise ValueError(f"Unsupported split mode: {args.split_mode}")

    groups: Dict[str, List[int]] = {}
    for idx, artifact in enumerate(records):
        groups.setdefault(split_group_value(artifact, idx, args.split_group_key), []).append(idx)
    group_names = sorted(groups)
    rng = random.Random(int(args.split_seed))
    rng.shuffle(group_names)
    val_group_count = max(1, int(round(len(group_names) * float(args.val_fraction))))
    val_group_count = min(val_group_count, max(1, len(group_names) - 1)) if len(group_names) > 1 else 1
    val_groups = set(group_names[:val_group_count])
    train_indices = [idx for group in group_names if group not in val_groups for idx in groups[group]]
    val_indices = [idx for group in group_names if group in val_groups for idx in groups[group]]
    if not train_indices:
        train_indices = [idx for idx in range(len(records)) if idx not in set(val_indices)] or [0]
    if not val_indices:
        val_indices = [len(records) - 1]
    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)
    return [records[i] for i in train_indices], [records[i] for i in val_indices], {
        "split_mode": args.split_mode,
        "split_group_key": args.split_group_key,
        "split_seed": int(args.split_seed),
        "val_fraction": float(args.val_fraction),
        "group_count": len(groups),
        "val_group_count": len(val_groups),
        "train_record_indices": train_indices,
        "val_record_indices": val_indices,
        "val_groups_preview": sorted(val_groups)[:20],
    }


def total_norm(vals: Dict[str, float], scales: Dict[str, float], hard_negative_weight: float = 0.0, gate_label_weight: float = 0.0, teacher_nonfast_positive_weight: float = 0.0) -> float:
    return (
        vals["eps"] / scales["eps"]
        + 0.5 * vals["x0"] / scales["x0"]
        + 0.25 * vals["next"] / scales["next"]
        + 0.10 * vals["final"] / scales["final"]
        + 0.10 * vals["listwise"]
        + 0.05 * vals["pairwise"]
        + float(hard_negative_weight) * vals.get("hard_negative", 0.0)
        + float(gate_label_weight) * vals.get("gate_label", 0.0)
        + float(teacher_nonfast_positive_weight) * vals.get("teacher_nonfast_positive", 0.0)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--max-train-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--train-candidate-count", type=int, default=8)
    parser.add_argument("--split-mode", choices=["sequential", "group_hash", "manifest"], default="sequential")
    parser.add_argument("--split-group-key", choices=["eval_index", "seed_eval", "record_id"], default="eval_index")
    parser.add_argument("--split-manifest", default="")
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--eps-scale-floor", type=float, default=1e-3)
    parser.add_argument("--x0-scale-floor", type=float, default=1.0)
    parser.add_argument("--next-scale-floor", type=float, default=1e-2)
    parser.add_argument("--final-scale-floor", type=float, default=1e-2)
    parser.add_argument("--hard-negative-weight", type=float, default=0.0)
    parser.add_argument("--hard-negative-mode", choices=["dense", "selected_gate"], default="dense")
    parser.add_argument(
        "--hard-negative-score-source",
        choices=["teacher_goal", "fast_loss", "planner_rerank_loss"],
        default="teacher_goal",
    )
    parser.add_argument("--hard-negative-margin", type=float, default=0.005)
    parser.add_argument("--hard-negative-teacher-regret-threshold", type=float, default=float("inf"))
    parser.add_argument("--hard-negative-teacher-regret-norm-threshold", type=float, default=float("inf"))
    parser.add_argument("--hard-negative-yaw-abs-margin", type=float, default=float("inf"))
    parser.add_argument("--hard-negative-yaw-smooth-margin", type=float, default=float("inf"))
    parser.add_argument("--hard-negative-action-norm-margin", type=float, default=float("inf"))
    parser.add_argument("--hard-negative-action-norm-ratio", type=float, default=float("inf"))
    parser.add_argument("--gate-label-weight", type=float, default=0.0)
    parser.add_argument("--gate-label-margin", type=float, default=0.005)
    parser.add_argument("--teacher-nonfast-positive-weight", type=float, default=0.0)
    parser.add_argument("--teacher-nonfast-positive-margin", type=float, default=0.005)
    parser.add_argument("--config", default=str(REPO_ROOT / "config/nwm_cdit_s.yaml"))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "logs/nwm_cdit_s/checkpoints/0100000.pth.tar"))
    args = parser.parse_args()

    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        Path(args.summary).write_text(json.dumps({"verdict": "SKIPPED_CUDA_UNAVAILABLE"}, indent=2), encoding="utf-8")
        print("T2B_TRAIN_VERDICT=SKIPPED_CUDA_UNAVAILABLE")
        return 0

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    records = dataset["records"]
    train_records, val_records, split_info = split_records(records, args)
    model, config = load_student(Path(args.config), Path(args.checkpoint), device)
    diffusion = create_diffusion(str(dataset.get("student_steps", 10)))
    alignment = build_alignment(diffusion, records[0]["trajectory"])

    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        before_train = average_losses(model, diffusion, train_records, alignment, device, args.tau, args=args)
        before_val = average_losses(model, diffusion, val_records, alignment, device, args.tau, args=args)
        scale_floors = {
            "eps": float(args.eps_scale_floor),
            "x0": float(args.x0_scale_floor),
            "next": float(args.next_scale_floor),
            "final": float(args.final_scale_floor),
        }
        scales = {key: max(float(before_train[key]), scale_floors[key], 1e-8) for key in ["eps", "x0", "next", "final"]}
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        logs = []
        model.train()
        for step_idx in range(int(args.max_train_steps)):
            artifact = train_records[step_idx % len(train_records)]
            n = len(artifact["source_record"]["candidate_indices"])
            c = min(int(args.train_candidate_count), n)
            preferred = []
            if float(args.gate_label_weight) > 0 and artifact.get("_gate_label"):
                preferred = [int(x) for x in artifact["_gate_label"].get("preferred_local_indices", []) if 0 <= int(x) < n]
            if preferred:
                idxs = []
                for idx in [0] + preferred:
                    if idx not in idxs and 0 <= idx < n:
                        idxs.append(idx)
                    if len(idxs) >= c:
                        break
                fill = 0
                while len(idxs) < c and fill < n:
                    if fill not in idxs:
                        idxs.append(fill)
                    fill += 1
                indices = torch.tensor(idxs[:c], dtype=torch.long)
            elif c < n:
                start = (step_idx * c) % n
                idxs = [(start + k) % n for k in range(c)]
                if float(args.hard_negative_weight) > 0 and 0 not in idxs:
                    idxs[-1] = 0
                indices = torch.tensor(idxs, dtype=torch.long)
            else:
                indices = None
            row = alignment[step_idx % len(alignment)]
            opt.zero_grad(set_to_none=True)
            step_vals = aligned_step_losses(model, diffusion, artifact, row, device, indices)
            final = run_final(model, diffusion, artifact, device, indices)
            _, _, _, _, target_final = conditioning(artifact, device, indices)
            goal = artifact["conditioning"]["goal_latent"].float().to(device)
            student_scores = goal_cosine_loss(final, goal)
            teacher_scores = artifact["candidate_labels"]["export_teacher_goal_cosine_loss"].float()
            if indices is not None:
                teacher_scores = teacher_scores[indices]
            teacher_scores = teacher_scores.to(device)
            final_loss = F.mse_loss(final.float(), target_final.float())
            lw = listwise_loss(student_scores, teacher_scores, args.tau)
            pw = pairwise_margin_loss(student_scores, teacher_scores)
            candidate_actions = artifact["conditioning"]["candidate_actions"]
            if indices is not None:
                candidate_actions = candidate_actions[indices.cpu()]
            reference_scores = hard_negative_reference_scores(artifact, indices, args).to(device)
            hn, hn_debug = hard_negative_loss(student_scores, reference_scores, candidate_actions.float().to(device), args)
            gate_label = artifact.get("_gate_label")
            if gate_label is not None and indices is not None:
                old_to_new = {int(old): new for new, old in enumerate(indices.cpu().tolist())}
                gate_label = dict(gate_label)
                gate_label["hard_local_indices"] = [old_to_new[int(x)] for x in gate_label.get("hard_local_indices", []) if int(x) in old_to_new]
                gate_label["safe_local_indices"] = [old_to_new[int(x)] for x in gate_label.get("safe_local_indices", []) if int(x) in old_to_new]
                if gate_label.get("selected_local") is not None and int(gate_label["selected_local"]) in old_to_new:
                    gate_label["selected_local"] = old_to_new[int(gate_label["selected_local"])]
            gate, gate_debug = gate_label_loss(student_scores, gate_label, args)
            nonfast, nonfast_debug = teacher_nonfast_positive_loss(student_scores, teacher_scores, args)
            total = (
                step_vals["eps"] / scales["eps"]
                + 0.5 * step_vals["x0"] / scales["x0"]
                + 0.25 * step_vals["next"] / scales["next"]
                + 0.10 * final_loss / scales["final"]
                + 0.10 * lw
                + 0.05 * pw
                + float(args.hard_negative_weight) * hn
                + float(args.gate_label_weight) * gate
                + float(args.teacher_nonfast_positive_weight) * nonfast
            )
            if not torch.isfinite(total):
                raise RuntimeError("non-finite total loss")
            total.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            opt.step()
            if step_idx % 10 == 0 or step_idx == int(args.max_train_steps) - 1:
                logs.append(
                    {
                        "step": int(step_idx),
                        "total_loss_norm": float(total.detach().item()),
                        "L_eps_raw": float(step_vals["eps"].detach().item()),
                        "L_eps_norm": float((step_vals["eps"] / scales["eps"]).detach().item()),
                        "L_x0_raw": float(step_vals["x0"].detach().item()),
                        "L_x0_norm": float((step_vals["x0"] / scales["x0"]).detach().item()),
                        "L_next_raw": float(step_vals["next"].detach().item()),
                        "L_next_norm": float((step_vals["next"] / scales["next"]).detach().item()),
                        "L_final_raw": float(final_loss.detach().item()),
                        "L_final_norm": float((final_loss / scales["final"]).detach().item()),
                        "L_listwise": float(lw.detach().item()),
                        "L_pairwise": float(pw.detach().item()),
                        "L_hard_negative": float(hn.detach().item()),
                        "L_gate_label": float(gate.detach().item()),
                        "L_teacher_nonfast_positive": float(nonfast.detach().item()),
                        "gate_label_weight": float(args.gate_label_weight),
                        "gate_hard_count": int(gate_debug["gate_hard_count"]),
                        "gate_safe_count": int(gate_debug["gate_safe_count"]),
                        "gate_selected_local": gate_debug.get("gate_selected_local"),
                        "gate_reject_reason": gate_debug.get("gate_reject_reason"),
                        "hard_negative_weight": float(args.hard_negative_weight),
                        "hard_negative_mode": str(args.hard_negative_mode),
                        "hard_negative_score_source": str(args.hard_negative_score_source),
                        "hard_negative_count": int(hn_debug["hard_negative_count"]),
                        "hard_negative_fraction": float(hn_debug["hard_negative_fraction"]),
                        "hard_negative_selected_local": hn_debug.get("selected_local"),
                        "hard_negative_selected_reject_reason": hn_debug.get("selected_reject_reason"),
                        "teacher_nonfast_positive_weight": float(args.teacher_nonfast_positive_weight),
                        "teacher_nonfast_positive_count": int(nonfast_debug["teacher_nonfast_positive"]),
                        "teacher_nonfast_promoted": int(nonfast_debug["teacher_nonfast_promoted"]),
                        "teacher_best_local": nonfast_debug.get("teacher_best_local"),
                        "train_rank_spearman": spearman(student_scores.detach().cpu(), teacher_scores.detach().cpu()),
                        "gradient_norm_before_clip": grad_norm,
                        "gpu_memory_peak_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                    }
                )
        after_train = average_losses(model, diffusion, train_records, alignment, device, args.tau, args=args)
        after_val = average_losses(model, diffusion, val_records, alignment, device, args.tau, args=args)
        before_train_total = total_norm(before_train, scales, args.hard_negative_weight, args.gate_label_weight, args.teacher_nonfast_positive_weight)
        after_train_total = total_norm(after_train, scales, args.hard_negative_weight, args.gate_label_weight, args.teacher_nonfast_positive_weight)
        before_val_total = total_norm(before_val, scales, args.hard_negative_weight, args.gate_label_weight, args.teacher_nonfast_positive_weight)
        after_val_total = total_norm(after_val, scales, args.hard_negative_weight, args.gate_label_weight, args.teacher_nonfast_positive_weight)
        verdict = "PASS" if after_train_total < before_train_total and after_val["final"] <= before_val["final"] * 1.25 else "FAIL_OBJECTIVE_MISMATCH"
        out_ckpt = Path(args.output_checkpoint)
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "config": config,
                "source_dataset": args.dataset,
                "split": split_info,
                "alignment": alignment,
                "loss_scales": scales,
                "hard_negative_config": {
                    "weight": float(args.hard_negative_weight),
                    "mode": str(args.hard_negative_mode),
                    "score_source": str(args.hard_negative_score_source),
                    "margin": float(args.hard_negative_margin),
                    "teacher_regret_threshold": float(args.hard_negative_teacher_regret_threshold),
                    "teacher_regret_norm_threshold": float(args.hard_negative_teacher_regret_norm_threshold),
                    "yaw_abs_margin": float(args.hard_negative_yaw_abs_margin),
                    "yaw_smooth_margin": float(args.hard_negative_yaw_smooth_margin),
                    "action_norm_margin": float(args.hard_negative_action_norm_margin),
                    "action_norm_ratio": float(args.hard_negative_action_norm_ratio),
                    "fast_top1_anchor_forced_into_train_subset": bool(float(args.hard_negative_weight) > 0),
                },
                "gate_label_config": {
                    "weight": float(args.gate_label_weight),
                    "margin": float(args.gate_label_margin),
                    "manifest": str(args.split_manifest) if args.split_manifest else "",
                },
                "teacher_nonfast_positive_config": {
                    "weight": float(args.teacher_nonfast_positive_weight),
                    "margin": float(args.teacher_nonfast_positive_margin),
                },
                "b41_outcome_labels_used": False,
                "use_export_teacher_scores_for_training": True,
                "use_source_teacher_losses_for_training": False,
            },
            out_ckpt,
        )
        summary = {
            "verdict": verdict,
            "dataset": args.dataset,
            "output_checkpoint": str(out_ckpt),
            "record_count": len(records),
            "train_record_count": len(train_records),
            "val_record_count": len(val_records),
            "split": split_info,
            "max_train_steps": int(args.max_train_steps),
            "lr": float(args.lr),
            "tau": float(args.tau),
            "gradient_clip_norm": float(args.grad_clip),
            "final_rollout_backprop_enabled": True,
            "b41_outcome_labels_used": False,
            "use_export_teacher_scores_for_training": True,
            "use_source_teacher_losses_for_training": False,
            "loss_scales": scales,
            "loss_scale_floors": scale_floors,
            "hard_negative_config": {
                "weight": float(args.hard_negative_weight),
                "mode": str(args.hard_negative_mode),
                "score_source": str(args.hard_negative_score_source),
                "margin": float(args.hard_negative_margin),
                "teacher_regret_threshold": float(args.hard_negative_teacher_regret_threshold),
                "teacher_regret_norm_threshold": float(args.hard_negative_teacher_regret_norm_threshold),
                "yaw_abs_margin": float(args.hard_negative_yaw_abs_margin),
                "yaw_smooth_margin": float(args.hard_negative_yaw_smooth_margin),
                "action_norm_margin": float(args.hard_negative_action_norm_margin),
                "action_norm_ratio": float(args.hard_negative_action_norm_ratio),
                "fast_top1_anchor_forced_into_train_subset": bool(float(args.hard_negative_weight) > 0),
            },
            "gate_label_config": {
                "weight": float(args.gate_label_weight),
                "margin": float(args.gate_label_margin),
                "manifest": str(args.split_manifest) if args.split_manifest else "",
            },
            "teacher_nonfast_positive_config": {
                "weight": float(args.teacher_nonfast_positive_weight),
                "margin": float(args.teacher_nonfast_positive_margin),
            },
            "before_train_raw": before_train,
            "after_train_raw": after_train,
            "before_val_raw": before_val,
            "after_val_raw": after_val,
            "before_train_total_norm": before_train_total,
            "after_train_total_norm": after_train_total,
            "before_val_total_norm": before_val_total,
            "after_val_total_norm": after_val_total,
            "training_logs": logs,
            "alignment": alignment,
            "gpu_memory_peak_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "nan_inf_checks_pass": True,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            verdict = "PARTIAL_OOM_FINAL_ROLLOUT_BACKPROP"
            summary = {
                "verdict": verdict,
                "dataset": args.dataset,
                "max_train_steps": int(args.max_train_steps),
                "lr": float(args.lr),
                "final_rollout_backprop_enabled": False,
                "b41_outcome_labels_used": False,
                "error": str(exc),
            }
        else:
            raise
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"T2B_TRAIN_VERDICT={summary['verdict']}")
    if "before_val_total_norm" in summary:
        print(f"before_val_total_norm={summary['before_val_total_norm']}")
        print(f"after_val_total_norm={summary['after_val_total_norm']}")
        print(f"before_val_final={summary['before_val_raw']['final']}")
        print(f"after_val_final={summary['after_val_raw']['final']}")
    return 0 if str(summary["verdict"]).startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
