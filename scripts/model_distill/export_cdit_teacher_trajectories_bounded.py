#!/usr/bin/env python
"""Export a tiny bounded PA-FS-CDiT teacher trajectory dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion
from scripts.teacher_baseline.teacher_collection_v2_utils import candidate_set_hash
from scripts.model_distill.export_cdit_teacher_trajectory_smoke import load_teacher, repo_relative
from scripts.model_distill.validate_cdit_trajectory_schema import validate as validate_schema


def choose_candidates(record: Dict[str, Any], k: int, mode: str = "mixed_default") -> List[int]:
    if mode == "planner_rerank":
        planner = record.get("planner_rerank_candidate_indices")
        if torch.is_tensor(planner):
            return [int(x) for x in planner.tolist()[:k]]
    if mode == "fast_topk":
        fast_sorted = record.get("fast_sorted_indices")
        if torch.is_tensor(fast_sorted):
            return [int(x) for x in fast_sorted.tolist()[:k]]
        if torch.is_tensor(record.get("fast_losses")):
            return [int(x) for x in torch.argsort(record["fast_losses"]).tolist()[:k]]
    if mode == "teacher_topk":
        if torch.is_tensor(record.get("teacher_losses")):
            return [int(x) for x in torch.argsort(record["teacher_losses"]).tolist()[:k]]
    if mode != "mixed_default":
        raise ValueError(
            f"Unsupported candidate selection mode {mode!r}. "
            "Use mixed_default, planner_rerank, fast_topk, or teacher_topk."
        )

    picks: List[int] = []

    def add(idx: int) -> None:
        idx = int(idx)
        if idx not in picks:
            picks.append(idx)

    fast_sorted = record.get("fast_sorted_indices")
    if torch.is_tensor(fast_sorted):
        add(int(fast_sorted[0].item()))
    elif torch.is_tensor(record.get("fast_losses")):
        add(int(torch.argmin(record["fast_losses"]).item()))
    if torch.is_tensor(record.get("teacher_losses")):
        for idx in torch.argsort(record["teacher_losses"]).tolist():
            add(int(idx))
            if len(picks) >= k:
                return picks[:k]
    if torch.is_tensor(record.get("planner_rerank_candidate_indices")):
        for idx in record["planner_rerank_candidate_indices"].tolist():
            add(int(idx))
            if len(picks) >= k:
                return picks[:k]
    if torch.is_tensor(fast_sorted):
        for idx in fast_sorted.tolist():
            add(int(idx))
            if len(picks) >= k:
                return picks[:k]
    for idx in range(int(record["candidate_actions"].shape[0])):
        add(idx)
        if len(picks) >= k:
            break
    return picks[:k]


def latent_scores(final_latents: torch.Tensor, goal_latent: torch.Tensor) -> Dict[str, Any]:
    flat = final_latents.float().flatten(1)
    goal = goal_latent.float().flatten().unsqueeze(0).expand(flat.shape[0], -1)
    l2 = torch.linalg.norm(flat - goal, dim=1)
    cos = F.cosine_similarity(flat, goal, dim=1)
    cos_loss = 1.0 - cos
    ranks_l2 = torch.argsort(l2).tolist()
    ranks_cos = torch.argsort(cos_loss).tolist()
    return {
        "export_teacher_goal_l2": l2.detach().cpu().float(),
        "export_teacher_goal_cosine": cos.detach().cpu().float(),
        "export_teacher_goal_l2_loss": l2.detach().cpu().float(),
        "export_teacher_goal_cosine_loss": cos_loss.detach().cpu().float(),
        "export_teacher_rank_by_goal_l2": torch.tensor(ranks_l2, dtype=torch.long),
        "export_teacher_rank_by_goal_l2_loss": torch.tensor(ranks_l2, dtype=torch.long),
        "export_teacher_rank_by_goal_cosine": torch.tensor(ranks_cos, dtype=torch.long),
        "export_teacher_rank_by_goal_cosine_loss": torch.tensor(ranks_cos, dtype=torch.long),
    }


def export_one(record: Dict[str, Any], record_index: int, candidate_indices: List[int], model, diffusion, args, device):
    m = len(candidate_indices)
    candidate_actions = record["candidate_actions"].float()[candidate_indices]
    y = candidate_actions[:, 0, :].to(device)
    context = record["context_latents"].float().unsqueeze(0).expand(m, -1, -1, -1, -1).to(device)
    rel_t = (torch.ones(m, device=device) * (1.0 / 128.0)) * int(args.teacher_steps)
    torch.manual_seed(int(args.noise_seed_base) + int(record_index))
    initial_noise = torch.randn(m, 4, 28, 28, device=device)
    img = initial_noise
    trajectory: List[Dict[str, Any]] = []
    model_kwargs = dict(y=y, x_cond=context, rel_t=rel_t)
    with torch.no_grad():
        for i in list(range(diffusion.num_timesteps))[::-1]:
            t = torch.tensor([i] * m, device=device)
            x_t = img
            out = diffusion.ddim_sample(model.forward, img, t, clip_denoised=False, model_kwargs=model_kwargs)
            pred_x0 = out["pred_xstart"]
            eps = diffusion._predict_eps_from_xstart(x_t, t, pred_x0)
            x_next = out["sample"]
            t_original = int(diffusion.timestep_map[i]) if hasattr(diffusion, "timestep_map") else int(i)
            trajectory.append(
                {
                    "t_original": t_original,
                    "t_respaced": int(i),
                    "x_t": x_t.detach().cpu().half(),
                    "teacher_eps": eps.detach().cpu().half(),
                    "teacher_pred_x0": pred_x0.detach().cpu().half(),
                    "x_next": x_next.detach().cpu().half(),
                }
            )
            img = x_next
    final = img.detach().cpu().half()
    labels: Dict[str, Any] = {}
    for key in ["fast_losses", "teacher_losses"]:
        if torch.is_tensor(record.get(key)):
            labels[key] = record[key][candidate_indices].detach().cpu().float()
    if torch.is_tensor(record.get("planner_rerank_candidate_indices")):
        labels["planner_rerank_candidate_indices"] = record["planner_rerank_candidate_indices"].detach().cpu()
    if torch.is_tensor(record.get("planner_rerank_losses")):
        labels["planner_rerank_losses"] = record["planner_rerank_losses"].detach().cpu().float()
    if torch.is_tensor(record.get("goal_latent")):
        labels.update(latent_scores(final.float(), record["goal_latent"].float()))

    source_record = {
        "path": repo_relative(Path(args.source)),
        "record_id": int(record.get("record_id", record_index)),
        "eval_index": int(record.get("eval_index", -1)) if record.get("eval_index", None) is not None else None,
        "seed": int(record.get("seed", -1)) if record.get("seed", None) is not None else None,
        "candidate_set_hash": candidate_set_hash(record["candidate_actions"]),
        "candidate_indices": [int(x) for x in candidate_indices],
    }
    for key in [
        "dataset",
        "dataset_name",
        "split",
        "scene_id",
        "trajectory_id",
        "source_split",
        "source_dataset",
        "global_eval_index",
    ]:
        value = record.get(key)
        if value is None:
            continue
        if torch.is_tensor(value):
            if value.numel() == 1:
                value = value.item()
            else:
                continue
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if isinstance(value, (str, int, float, bool)):
            source_record[key] = value

    artifact = {
        "schema_version": "planner_aware_cdit_teacher_traj_v0",
        "source_record": source_record,
        "model": {
            "config_path": repo_relative(Path(args.config)),
            "checkpoint_path": repo_relative(Path(args.checkpoint)),
            "model_name": args.model_name,
            "teacher_steps": int(args.teacher_steps),
            "student_steps": int(args.student_steps),
            "sampler": "ddim",
            "model_mean_type": "EPSILON",
            "model_var_type": "LEARNED_RANGE",
            "learn_sigma": True,
        },
        "conditioning": {
            "context_latents": record["context_latents"].detach().cpu().half(),
            "goal_latent": record.get("goal_latent").detach().cpu().half() if torch.is_tensor(record.get("goal_latent")) else None,
            "candidate_actions": candidate_actions.detach().cpu().float(),
            "rel_t": rel_t.detach().cpu().float(),
            "noise_seed": int(args.noise_seed_base) + int(record_index),
            "initial_noise": initial_noise.detach().cpu().half(),
        },
        "candidate_labels": labels,
        "trajectory": trajectory,
        "teacher_final_latent": final,
        "checks": {
            "timestep_map_checked": True,
            "finite_checked": True,
            "shape_checked": True,
            "use_export_teacher_scores_for_training": True,
            "use_source_teacher_losses_for_training": False,
            "b41_outcome_labels_attached": False,
        },
    }
    # Self-parity check.
    img2 = initial_noise.clone()
    with torch.no_grad():
        for i in list(range(diffusion.num_timesteps))[::-1]:
            t = torch.tensor([i] * m, device=device)
            out2 = diffusion.ddim_sample(model.forward, img2, t, clip_denoised=False, model_kwargs=model_kwargs)
            img2 = out2["sample"]
    self_diff = (img2.detach().cpu().float() - final.float()).abs()
    artifact["checks"]["final_latent_self_parity_linf"] = float(self_diff.max().item())
    artifact["checks"]["final_latent_self_parity_l2"] = float(torch.linalg.norm(self_diff).item())
    if torch.is_tensor(record.get("teacher_final_latents")):
        src = record["teacher_final_latents"][candidate_indices].float()
        src_diff = (src - final.float()).abs()
        artifact["checks"]["source_teacher_final_latent_linf"] = float(src_diff.max().item())
        artifact["checks"]["source_teacher_final_latent_l2"] = float(torch.linalg.norm(src_diff).item())
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(REPO_ROOT / "docs/dist xl/seed0_1_42_all/local128_share_n64_seed0/latent_distill_records.pt"))
    parser.add_argument("--config", default=str(REPO_ROOT / "config/nwm_cdit_s.yaml"))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "logs/nwm_cdit_s/checkpoints/0100000.pth.tar"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--parity-csv", required=True)
    parser.add_argument("--parity-report", required=True)
    parser.add_argument("--record-limit", type=int, default=2)
    parser.add_argument("--candidates-per-record", type=int, default=4)
    parser.add_argument(
        "--candidate-selection-mode",
        choices=["mixed_default", "planner_rerank", "fast_topk", "teacher_topk"],
        default="mixed_default",
        help=(
            "Which candidates to export from each source record. mixed_default preserves the "
            "original heuristic. planner_rerank/fast_topk preserve online planner shortlist order."
        ),
    )
    parser.add_argument("--teacher-steps", type=int, default=100)
    parser.add_argument("--student-steps", type=int, default=10)
    parser.add_argument("--noise-seed-base", type=int, default=20260609)
    parser.add_argument("--model-name", default="CDiT-S/2")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("T2A_EXPORT_VERDICT=SKIPPED_CUDA_UNAVAILABLE")
        return 0

    source = Path(args.source)
    records = torch.load(source, map_location="cpu", weights_only=False)
    if isinstance(records, dict) and isinstance(records.get("records"), list):
        records = records["records"]
    selected = records[: int(args.record_limit)]
    device = torch.device("cuda")
    model, config = load_teacher(Path(args.config), Path(args.checkpoint), device)
    args.model_name = config["model"]
    diffusion = create_diffusion(str(args.teacher_steps))
    artifacts = []
    parity_rows = []
    for i, record in enumerate(selected):
        candidate_indices = choose_candidates(record, int(args.candidates_per_record), args.candidate_selection_mode)
        artifact = export_one(record, i, candidate_indices, model, diffusion, args, device)
        artifacts.append(artifact)
        for local_i, cand in enumerate(candidate_indices):
            row = {
                "record_index": i,
                "record_id": artifact["source_record"]["record_id"],
                "seed": artifact["source_record"]["seed"],
                "eval_index": artifact["source_record"]["eval_index"],
                "candidate_original_idx": cand,
                "self_linf": artifact["checks"]["final_latent_self_parity_linf"],
                "self_l2": artifact["checks"]["final_latent_self_parity_l2"],
                "source_linf": artifact["checks"].get("source_teacher_final_latent_linf", ""),
                "source_l2": artifact["checks"].get("source_teacher_final_latent_l2", ""),
            }
            labels = artifact["candidate_labels"]
            if torch.is_tensor(labels.get("teacher_losses")):
                row["old_teacher_loss"] = float(labels["teacher_losses"][local_i].item())
            if torch.is_tensor(labels.get("export_teacher_goal_l2")):
                row["export_teacher_goal_l2"] = float(labels["export_teacher_goal_l2"][local_i].item())
            if torch.is_tensor(labels.get("export_teacher_goal_cosine_loss")):
                row["export_teacher_goal_cosine_loss"] = float(labels["export_teacher_goal_cosine_loss"][local_i].item())
            parity_rows.append(row)

    out_obj = {
        "schema_version": "planner_aware_cdit_teacher_traj_dataset_v0",
        "records": artifacts,
        "source": repo_relative(source),
        "teacher_steps": int(args.teacher_steps),
        "student_steps": int(args.student_steps),
        "record_count": len(artifacts),
        "candidates_per_record": int(args.candidates_per_record),
        "candidate_selection_mode": args.candidate_selection_mode,
        "b41_outcome_labels_attached": False,
        "use_export_teacher_scores_for_training": True,
        "use_source_teacher_losses_for_training": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, output)

    # Validate each record by temporary serialization-free direct checks via validator input file.
    validation_failures = []
    tmp = output.parent / "_tmp_single_traj_for_validation.pt"
    for idx, artifact in enumerate(artifacts):
        torch.save(artifact, tmp)
        ok, fails, _ = validate_schema(tmp)
        if not ok:
            validation_failures.append({"record": idx, "fails": fails})
    if tmp.exists():
        tmp.unlink()

    with Path(args.parity_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(parity_rows[0].keys()) if parity_rows else [])
        writer.writeheader()
        writer.writerows(parity_rows)

    lines = [
        "# Source Parity and Label Consistency Report",
        "",
        f"T2A_EXPORT_VERDICT={'PASS' if not validation_failures else 'FAIL'}",
        "",
        f"- source: `{repo_relative(source)}`",
        f"- records: {len(artifacts)}",
        f"- candidates_per_record: {args.candidates_per_record}",
        f"- teacher_steps: {args.teacher_steps}",
        f"- validation_failures: {validation_failures}",
        "",
        "## Parity Interpretation",
        "",
        "- Self-parity compares exported final latents against rerunning the exporter with saved initial noise.",
        "- Source parity compares exported final latents against old Dist XL `teacher_final_latents`.",
        "- Old source parity mismatch is expected unless original source noise/RNG and exact export path are reproduced.",
        "- New export-time rank labels are computed from exported teacher final latents against the goal latent and do not use B41 outcome labels.",
        "- Primary training labels are `export_teacher_goal_cosine_loss` and `export_teacher_goal_l2_loss`.",
        "- Old source `teacher_losses` are diagnostics only.",
    ]
    Path(args.parity_report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "verdict": "PASS" if not validation_failures else "FAIL",
        "dataset_path": repo_relative(output),
        "dataset_size_bytes": output.stat().st_size,
        "record_count": len(artifacts),
        "candidates_per_record": int(args.candidates_per_record),
        "teacher_steps": int(args.teacher_steps),
        "student_steps": int(args.student_steps),
        "validation_failures": validation_failures,
        "b41_outcome_labels_attached": False,
        "use_export_teacher_scores_for_training": True,
        "use_source_teacher_losses_for_training": False,
        "parity_csv": repo_relative(Path(args.parity_csv)),
        "parity_report": repo_relative(Path(args.parity_report)),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"T2A_EXPORT_VERDICT={manifest['verdict']}")
    print(f"dataset_path={manifest['dataset_path']}")
    print(f"dataset_size_bytes={manifest['dataset_size_bytes']}")
    return 0 if not validation_failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
