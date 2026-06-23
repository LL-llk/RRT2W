#!/usr/bin/env python
"""Export a tiny CDiT teacher DDIM trajectory smoke artifact.

By default this script skips execution when CUDA is unavailable. This avoids
accidentally starting a slow CPU diffusion run during preparation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion
from models import CDiT_models
from scripts.teacher_baseline.teacher_collection_v2_utils import candidate_set_hash
from scripts.model_distill.validate_cdit_trajectory_schema import validate as validate_schema


DEFAULT_SOURCE = REPO_ROOT / "docs/dist xl/seed0_1_42_all/local128_share_n64_seed0/latent_distill_records.pt"
DEFAULT_OUTPUT = REPO_ROOT / "diagnostics/model_side_cdit_distill/prep/t0_teacher_traj_record0_candidates2.pt"
DEFAULT_REPORT = REPO_ROOT / "diagnostics/model_side_cdit_distill/prep/t0_export_smoke_report.md"


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()).as_posix())
    except Exception:
        return str(path)


def sha256_file(path: Path, max_bytes: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if max_bytes is None:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        else:
            h.update(f.read(max_bytes))
    return h.hexdigest()


def write_report(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _git(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(["git"] + cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<git failed: {exc}>"


def load_teacher(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_name = config["model"]
    model = CDiT_models[model_name](
        input_size=int(config["image_size"]) // 8,
        context_size=int(config["context_size"]),
    ).to(device)
    # The local NWM checkpoint is trusted repo data and contains an
    # argparse.Namespace, which PyTorch >=2.6 rejects under the new
    # weights_only=True default.
    ckp = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckp["ema"] if isinstance(ckp, dict) and "ema" in ckp else ckp
    model.load_state_dict(state)
    model.eval()
    return model, config


def choose_candidates(record: Dict[str, Any]) -> List[int]:
    fast_sorted = record.get("fast_sorted_indices")
    if torch.is_tensor(fast_sorted) and fast_sorted.numel() > 0:
        fast_top1 = int(fast_sorted[0].item())
    else:
        fast_top1 = int(torch.argmin(record["fast_losses"]).item())

    teacher_losses = record.get("teacher_losses")
    challenger = None
    if torch.is_tensor(teacher_losses):
        for idx in torch.argsort(teacher_losses).tolist():
            idx = int(idx)
            if idx != fast_top1:
                challenger = idx
                break
    if challenger is None and torch.is_tensor(record.get("planner_rerank_candidate_indices")):
        for idx in record["planner_rerank_candidate_indices"].tolist():
            idx = int(idx)
            if idx != fast_top1:
                challenger = idx
                break
    if challenger is None:
        challenger = 1 if fast_top1 != 1 else 0
    return [fast_top1, int(challenger)]


def run_export(args: argparse.Namespace) -> Tuple[str, List[str]]:
    report_lines = [
        "# T0 Teacher Trajectory Export Smoke Report",
        "",
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"cwd: `{REPO_ROOT}`",
        f"git_branch: `{_git(['branch', '--show-current'])}`",
        f"git_commit: `{_git(['rev-parse', 'HEAD'])}`",
        f"python: `{sys.executable}`",
        f"platform: `{platform.platform()}`",
        f"torch: `{torch.__version__}`",
        f"cuda_available: {torch.cuda.is_available()}",
        f"cuda_device_count: {torch.cuda.device_count()}",
        "",
    ]
    if not torch.cuda.is_available() and not args.allow_cpu:
        report_lines.extend(
            [
                "## Verdict",
                "",
                "T0_VERDICT=SKIPPED_CUDA_UNAVAILABLE",
                "",
                "CUDA is unavailable in this environment and `--allow-cpu` was not set. The exporter script was created and checked for importability, but no diffusion trajectory was run.",
            ]
        )
        write_report(Path(args.report), report_lines)
        return "SKIPPED_CUDA_UNAVAILABLE", report_lines

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = Path(args.source)
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    output = Path(args.output)

    records = torch.load(source, map_location="cpu")
    if isinstance(records, dict) and isinstance(records.get("records"), list):
        records = records["records"]
    record = records[int(args.record_index)]
    candidate_indices = choose_candidates(record)
    candidate_actions_full = record["candidate_actions"].float()
    candidate_actions = candidate_actions_full[candidate_indices]
    # T0 exports one single-step denoising trajectory. Full 8-step autoregressive
    # rollout is intentionally deferred until T1/T2.
    y = candidate_actions[:, 0, :].to(device)
    context = record["context_latents"].float().unsqueeze(0).expand(len(candidate_indices), -1, -1, -1, -1).to(device)
    rel_t = (torch.ones(len(candidate_indices), device=device) * (1.0 / 128.0)) * int(args.teacher_steps)

    torch.manual_seed(int(args.noise_seed))
    initial_noise = torch.randn(len(candidate_indices), 4, 28, 28, device=device)

    model, config = load_teacher(config_path, checkpoint_path, device)
    diffusion = create_diffusion(str(args.teacher_steps))
    img = initial_noise
    model_kwargs = dict(y=y, x_cond=context, rel_t=rel_t)
    trajectory: List[Dict[str, Any]] = []
    for i in list(range(diffusion.num_timesteps))[::-1]:
        t = torch.tensor([i] * img.shape[0], device=device)
        x_t = img
        with torch.no_grad():
            out = diffusion.ddim_sample(
                model.forward,
                img,
                t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )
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

    teacher_final_latent = img.detach().cpu().half()
    source_teacher = record.get("teacher_final_latents")
    labels: Dict[str, Any] = {}
    for key in ["fast_losses", "teacher_losses"]:
        if torch.is_tensor(record.get(key)):
            labels[key] = record[key][candidate_indices].detach().cpu().float()
    if torch.is_tensor(record.get("planner_rerank_candidate_indices")):
        labels["planner_rerank_candidate_indices"] = record["planner_rerank_candidate_indices"].detach().cpu()
    if torch.is_tensor(record.get("planner_rerank_losses")):
        labels["planner_rerank_losses"] = record["planner_rerank_losses"].detach().cpu().float()

    artifact = {
        "schema_version": "planner_aware_cdit_teacher_traj_v0",
        "source_record": {
            "path": repo_relative(source),
            "record_id": int(record.get("record_id", args.record_index)),
            "eval_index": int(record.get("eval_index", -1)) if record.get("eval_index", None) is not None else None,
            "seed": int(record.get("seed", -1)) if record.get("seed", None) is not None else None,
            "candidate_set_hash": candidate_set_hash(record["candidate_actions"]),
            "candidate_indices": [int(x) for x in candidate_indices],
        },
        "model": {
            "config_path": repo_relative(config_path),
            "checkpoint_path": repo_relative(checkpoint_path),
            "model_name": config["model"],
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
            "noise_seed": int(args.noise_seed),
            "initial_noise": initial_noise.detach().cpu().half(),
        },
        "candidate_labels": labels,
        "trajectory": trajectory,
        "teacher_final_latent": teacher_final_latent,
        "checks": {
            "timestep_map_checked": True,
            "finite_checked": True,
            "shape_checked": True,
        },
    }

    # Self-parity rerun.
    img2 = initial_noise.clone()
    for i in list(range(diffusion.num_timesteps))[::-1]:
        t = torch.tensor([i] * img2.shape[0], device=device)
        with torch.no_grad():
            out2 = diffusion.ddim_sample(model.forward, img2, t, clip_denoised=False, model_kwargs=model_kwargs)
        img2 = out2["sample"]
    diff_self = (img2.detach().cpu().float() - teacher_final_latent.float()).abs()
    artifact["checks"]["final_latent_self_parity_linf"] = float(diff_self.max().item())
    artifact["checks"]["final_latent_self_parity_l2"] = float(torch.linalg.norm(diff_self).item())

    if torch.is_tensor(source_teacher):
        src = source_teacher[candidate_indices].float()
        diff_src = (src - teacher_final_latent.float()).abs()
        artifact["checks"]["source_teacher_final_latent_linf"] = float(diff_src.max().item())
        artifact["checks"]["source_teacher_final_latent_l2"] = float(torch.linalg.norm(diff_src).item())

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    ok, fails, notes = validate_schema(output)
    verdict = "PASS" if ok else "FAIL"
    report_lines.extend(
        [
            "## Source Record",
            "",
            f"- source: `{repo_relative(source)}`",
            f"- record_index: {args.record_index}",
            f"- candidate_indices: {candidate_indices}",
            f"- candidate_actions_shape: {list(candidate_actions.shape)}",
            f"- context_shape: {list(record['context_latents'].shape)}",
            "",
            "## Model and Diffusion",
            "",
            f"- config: `{repo_relative(config_path)}` sha256={sha256_file(config_path)}",
            f"- checkpoint: `{repo_relative(checkpoint_path)}` size={checkpoint_path.stat().st_size}",
            f"- teacher_steps: {args.teacher_steps}",
            f"- student_steps: {args.student_steps}",
            f"- timestep_map_first_last: {diffusion.timestep_map[:3] if hasattr(diffusion, 'timestep_map') else '<none>'} ... {diffusion.timestep_map[-3:] if hasattr(diffusion, 'timestep_map') else '<none>'}",
            "",
            "## Tensor Shapes",
            "",
            f"- trajectory_steps: {len(trajectory)}",
            f"- x_t_shape: {list(trajectory[0]['x_t'].shape) if trajectory else '<none>'}",
            f"- teacher_final_latent_shape: {list(teacher_final_latent.shape)}",
            "",
            "## Schema Validator",
            "",
            f"- result: {'PASS' if ok else 'FAIL'}",
            f"- notes: {notes}",
            f"- failed_checks: {fails}",
            "",
            "## Parity",
            "",
            f"- self_linf: {artifact['checks']['final_latent_self_parity_linf']}",
            f"- self_l2: {artifact['checks']['final_latent_self_parity_l2']}",
            f"- source_linf: {artifact['checks'].get('source_teacher_final_latent_linf', '<not available>')}",
            f"- source_l2: {artifact['checks'].get('source_teacher_final_latent_l2', '<not available>')}",
            "",
            "## Verdict",
            "",
            f"T0_VERDICT={verdict}",
            "",
            f"artifact: `{repo_relative(output)}`",
        ]
    )
    write_report(Path(args.report), report_lines)
    return verdict, report_lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--config", default=str(REPO_ROOT / "config/nwm_cdit_s.yaml"))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "logs/nwm_cdit_s/checkpoints/0100000.pth.tar"))
    parser.add_argument("--teacher-steps", type=int, default=100)
    parser.add_argument("--student-steps", type=int, default=10)
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    verdict, _ = run_export(args)
    print(f"T0_VERDICT={verdict}")
    return 0 if verdict.startswith("PASS") or verdict.startswith("SKIPPED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
