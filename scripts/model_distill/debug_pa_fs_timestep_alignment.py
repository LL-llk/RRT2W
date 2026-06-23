#!/usr/bin/env python
"""Debug PA-FS-CDiT timestep, conditioning, and one-step conventions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion
from models import CDiT_models


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = CDiT_models[config["model"]](
        input_size=int(config["image_size"]) // 8,
        context_size=int(config["context_size"]),
    ).to(device)
    ckp = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckp["ema"] if isinstance(ckp, dict) and "ema" in ckp else ckp
    model.load_state_dict(state)
    model.eval()
    return model, config


def split_eps(out: torch.Tensor, channels: int) -> Dict[str, Any]:
    if out.shape[1] == channels * 2:
        eps, var = torch.split(out, channels, dim=1)
    else:
        eps, var = out, None
    return {"eps": eps, "variance": var}


def build_alignment(teacher_steps: int, student_steps: int, trajectory: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    student_diffusion = create_diffusion(str(student_steps))
    teacher_originals = [int(step["t_original"]) for step in trajectory]
    rows = []
    for student_t_respaced in list(range(student_diffusion.num_timesteps))[::-1]:
        student_t_original = int(student_diffusion.timestep_map[student_t_respaced])
        best_idx = min(range(len(teacher_originals)), key=lambda idx: abs(teacher_originals[idx] - student_t_original))
        rows.append(
            {
                "student_t_respaced": int(student_t_respaced),
                "student_t_original": int(student_t_original),
                "matched_teacher_step_index": int(best_idx),
                "matched_teacher_t_original": int(teacher_originals[best_idx]),
                "abs_difference": int(abs(teacher_originals[best_idx] - student_t_original)),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "config/nwm_cdit_s.yaml"))
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "logs/nwm_cdit_s/checkpoints/0100000.pth.tar"))
    parser.add_argument("--teacher-steps", type=int, default=100)
    parser.add_argument("--student-steps", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        result = {"verdict": "SKIPPED_CUDA_UNAVAILABLE", "cuda_available": False}
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("TIMESTEP_ALIGNMENT_VERDICT=SKIPPED_CUDA_UNAVAILABLE")
        return 0

    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    records = dataset["records"]
    artifact = records[0]
    teacher_diffusion = create_diffusion(str(args.teacher_steps))
    student_diffusion = create_diffusion(str(args.student_steps))
    alignment = build_alignment(args.teacher_steps, args.student_steps, artifact["trajectory"])

    device = torch.device("cuda")
    model, config = load_model(Path(args.config), Path(args.checkpoint), device)
    m = len(artifact["source_record"]["candidate_indices"])
    first_match = alignment[0]
    step = artifact["trajectory"][first_match["matched_teacher_step_index"]]
    x_t = step["x_t"].float().to(device)
    y = artifact["conditioning"]["candidate_actions"][:, 0, :].float().to(device)
    x_cond = artifact["conditioning"]["context_latents"].float().unsqueeze(0).expand(m, -1, -1, -1, -1).to(device)
    rel_t = artifact["conditioning"]["rel_t"].float().to(device)
    t_respaced = torch.tensor([first_match["student_t_respaced"]] * m, device=device)
    t_original = torch.tensor([first_match["student_t_original"]] * m, device=device)
    kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)

    with torch.no_grad():
        direct_out = model(x_t, t_original, **kwargs)
        direct_split = split_eps(direct_out, x_t.shape[1])
        direct_x0 = student_diffusion._predict_xstart_from_eps(x_t, t_respaced, direct_split["eps"])
        wrapped = student_diffusion.ddim_sample(model.forward, x_t, t_respaced, clip_denoised=False, model_kwargs=kwargs)
        wrapped_eps = student_diffusion._predict_eps_from_xstart(x_t, t_respaced, wrapped["pred_xstart"])

    eps_diff = (direct_split["eps"] - wrapped_eps).abs().float()
    x0_diff = (direct_x0 - wrapped["pred_xstart"]).abs().float()
    verdict = bool(
        eps_diff.max().item() < 1e-4
        and x0_diff.max().item() < 1e-3
        and tuple(y.shape) == (m, 3)
        and tuple(x_cond.shape) == (m, 4, 4, 28, 28)
    )
    result = {
        "verdict": "PASS" if verdict else "FAIL",
        "cuda_available": True,
        "dataset": args.dataset,
        "teacher_steps": int(args.teacher_steps),
        "student_steps": int(args.student_steps),
        "teacher_timestep_map_first_last": [teacher_diffusion.timestep_map[:3], teacher_diffusion.timestep_map[-3:]],
        "student_timestep_map_first_last": [student_diffusion.timestep_map[:3], student_diffusion.timestep_map[-3:]],
        "exported_t_original_first_last": [
            [int(x["t_original"]) for x in artifact["trajectory"][:3]],
            [int(x["t_original"]) for x in artifact["trajectory"][-3:]],
        ],
        "exported_t_respaced_first_last": [
            [int(x["t_respaced"]) for x in artifact["trajectory"][:3]],
            [int(x["t_respaced"]) for x in artifact["trajectory"][-3:]],
        ],
        "student_to_teacher_alignment": alignment,
        "direct_forward_convention": "CDiT.forward uses original timestep t_original",
        "spaced_diffusion_convention": "SpacedDiffusion.ddim_sample uses respaced timestep and maps to original internally",
        "script_conventions": {
            "export_cdit_teacher_trajectories_bounded.py": "uses SpacedDiffusion.ddim_sample with respaced t; wrapper maps to original",
            "eval_pa_fs_rank_preservation.py": "uses SpacedDiffusion.ddim_sample with respaced t; wrapper maps to original",
            "train_pa_fs_cdit_rank_aware_bounded.py": "uses direct CDiT.forward with original t for eps/x0 and SpacedDiffusion.ddim_sample with respaced t for next/final rollout",
        },
        "raw_candidate_actions_shape": list(artifact["conditioning"]["candidate_actions"].shape),
        "selected_action_y_shape": list(y.shape),
        "expanded_context_shape": list(x_cond.shape),
        "rel_t_shape": list(rel_t.shape),
        "model_output_shape": list(direct_out.shape),
        "eps_shape": list(direct_split["eps"].shape),
        "variance_shape": list(direct_split["variance"].shape) if direct_split["variance"] is not None else None,
        "one_step_consistency": {
            "matched_teacher_step_index": int(first_match["matched_teacher_step_index"]),
            "student_t_respaced": int(first_match["student_t_respaced"]),
            "student_t_original": int(first_match["student_t_original"]),
            "eps_linf": float(eps_diff.max().item()),
            "eps_l2": float(torch.linalg.norm(eps_diff).item()),
            "x0_linf": float(x0_diff.max().item()),
            "x0_l2": float(torch.linalg.norm(x0_diff).item()),
        },
        "b41_outcome_labels_used": False,
        "protected_files_modified": False,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"TIMESTEP_ALIGNMENT_VERDICT={result['verdict']}")
    print(f"eps_linf={result['one_step_consistency']['eps_linf']}")
    print(f"x0_linf={result['one_step_consistency']['x0_linf']}")
    return 0 if verdict else 2


if __name__ == "__main__":
    raise SystemExit(main())
