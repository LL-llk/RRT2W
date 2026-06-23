#!/usr/bin/env python
"""Validate planner-aware CDiT teacher trajectory schema v0."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion import create_diffusion


SCHEMA_VERSION = "planner_aware_cdit_teacher_traj_v0"


def _fail(fails: List[str], msg: str) -> None:
    fails.append(msg)


def _is_finite_tensor(x: Any) -> bool:
    return torch.is_tensor(x) and bool(torch.isfinite(x.float()).all().item())


def _shape(x: Any) -> Tuple[int, ...]:
    return tuple(x.shape) if torch.is_tensor(x) else tuple()


def validate(path: Path) -> Tuple[bool, List[str], List[str]]:
    fails: List[str] = []
    notes: List[str] = []
    if not path.exists():
        return False, [f"file does not exist: {path}"], notes
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        return False, [f"root object is not dict: {type(obj).__name__}"], notes
    if obj.get("schema_version") == "planner_aware_cdit_teacher_traj_dataset_v0":
        records = obj.get("records", [])
        if not isinstance(records, list) or not records:
            return False, ["dataset records must be non-empty list"], notes
        all_fails: List[str] = []
        tmp_paths: List[Path] = []
        for idx, record in enumerate(records):
            tmp = path.parent / f".tmp_validate_record_{idx}.pt"
            tmp_paths.append(tmp)
            torch.save(record, tmp)
            ok, rec_fails, rec_notes = validate(tmp)
            notes.append(f"record_{idx}: {'PASS' if ok else 'FAIL'}; " + "; ".join(rec_notes))
            if rec_fails:
                all_fails.extend([f"record_{idx}: {msg}" for msg in rec_fails])
        for tmp in tmp_paths:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        notes.append(f"dataset_record_count={len(records)}")
        notes.append(f"teacher_steps={obj.get('teacher_steps')}")
        return not all_fails, all_fails, notes
    if obj.get("schema_version") != SCHEMA_VERSION:
        _fail(fails, f"schema_version expected {SCHEMA_VERSION}, got {obj.get('schema_version')}")

    source = obj.get("source_record", {})
    source_path = source.get("path")
    if source_path:
        p = REPO_ROOT / source_path
        if not p.exists():
            _fail(fails, f"source path missing: {source_path}")
    else:
        _fail(fails, "source_record.path missing")

    candidate_indices = source.get("candidate_indices", [])
    if not isinstance(candidate_indices, list) or not candidate_indices:
        _fail(fails, "source_record.candidate_indices must be non-empty list")
    m = len(candidate_indices) if isinstance(candidate_indices, list) else 0

    model = obj.get("model", {})
    teacher_steps = int(model.get("teacher_steps", -1))
    if teacher_steps <= 0:
        _fail(fails, "model.teacher_steps must be positive")

    cond = obj.get("conditioning", {})
    context = cond.get("context_latents")
    actions = cond.get("candidate_actions")
    initial_noise = cond.get("initial_noise")
    if _shape(context) != (4, 4, 28, 28):
        _fail(fails, f"context_latents shape expected (4,4,28,28), got {_shape(context)}")
    if _shape(actions) != (m, 8, 3):
        _fail(fails, f"candidate_actions shape expected ({m},8,3), got {_shape(actions)}")
    if _shape(initial_noise) != (m, 4, 28, 28):
        _fail(fails, f"initial_noise shape expected ({m},4,28,28), got {_shape(initial_noise)}")
    for name, tensor in [("context_latents", context), ("candidate_actions", actions), ("initial_noise", initial_noise)]:
        if torch.is_tensor(tensor) and not _is_finite_tensor(tensor):
            _fail(fails, f"{name} contains NaN/Inf")

    traj = obj.get("trajectory")
    if not isinstance(traj, list):
        _fail(fails, "trajectory must be list")
        traj = []
    if teacher_steps > 0 and len(traj) != teacher_steps:
        _fail(fails, f"trajectory length expected {teacher_steps}, got {len(traj)}")

    diffusion = create_diffusion(str(teacher_steps)) if teacher_steps > 0 else None
    for i, step in enumerate(traj):
        for key in ["t_original", "t_respaced", "x_t", "teacher_eps", "teacher_pred_x0", "x_next"]:
            if key not in step:
                _fail(fails, f"trajectory[{i}] missing {key}")
        for key in ["x_t", "teacher_eps", "teacher_pred_x0", "x_next"]:
            if key in step:
                if _shape(step[key]) != (m, 4, 28, 28):
                    _fail(fails, f"trajectory[{i}].{key} shape expected ({m},4,28,28), got {_shape(step[key])}")
                if torch.is_tensor(step[key]) and not _is_finite_tensor(step[key]):
                    _fail(fails, f"trajectory[{i}].{key} contains NaN/Inf")
        if diffusion is not None and "t_respaced" in step and "t_original" in step:
            t_respaced = int(step["t_respaced"])
            if hasattr(diffusion, "timestep_map") and 0 <= t_respaced < len(diffusion.timestep_map):
                expected = int(diffusion.timestep_map[t_respaced])
                if int(step["t_original"]) != expected:
                    _fail(fails, f"trajectory[{i}] timestep map mismatch: got {step['t_original']} expected {expected}")

    final_latent = obj.get("teacher_final_latent")
    if _shape(final_latent) != (m, 4, 28, 28):
        _fail(fails, f"teacher_final_latent shape expected ({m},4,28,28), got {_shape(final_latent)}")
    if torch.is_tensor(final_latent) and not _is_finite_tensor(final_latent):
        _fail(fails, "teacher_final_latent contains NaN/Inf")

    labels = obj.get("candidate_labels", {})
    for key in ["dATE", "dRPE", "dpos", "dyaw", "helpful", "harmful"]:
        if key in labels and torch.is_tensor(labels[key]) and labels[key].numel() not in {0, m}:
            _fail(fails, f"candidate_labels.{key} length must match candidate count {m}")
    if any(k in labels for k in ["dATE", "dRPE", "dpos", "dyaw", "helpful", "harmful"]):
        if not source.get("candidate_set_hash"):
            _fail(fails, "outcome labels present but source_record.candidate_set_hash missing")

    notes.append(f"schema_version={obj.get('schema_version')}")
    notes.append(f"candidate_count={m}")
    notes.append(f"teacher_steps={teacher_steps}")
    notes.append(f"context_shape={_shape(context)}")
    notes.append(f"actions_shape={_shape(actions)}")
    notes.append(f"final_latent_shape={_shape(final_latent)}")
    return not fails, fails, notes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    ok, fails, notes = validate(Path(args.path))
    print(f"VALIDATION_RESULT={'PASS' if ok else 'FAIL'}")
    for note in notes:
        print(note)
    if fails:
        print("FAILED_CHECKS:")
        for fail in fails:
            print(f"- {fail}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
