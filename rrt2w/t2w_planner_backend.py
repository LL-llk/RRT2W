"""Clean T2W latent rerank backend.

This module contains the promoted T2W logic without the historical B-series
outcome-student experiments. It is intentionally small: candidate generation
and fast scoring stay in the host planner; T2W only reranks a fast shortlist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from diffusion import create_diffusion
from models import CDiT_models


@dataclass
class FinalSafeConfig:
    enabled: bool = True
    margin_threshold: float = 0.0
    max_fast_loss_regret: float = float("inf")
    max_fast_loss_regret_norm: float = 0.25


@dataclass
class T2WConfig:
    model_name: str = "CDiT-S/2"
    image_size: int = 64
    context_size: int = 5
    student_steps: int = 10
    teacher_steps_for_rel_t: int = 100
    score_mode: str = "latent_cosine"
    noise_seed: Optional[int] = 20260611
    finalsafe: FinalSafeConfig = field(default_factory=FinalSafeConfig)


def latent_cosine_loss(final_latents: torch.Tensor, goal_latent: torch.Tensor) -> torch.Tensor:
    """Return 1 - cosine(final_latent, goal_latent); lower is better."""

    flat = final_latents.float().flatten(1)
    goal = goal_latent.float().reshape(1, -1).expand_as(flat)
    return 1.0 - torch.nn.functional.cosine_similarity(flat, goal, dim=1)


def score_latents(final_latents: torch.Tensor, goal_latent: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "latent_cosine":
        return latent_cosine_loss(final_latents, goal_latent)
    if mode == "latent_l2":
        return torch.linalg.norm(final_latents.float().flatten(1) - goal_latent.float().reshape(1, -1), dim=1)
    raise ValueError(f"unsupported T2W score_mode={mode}")


class T2WLatentReranker:
    """Few-step CDiT student that reranks planner candidates in latent space."""

    def __init__(
        self,
        *,
        base_checkpoint: str,
        student_checkpoint: str,
        config: T2WConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.call_count = 0

        model = CDiT_models[config.model_name](
            context_size=config.context_size,
            input_size=config.image_size // 8,
        ).to(self.device)

        base_ckpt = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
        if "ema" in base_ckpt:
            model.load_state_dict(base_ckpt["ema"], strict=False)

        student_ckpt = torch.load(student_checkpoint, map_location="cpu", weights_only=False)
        state = student_ckpt.get("model")
        if state is None:
            raise ValueError(f"T2W checkpoint missing `model` state: {student_checkpoint}")
        model.load_state_dict(state, strict=True)
        model.eval()

        self.model = model
        self.diffusion = create_diffusion(str(int(config.student_steps)))
        self.diffusion.use_ddim = True

    @torch.no_grad()
    def score_candidates(
        self,
        *,
        candidate_actions: torch.Tensor,
        context_latents: torch.Tensor,
        goal_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run the 10-step student and return per-candidate latent scores."""

        actions = candidate_actions.to(self.device).float()
        context = context_latents.to(self.device).float()
        goal = goal_latent.to(self.device).float()
        n = int(actions.shape[0])

        if context.shape[0] == 1 and n > 1:
            context = context.expand(n, *context.shape[1:]).contiguous()
        if context.shape[0] != n:
            raise ValueError(f"context batch {context.shape[0]} does not match candidates {n}")

        y = actions[:, 0, :]
        rel_t = torch.ones(n, device=self.device) * (float(self.config.teacher_steps_for_rel_t) / 128.0)
        z = context

        generator = None
        if self.config.noise_seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(self.config.noise_seed) + self.call_count)
        self.call_count += 1

        x = torch.randn(context.shape, device=self.device, generator=generator)
        for step in list(range(self.diffusion.num_timesteps))[::-1]:
            t = torch.full((n,), step, device=self.device, dtype=torch.long)
            out = self.diffusion.ddim_sample(
                self.model.forward,
                x,
                t,
                clip_denoised=False,
                model_kwargs={"y": y, "z": z, "rel_t": rel_t},
            )
            x = out["sample"]

        scores = score_latents(x, goal, self.config.score_mode)
        debug = {
            "t2w_steps": int(self.config.student_steps),
            "teacher_steps_for_rel_t": int(self.config.teacher_steps_for_rel_t),
            "score_mode": self.config.score_mode,
            "selected_local": int(torch.argmin(scores).item()),
            "scores": [float(v) for v in scores.detach().cpu().tolist()],
        }
        return scores.detach(), debug


def apply_finalsafe_gate(
    *,
    student_scores: torch.Tensor,
    fast_losses: torch.Tensor,
    config: FinalSafeConfig,
) -> Tuple[int, Dict[str, Any]]:
    """Accept student best only when it is not too risky versus fast top1."""

    scores = student_scores.detach().float().cpu()
    fast = fast_losses.detach().float().cpu()
    selected = int(torch.argmin(scores).item())
    fast_top1 = 0

    debug: Dict[str, Any] = {
        "enabled": bool(config.enabled),
        "raw_selected_local": selected,
        "selected_local": selected,
        "accepted": True,
        "reason": "accepted",
        "student_margin": 0.0,
        "fast_loss_regret": 0.0,
        "fast_loss_regret_norm": 0.0,
    }

    if not config.enabled or selected == fast_top1:
        return selected, debug

    sorted_scores = torch.sort(scores).values
    margin = float(sorted_scores[1] - sorted_scores[0]) if len(sorted_scores) > 1 else float("inf")
    regret = float(fast[selected] - fast[fast_top1])
    regret_norm = regret / float(torch.std(fast).clamp_min(1e-6))

    debug.update(
        {
            "student_margin": margin,
            "fast_loss_regret": regret,
            "fast_loss_regret_norm": regret_norm,
        }
    )

    if margin < float(config.margin_threshold):
        debug.update({"accepted": False, "reason": "student_margin"})
        return fast_top1, debug

    if regret > float(config.max_fast_loss_regret):
        debug.update({"accepted": False, "reason": "fast_loss_regret"})
        return fast_top1, debug

    if regret_norm > float(config.max_fast_loss_regret_norm):
        debug.update({"accepted": False, "reason": "fast_loss_regret_norm"})
        return fast_top1, debug

    return selected, debug
