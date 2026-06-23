# RRT2W

RRT2W is a clean extraction of the current promoted T2W algorithm from the NWM
workspace. The repository keeps the original NWM/CDiT backbone frozen and adds a
few-step latent rerank student for resource-restricted planning.

## What T2W Is

T2W is not an action generator and not a B-series outcome planner. It is:

```text
CEM / planner candidates
  -> fast10 latent scoring
  -> top-M shortlist
  -> T2W CDiT-S/2 student, 10-step DDIM
  -> latent cosine score to goal latent
  -> finalsafe gate
  -> accept T2W candidate or fallback to fast top1
```

The student learns to approximate the frozen CDiT-S/2 teacher's 100-step
candidate ranking in latent space, using only a 10-step rollout at deployment.

## Distilled Labels

The T2W student is trained from frozen CDiT-S/2 teacher rollouts. The important
training labels are:

1. `teacher_final_latent`
2. `export_teacher_goal_cosine_loss`
3. `teacher_ranking`
4. `teacher_eps`
5. `teacher_pred_x0`
6. `x_next`
7. hard-negative proxy labels

The main ranking target is:

```text
score(candidate) = 1 - cosine(z_final(candidate), z_goal)
```

Lower is better. T2W learns candidate reranking, not real-world ATE/RPE/yaw
labels and not direct fast-top1 imitation.

## Current Main Result

Planner evaluation on RECON broad heldout, 64 rows x 3 seeds = 192 rows:

| Method | ATE | RPE | Pos | Yaw | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast only | 1.2903 | 0.2914 | 1.9955 | 0.2125 | 0.828s |
| diffusion rerank 10-step | 1.2820 | 0.2880 | 1.9759 | 0.2129 | 2.283s |
| T2V finalsafe | 1.2420 | 0.2856 | 1.9344 | 0.2190 | 0.899s |
| T2W no final gate | 1.2947 | 0.2966 | 2.0414 | 0.2440 | 0.911s |
| **T2W finalsafe** | **1.2377** | **0.2848** | **1.9272** | **0.2175** | **0.914s** |
| T2Y finalsafe | 1.2564 | 0.2879 | 1.9535 | 0.2226 | 0.899s |

Finalsafe statistics for T2W on this split:

```text
accepted: 44 / 192
fallback_to_fast: 148 / 192
main reject reason: fast_loss_regret_norm
```

This means T2W is currently best understood as a safety-gated rerank proposer:
it can improve the fast shortlist, but deployment quality comes from the hybrid
T2W + finalsafe fallback policy.

## Model Size

The promoted checkpoint uses the same CDiT-S/2 architecture as the teacher:

```text
parameters: 49,227,680
state_dict tensors: 219
teacher steps: 100
student steps: 10
```

The speedup is therefore mainly from reducing diffusion steps from 100 to 10,
not from reducing parameter count.

## Important Files

Clean T2W components:

- `rrt2w/t2w_planner_backend.py`: T2W rerank and finalsafe logic without B-series code.
- `scripts/model_distill/export_cdit_teacher_trajectories_bounded.py`: export frozen teacher labels.
- `scripts/model_distill/train_pa_fs_cdit_rank_aware_bounded.py`: train the 10-step T2W student.
- `scripts/model_distill/eval_pa_fs_rank_preservation.py`: offline rank preservation evaluation.
- `scripts/model_distill/validate_cdit_trajectory_schema.py`: trajectory dataset schema checks.

Compatibility runner:

- `planning_eval.py`: copied from the working NWM branch so the existing planner
  command line remains available. The clean algorithm surface is the `rrt2w/`
  package; historical B-series branches are not part of the promoted method.

## Required Artifacts

Large artifacts are intentionally not committed:

- base teacher checkpoint: `logs/nwm_cdit_s/checkpoints/0100000.pth.tar`
- T2W student checkpoint:
  `t2w_hardneg_6000step_traincand16_lr1e7_student.pt`
- T2W training source dataset:
  `t2o_bounded_trajectory_dataset.pt`
- planner evaluation raw outputs

In the audited Windows workspace, the T2W student checkpoint existed at:

```text
diagnostics/model_side_cdit_distill/server_boot_check/t2w_tmp_transfer/
  t2w_hardneg_6000step_traincand16_lr1e7_student.pt
```

The full T2W source dataset and raw T2X planner JSON/CSV outputs were referenced
by reports but were not present locally. They should be recovered from the
server or backup storage for full reproducibility.

## Training Command

The promoted T2W hard-negative run used:

```bash
python scripts/model_distill/train_pa_fs_cdit_rank_aware_bounded.py \
  --dataset path/to/t2o_bounded_trajectory_dataset.pt \
  --output-checkpoint path/to/t2w_hardneg_6000step_traincand16_lr1e7_student.pt \
  --summary path/to/train_summary.json \
  --max-train-steps 6000 \
  --lr 1e-7 \
  --train-candidate-count 16 \
  --split-mode group_hash \
  --split-group-key eval_index \
  --val-fraction 0.25 \
  --split-seed 20260613 \
  --hard-negative-weight 0.10 \
  --hard-negative-margin 0.005 \
  --hard-negative-teacher-regret-norm-threshold 0.25 \
  --hard-negative-yaw-abs-margin 0.02 \
  --hard-negative-yaw-smooth-margin 0.02 \
  --hard-negative-action-norm-margin 0.03 \
  --hard-negative-action-norm-ratio 1.05
```

## Planner Command Skeleton

```bash
python planning_eval.py \
  --exp config/nwm_cdit_s.yaml \
  --ckp 0100000 \
  --datasets recon \
  --planner_variant coarse_to_fine_latent \
  --score_mode latent_cosine \
  --fast_score_mode latent_cosine \
  --rerank_score_mode latent_cosine \
  --fast_diffusion_steps 10 \
  --rerank_diffusion_steps 10 \
  --rerank_top_m 4 \
  --topk 2 \
  --opt_steps 1 \
  --diffusion_steps 10 \
  --cem_update_space raw_sample \
  --planner_final_yaw_policy clip \
  --rerank_backend t2e_cdit_challenger \
  --t2e_cdit_checkpoint path/to/t2w_student.pt \
  --t2e_cdit_steps 10 \
  --t2e_cdit_teacher_steps 100 \
  --t2e_cdit_score_mode latent_cosine \
  --t2e_cdit_noise_seed 20260611 \
  --student_cem_update_mode student_score \
  --student_final_selection_safety_gate \
  --student_select_margin_threshold 0.000 \
  --student_select_max_fast_loss_regret_norm 0.25
```

## What Is Not Included In The Mainline

The following were intentionally left out of the clean method definition:

- B18 direct challenger
- B44/B48/B51 outcome student or planner gate
- T12/T14/T15 remediation branches
- old MLP student rerankers
- `identity_fast_loss`, `force_fast_rank`, and other diagnostic backends
- outcome-label data under B-series experiments

B51 may be used later as a separate rescue module after finalsafe rejection, but
that is not part of the current T2W mainline.
