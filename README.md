# RL 2026 Final Project: Progress-Shaped Leave-One-Out Policy Optimization for Agent-Based Robotic Planning

**Authors:** 王立航 (260010245), 黄睿 (260010023)

This repository contains the core RL modifications, dual-GPU replicated-LoRA training pipeline, simulator milestone probe, configuration files, and experimental summaries for our PhD Reinforcement Learning final project on **LIBERO-Spatial** manipulation using a **Qwen3.5-9B** VLM planner.

## Overview

In small-group ($K = 2$) critic-free RL (RLOO) for multi-turn VLM robotic planners, sparse binary terminal rewards ($S \in \{0, 1\}$) collapse to zero advantage whenever both attempts fail. We augment terminal success with two latched, simulator-grounded MuJoCo milestones ($M \in \{0, 1, 2\}$):
- **Milestone 1 (`bowl_lifted`)**: target bowl elevated $\ge 3.0\,\text{cm}$ above reset height ($+0.1$).
- **Milestone 2 (`bowl_over_plate`)**: after lifting, bowl within $5.0\,\text{cm}$ horizontally and $\ge 1.5\,\text{cm}$ vertically above plate center ($+0.1$).

Combined with unnormalized pairwise RLOO, uniform episode-mean turn weighting, asymmetric Dual-Clip PPO ($\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28, c=3.0$), detached Truncated Importance Sampling ($\text{cap}=2.0$), and dual-H100 replicated LoRA ($r=8, \alpha=16$, $0.0118\%$ trainable parameters), our seed-matched offline binary-rescoring counterfactual confirms a **$5.0\times$ increase in usable training signal** ($5/8$ vs. $1/8$ active groups; $20$ vs. $4$ trainable turns) across 16 training episodes.

## Repository Structure

```text
RL_2026_FinalProject/
├── configs/
│   └── progress.yaml                         # Rollout, vLLM, RLOO, and training configuration
├── src/
│   ├── reward/
│   │   └── course_progress.py                # Latched BowlProgress MuJoCo milestone probe
│   └── rl/
│       ├── rl_loss.py                        # Per-token Dual-Clip PPO + detached TIS loss
│       ├── build_round.py                    # Pairwise RLOO advantage & deterministic turn sampling
│       └── adapters/
│           └── rpent_libero.py               # LIBERO-PRO transcript parser & post-success filter
├── scripts/
│   ├── progress2/
│   │   ├── start.sh                          # 3-stage launcher (CPU check -> NCCL -> 2-GPU train)
│   │   ├── run.sh                            # Environment wrapper
│   │   ├── experiment.py                     # Dual-H100 rollout & LoRA update orchestrator
│   │   ├── train_lora.py                     # Replicated-LoRA DDP trainer with chunked LM-head CE
│   │   ├── distributed_lora.py               # NCCL LoRA broadcast & weighted gradient averaging
│   │   └── check_result.py                   # Read-only acceptance & numerical audit script
│   └── reward_experiment/
│       └── reward_experiment.py              # 4-GPU matched binary vs. progress ablation harness
├── results/
│   ├── summary.json                          # End-to-end training & held-out validation summary
│   ├── manifest.json                         # Run configuration & integrity manifest
│   ├── round-1/                              # Round 1 (init 13) stats, Gate-B/PPO logs, update summary
│   ├── round-2/                              # Round 2 (init 14) stats, Gate-B/PPO logs, update summary
│   └── offline_binary_rescoring/             # Seed-matched binary counterfactual rescoring stats
└── checkpoints/
    └── SOURCE.txt                            # Upstream SFT step 563 checkpoint provenance
```

## Official Models & Upstream References

- **Base VLM:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- **Initialized SFT Checkpoint (Step 563):** [ciciciciliu/AgenticRoboRL-Qwen3.5-9B](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B) (`sft/` subfolder)
- **Upstream Framework & Paper:** [L-CodingSpace/AgenticRoboRL](https://github.com/L-CodingSpace/AgenticRoboRL) | [arXiv:2610.28589](https://arxiv.org/abs/2610.28589)

## Key Empirical Summary

| Metric | Binary Terminal Only (Offline) | Progress Reward ($R = S + 0.1M$) |
| :--- | :---: | :---: |
| Round 1 Active Groups / Turns | 1/4 groups (4 turns) | **4/4 groups (16 turns)** |
| Round 2 Active Groups / Turns | 0/4 groups (0 turns) | **1/4 groups (4 turns)** |
| Total Active Groups / Turns | 1/8 groups (4 turns) | **5/8 groups (20 turns, 5.0×)** |
| Executed Dual-GPU Optimizer Steps | — | **3 steps** (Gate-A errors: 0) |
| Held-Out Validation (Init 46) | — | **1/4 solved**, **2/4 full milestones** |
