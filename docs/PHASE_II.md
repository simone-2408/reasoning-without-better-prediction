# Phase II — Controlled Compute-Matched Training (`M0–M4`)

Phase II tests the causal hypotheses **H1**, **H2**, and **H3** in [PROTOCOL.md](PROTOCOL.md) by training four compute-matched arms from the exact pinned `pretrain_600000` initialization (`78aadbb59cd1aabaf29f549a9f0d2bf119411ba8`, `1,078,285,824` parameters, default RoPE) using identical full-parameter BF16 autocast + FP32 master weights + gradient checkpointing and an itemized analytical FLOP ledger.

## Experimental Arms

| Arm | Regime | Inputs & Loss | Oracle / Gold Tokens |
| --- | --- | --- | --- |
| **M0** | Baseline | Exact `pretrain_600000`, zero additional optimization | None |
| **M1** | CPT | Plain problem + verified step-by-step derivation + `FINAL: <int>` documents; shifted CE over **all** tokens | Full derivation + answer |
| **M2** | Pure RLVR (GRPO) | Same problem IDs & 3-shot `raw_cot` prompt framing; `G=8` on-policy rollouts, strict binary exact-integer verifier, unbiased Schulman KL (`β=0.04`) to frozen `pretrain_600000`. **No prior SFT.** | 1-bit verifier only (`0` gold bytes in updates) |
| **M3** | Hybrid (`M1 → M2`) | Half total FLOP budget in `M1` → full AdamW optimizer reset & GRPO reference policy updated to end-of-`M1` weights → half total FLOP budget in `M2` | Half CPT + half 1-bit verifier |
| **M4** | Masked SFT | Same problem IDs & verified derivation + `FINAL: <int>` targets as `M1`, prefixed with the exact `M2` 3-shot prompt; shifted CE masked strictly on prompt tokens | Full derivation + answer |

## Shared Problem Pool & Disjointness

Generated deterministically by `scripts/build_phase2_data.py` and hash-pinned in `evidence/phase2_pool_manifest.json`:
- **3,000 unique training items** (`train.jsonl`, SHA-256 `4c9dcdb1d21cc15d320f6be46e0a1d2ae148e7ac9593712f26ad4509bed85d11`) and **60 validation items** (`val.jsonl`, SHA-256 `0de963335f1713a4a870d3d062fd59e5193dfd78f36e74347345dbe754a5125d`), interleaved evenly across the three ID families (`multi_step_arithmetic`, `linear_equation`, `modular_arithmetic`).
- Strictly disjoint from all Phase I evaluation items (`calibration_val`, `test_id`, `test_ood`, `few_shot_examples`). All three OOD families (`gcd_lcm`, `combinatorics_counting`, `sequence_and_base`) remain 100% unseen during Phase II training.
- Calibrated to medium-hard integer difficulty based on Phase I `pretrain_600000` baseline diagnostics so GRPO avoids both zero-reward sparsity and 100% saturation.

## Compute Accounting & Hardware Envelope

`scripts/phase2_flop_ledger.py` computes exact `K2HorizonForCausalLM` analytical FLOPs (`1.959 GFLOP/token` linear forward + exact causal attention + KV-cached decode + `4×` forward with gradient checkpointing) and stops each arm when `total_model_flops >= target_flops`, ensuring `<= 5%` spread across `M1–M4`. On GPUs with `< 32 GiB` VRAM (e.g., NVIDIA L4 24 GiB), the frozen BF16 GRPO reference model is CPU-staged and moved to GPU only during no-grad reference scoring while gradients are `None`, keeping peak VRAM comfortably below the 85% gate.

## Evaluation Cohorts

- **Input-isolated frozen cohorts:** Phase I frozen primary prose (267 verified Wiki/News docs), frozen secondary domains (420 verified arXiv/GitHub OSS docs), and frozen reasoning + Pass@k + retention suite (`evidence/phase1_reasoning_suite.json`). None of these texts enter Phase II training.
- **Prospective post-production cohort:** If strict post-training chronology is required after final model completion, apply the identical frozen collection rules to newly published post-completion articles.

## Gate 3 Pilot Execution

Before locking the full Phase II compute budget, run **[Notebook 06](../notebooks/06_phase2_pilot.ipynb)** on a native-BF16 GPU (L4, A100, H100, or G4):
1. Verifies `train.jsonl`/`val.jsonl` SHA-256 parity against `evidence/phase2_pool_manifest.json`.
2. Scans all 60 `val.jsonl` items with `pretrain_600000` (`G=8`) and checks Gate 3 **`mixed_group_rate >= 20%`**.
3. Runs a bounded pilot (`1.5e14` FLOPs per arm) across `M1`, `M2`, `M3`, and `M4`, verifying finite losses/gradients, `peak_vram <= 85%`, and empirical TFLOP/s per arm.
4. Verifies cross-session local-SSD checkpoint save/reload resume parity (`max_weight_abs_diff <= 1e-5`, `loss_diff <= 1e-5`).

```bash
python3 -u -m scripts.build_phase2_data
python3 -u -m scripts.run_phase2_pilot --data-dir artifacts/phase2
python3 -u -m scripts.run_phase2_experiment \
  --data-dir artifacts/phase2 \
  --primary-dir artifacts/phase1/frozen_primary \
  --secondary-dir artifacts/phase1/frozen_secondary \
  --suite evidence/phase1_reasoning_suite.json
```

## Final Compute-Matched Execution (Notebook 07)

After Gate 3 Pilot verification (`evidence/phase2_pilot_l4_v1.json`: `73.3%` mixed groups, `0.0` bitwise-exact resume parity, `AdamW(fused=True)` fix eliminating the ~4 GiB `foreach` VRAM spike), execute the unified final **[Notebook 07](../notebooks/07_phase2_train_and_eval.ipynb)**:
- Startup Gate 3 `fused=True` VRAM check (`<= 85%` capacity), then shared `M0` evaluation, then per-seed (`[42, 43, 44]`) `M1–M4` training at locked `target_flops = 3.0e15`, `lr = 5e-6`, `grpo_temp = 0.8`, `kl_beta = 0.04` with immediate BF16 evaluation on all frozen corpora/suites and automatic paired bootstrap + Holm-Bonferroni `{H1, H2}` reporting. Fully resumable per `(seed, arm)`.

## Exploratory Post-Hoc Extension: `M5` (Pure-RL RLP) & `M6` (RLP + Supervised NTP)

Registered separately **after** completing and archiving the frozen `M0–M4` Phase II protocol (`evidence/phase2_experiment_results.json`), without modifying or invalidating any original Phase II artifact or result. Investigates whether the primary NLL degradation in `M2` is specific to sparse binary RLVR rewards rather than RL in general, and isolates pure RL from supervised next-token likelihood updates.

### Primary-Source Verification
Direct inspection of `arXiv:2510.01265` (Hatamizadeh et al., ICLR 2026) and `https://github.com/NVlabs/RLP` confirmed two essential methodological facts:
1. **`NVlabs/RLP` currently hosts no training code** (README states *"Code will be released soon!"*; only the PDF is committed). We therefore implement Algorithm 1 faithfully from Section 2.1–2.4 and Appendix 10 on top of our audited Phase II FLOP-matched engine (`scripts/phase2_rlp.py`).
2. **Official RLP (`arXiv:2510.01265`, Section 2.4) is already 100% pure RL:** *"Our training does not include the standard next-token loss in equation 1. Instead, we optimize only the information-gain objective ... Gradients are applied only to the thought tokens; $r(c_t)$ is treated as a constant."* Table S.8 reports thought-conditioned PPL after post-training, not unprompted raw teacher-forced NLL without CoT.

### Exploratory Arms (Matched Data, Init, Seeds, FLOPs, and Eval)

| Arm | Loss Objective | Supervised NTP CE? | What It Isolates |
| --- | --- | --- | --- |
| **`M5`** | Official RLP Algorithm 1: pure-RL Eq. 8 policy gradient on `<think>...</think>` tokens only, dense reward $r(c_t) = \log p_\theta(x_t \mid x_{<t}, c_t) - \log \bar{p}_\phi(x_t \mid x_{<t})$, FP32 CPU EMA ($\tau=0.999$), unbiased Eq. 7 advantage $A^{(i)} = \frac{G}{G-1}(r^{(i)} - \bar{r})$, $\beta=0$ | **No** (`gold_answer_bytes = 0` in updates) | Pure RL reward objective (`M5` vs `M2` RLVR) and pure predictive RL vs CPT (`M5` vs `M1`) on identical data |
| **`M6`** | Joint `L_RLP_thought + L_doc_CE` on the same document (same thought rollouts & EMA baseline as `M5`, plus document shifted CE matching `M1`) | **Yes** (matched document CE) | Marginal contribution of adding supervised NTP likelihood updates on top of pure-RL RLP (`M6` vs `M5`) at matched `3.0e15` FLOPs |

Both `M5` and `M6` use the exact same `pretrain_600000` checkpoint, exact same `artifacts/phase2/train.jsonl` corpus (eliminating data-distribution confounds against `M1–M4`), exact same `3.0e15` FLOP budget (charging rollout prefill, batched decode, EMA forward, reasoned-predictor forward, and train passes in `scripts/phase2_flop_ledger.py`), exact same 3 seeds (`42, 43, 44`), and exact same frozen unprompted teacher-forced NLL + reasoning + Pass@16 + retention evaluation.

**Methodological limitations:** (i) post-hoc exploratory status (unadjusted exploratory p-values alongside frozen confirmatory `M0–M4`); (ii) single 0.9B base model and `3.0e15` FLOP scale using the Phase II math pool (controlling data distribution vs `M1–M4`, rather than 1B+ general web pretraining tokens); (iii) 2-shot raw `<think>` elicitation prefix required for base `pretrain_600000` without prior SFT.

Execute via **[Notebook 08](../notebooks/08_phase2_rlp_extension.ipynb)**, starting in `mode = 'pilot'` (~6–8 min on L4) before running `mode = 'full'`.
