# Reasoning Without Better Prediction

**A Controlled Audit of Reinforcement Learning and Positional Encoding in Language Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24839328.svg)](https://doi.org/10.5281/zenodo.24839328)

**Author:** Simone Suma  
**Preprint (Zenodo):** [doi.org/10.5281/zenodo.24839328](https://doi.org/10.5281/zenodo.24839328) · **Local PDF:** [`paper/main.pdf`](paper/main.pdf) · **LaTeX source:** [`paper/main.tex`](paper/main.tex)

---

## Overview

Does reinforcement learning (RL) for reasoning improve a language model's general next-token predictive distribution on unrelated unseen text, or do benchmark gains reflect policy sharpening without better compression?

This repository contains the frozen experimental protocol, training and evaluation code, analytical FLOP ledger, statistical audit pipeline, archived JSON evidence, figure-generation scripts, and LaTeX source for our controlled audit on the open [`IFM/K2-Horizon-0.9B`](https://huggingface.co/IFM/K2-Horizon-0.9B) checkpoint lineage.

### Key Findings

| Experiment | Comparison / Condition | Primary Prose Δlog-PPL (nats) | Secondary Technical Δlog-PPL (nats) | Reasoning / Key Takeaway |
| --- | --- | :---: | :---: | --- |
| **Phase I (Native)** | `mid_2_47684` (default RoPE) → `rl_math1` (YaRN) | `-0.20880` | `-0.02592` | Apparent gain confounded by an undocumented `default → YaRN` RoPE switch |
| **Phase I (Matched YaRN)** | `mid_2_47684` (YaRN) → `rl_math1` (YaRN) | **`-0.00087`** `[-0.00297, +0.00125]` | **`+0.00401`** `[+0.00275, +0.00534]` | **99.6% of prose gap is RoPE**; both domains inside `±0.01`-nat equivalence band while OOD few-shot CoT rises **`66.7% → 81.7%`** (`+15.0 pp`) on the exact same weights |
| **Phase I (CoT Eval)** | Inline `<think>...</think>` vs. prompt-matched empty thought (1,000 pos., 3 seeds) | `+1.41` to `+1.83` (overall) | `DiD_cot128` (`rl_math1`): `+0.1854` (`p_Holm = 0.0012`) | Zero-retraining inline CoT worsens next-token NLL at `3.1–3.3×` inference FLOPs |
| **Phase II (Confirmatory, `3.0×10¹⁵` FLOPs)** | Pure binary GRPO (`M2`) vs. `M0` (3 seeds) | `+0.02070` (`df=2` CI `[-0.02825, +0.06964]`) | `+0.03208` (`df=2` CI `[+0.00388, +0.06028]`) | Worsens prose in all 3 seeds with high seed variance; OOD reasoning drops `63.3% → 33.3%` strict |
| **Phase II (Exploratory RLP, `lr=1e-6`)** | Pure-RL RLP (`M5`) / RLP + Doc-CE (`M6`) vs. `M0` (3 seeds) | `M5: +0.00008` · `M6: -0.00111` | `M5: +0.00069` · `M6: -0.00116` | Both remain strictly inside `±0.01`-nat equivalence band while preserving `Pass@16` (`91.7%–94.4%`) |

---

## Repository Structure

```text
├── configs/
│   ├── requirements-preflight.txt   # Pinned inference & training dependencies
│   └── sources.json                 # Pinned HuggingFace & dataset commit hashes
├── docs/
│   ├── PROTOCOL.md                  # Pre-registered experimental protocol (1 Dec 2026)
│   ├── PHASE_I.md                   # Phase I corpus intake, RoPE audit & reasoning commands
│   ├── PHASE_II.md                  # Phase II compute-matched training (M0-M6) details
│   └── LITERATURE.md                # Targeted literature review
├── evidence/                        # Archived digest-only manifests, metrics & audit JSONs
│   ├── final_scientific_audit.json  # Complete statistical & FLOP-ledger verification
│   ├── phase1_primary_benchmark.json
│   ├── phase1_primary_decomposition.json
│   ├── phase1_secondary_benchmark.json
│   ├── phase1_reasoning_benchmark.json
│   ├── phase1_cot_predictive_results.json
│   ├── phase2_experiment_results.json
│   └── phase2_rlp_extension_results.json
├── artifacts/phase2/
│   ├── train.jsonl                  # 3,000 deterministic synthetic math training items
│   └── val.jsonl                    # 60 deterministic synthetic math validation items
├── notebooks/                       # End-to-end Colab/GPU notebooks (00 through 09)
├── paper/
│   ├── main.pdf                     # Compiled preprint
│   ├── main.tex                     # LaTeX manuscript source
│   ├── references.bib               # Bibliography
│   ├── iclr_arxiv.sty               # ArXiv/ICLR-style layout package
│   └── figures/                     # Publication vector PDFs & PNGs
├── scripts/                         # Evaluation, training, FLOP ledger, audit & plotting code
└── tests/                           # 35 unit tests covering math, verifiers, FLOPs & stats
```

---

## Quick Start (Offline Verification — CPU Only)

All unit tests, statistical audit checks, and paper figures can be reproduced offline in seconds without downloading model weights or raw third-party corpora.

### 1. Run the Unit Test Suite (35 tests)

```bash
python3 -m unittest discover -s tests -v
```

*(Requires `torch`, `pyarrow`, and `tokenizers` for full test coverage; install pinned packages via `pip install -r configs/requirements-preflight.txt`.)*

### 2. Re-run the Statistical & FLOP-Ledger Audit

```bash
python3 -m scripts.run_final_scientific_audit
```

This verifies SHA-256 artifact bindings across archived runs, recomputes exact analytical model FLOP parity across `M1–M6`, separates within-checkpoint document cluster-bootstrap uncertainty from exact cross-seed Student-$t$ ($df=2$) inference, and applies Holm–Bonferroni multiple-comparison corrections.

### 3. Regenerate Paper Figures

```bash
python3 scripts/make_paper_figures.py
```

Reads directly from `evidence/*.json` and outputs vector PDFs and high-resolution PNGs into `paper/figures/` (requires `matplotlib` and `numpy`).

---

## Running Full GPU Experiments

All GPU experiments require a native-BF16 CUDA GPU (tested on NVIDIA L4 24 GiB and A100 40/80 GiB) with the dependencies in `configs/requirements-preflight.txt`.

### Phase I: Crossed-RoPE Audit, Secondary Domains, Reasoning & CoT

```bash
# 1. Verify pinned HuggingFace metadata and tokenizer parity
python3 -m scripts.audit_sources --out artifacts/phase0/source_audit.json
python3 -m scripts.check_tokenizers --out artifacts/phase0/tokenizer_probe.json

# 2. Score frozen primary corpus (all 12 released tags + 2x2 crossed-RoPE focal grid)
python3 -m scripts.run_phase1_benchmark \
  --frozen-dir artifacts/phase1/frozen_primary \
  --out-dir artifacts/phase1/benchmark/run1 \
  --scope progression

# 3. Run 2x2 crossed-RoPE decomposition and outlet subgroup sensitivity
python3 -m scripts.analyze_phase1_primary \
  --bench-dir artifacts/phase1/benchmark/run1 \
  --out evidence/phase1_primary_decomposition.json

# 4. Score secondary technical domains (arXiv CC0 + GitHub OSS) and reasoning / Pass@16 / retention
python3 -m scripts.run_phase1_secondary --frozen-dir artifacts/phase1/frozen_secondary --out-dir artifacts/phase1/secondary/run1
python3 -m scripts.run_phase1_reasoning --suite evidence/phase1_reasoning_suite.json --out-dir artifacts/phase1/reasoning/run1 --passk-n 16

# 5. Exploratory zero-retraining inline CoT predictive evaluation
python3 -m scripts.run_phase1_cot_eval \
  --primary-dir artifacts/phase1/frozen_primary \
  --secondary-dir artifacts/phase1/frozen_secondary \
  --mode full --out-dir artifacts/phase1/cot_predictive_eval/run1
```

### Phase II: Compute-Matched Controlled Training (`M0–M4` and Exploratory `M5–M6`)

```bash
# Regenerate and verify the deterministic synthetic math pool (also committed in artifacts/phase2/)
python3 -m scripts.build_phase2_data

# Gate 3 pilot (mixed-group rate, FLOP parity, VRAM <= 85%, exact checkpoint resume parity)
python3 -m scripts.run_phase2_pilot --data-dir artifacts/phase2 --out-dir artifacts/phase2/pilot/run1

# Confirmatory 3-seed experiment (M0-M4 at 3.0e15 analytical model FLOPs/arm)
python3 -m scripts.run_phase2_experiment \
  --data-dir artifacts/phase2 \
  --primary-dir artifacts/phase1/frozen_primary \
  --secondary-dir artifacts/phase1/frozen_secondary \
  --suite evidence/phase1_reasoning_suite.json \
  --seeds 42 43 44 --target-flops 3.0e15 --lr 5e-6 \
  --out-dir artifacts/phase2/runs/run1

# Exploratory verifier-free RLP extension (M5 pure-RL, M6 RLP + document CE)
python3 -m scripts.run_phase2_rlp \
  --data-dir artifacts/phase2 \
  --primary-dir artifacts/phase1/frozen_primary \
  --secondary-dir artifacts/phase1/frozen_secondary \
  --suite evidence/phase1_reasoning_suite.json \
  --baseline-run-dir artifacts/phase2/runs/run1 \
  --mode full --arms M5 M6 --seeds 42 43 44 --target-flops 3.0e15 --lr 1e-6 \
  --out-dir artifacts/phase2/rlp_extension/run1
```

Equivalent end-to-end Google Colab notebooks are provided in [`notebooks/`](notebooks/).

---

## Corpus Licensing & Provenance

To respect third-party content licenses, raw prose and code texts from external sources (English Wikipedia `CC-BY-SA-4.0`, Global Voices `CC-BY-3.0`, EFF Deeplinks `CC-BY-4.0`, arXiv `CC0-1.0`, and permissive GitHub repositories) are **not** redistributed in this repository. Instead, `evidence/` contains full digest-only provenance manifests, revision permalinks, publication timestamps, and SHA-256 verification hashes alongside the intake and adjudication scripts (`scripts/prepare_phase1_corpus.py`, `scripts/bind_wikipedia_revisions.py`, `scripts/adjudicate_phase1_corpus.py`, `scripts/build_phase1_secondary_corpus.py`) needed to reconstruct the exact frozen cohorts.

The procedural mathematics evaluation suite (`evidence/phase1_reasoning_suite.json`) and Phase II training/validation pool (`artifacts/phase2/{train.jsonl,val.jsonl}`) are generated deterministically by our own scripts and included directly.

---

## Citation

If you find this audit or codebase useful, please cite:

```bibtex
@misc{suma2026reasoning,
  title     = {Reasoning Without Better Prediction: A Controlled Audit of Reinforcement Learning and Positional Encoding in Language Models},
  author    = {Simone Suma},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24839328},
  url       = {https://doi.org/10.5281/zenodo.24839328}
}
```

## License

Code and documentation in this repository are released under the [MIT License](LICENSE).
