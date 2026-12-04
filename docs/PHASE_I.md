# Phase I implementation and source intake

The primary Phase I comparison remains observational. It measures the change in unrelated-domain log-perplexity from `mid_2_47684` to `rl_math1` on the same held-out documents. The full checkpoint progression and RoPE sensitivity use the protocol in `PROTOCOL.md`.

## Intake and admission

`evidence/phase1_wikipedia_intake.json` extends the deterministic Wikipedia origin sample. An earliest visible mainspace revision with matching metadata supplies date evidence. Confirm that the exact ingested text can be tied to a source version and that the document does not reproduce prior writing. A matching timestamp alone supplies neither of those facts. The audit resumes the same ordered set with `--retry-errors` and stops on HTTP 429. Use only a recorded cooldown before retrying.

`evidence/phase1_news_inventory.json` captures 136 records from the Global Voices WordPress archive for the proposed September 19 to November 30 window. One item's last recorded modification precedes the cutoff and it cannot be admitted under the strict policy. Resolve first publication, translations, republication and per-item attribution for the remaining records. Hold BBC items outside scoring pending authorization. [Global Voices republishing guidelines](https://globalvoices.org/about/global-voices-attribution-policy/)

The primary corpus freezer consumes JSONL review records. Every row must have `id`, `domain` and `provenance_status`. Use the domains `wikipedia_english` and `open_news`. Leave unverified candidates pending. A verified row additionally requires `source_cluster`, `source_url`, `source_revision`, `publication_date`, `publication_evidence`, `license`, `license_evidence`, `attribution` and the exact `text`. Supply UTC or offset-aware timestamps, source-specific stable cluster identifiers, and public HTTPS evidence links. The `verified` status records a completed source review. The freezer validates the record format and does not infer a review from a timestamp or an archive listing.

The policy admits only records strictly later than the cutoff. Use canonical article URLs in `source_url` and store permalink revisions in the source evidence. The freezer excludes the reserved 18-page Wikipedia validation sample by canonical source ID. It removes repeated source clusters and NFC/whitespace-normalized exact duplicates across both domains. It also checks exact overlap of casefolded five-word shingles, with a threshold of 20 shared shingles and either 0.80 Jaccard or 0.85 shorter-document containment. Representatives follow domain order and then stable record ID. These thresholds apply to primary prose. Future code-domain screening uses different lexical units, and public K2 training corpus overlap remains a separate audit.

```bash
python3 -m scripts.freeze_phase1_corpus \
  --reviewed /path/to/phase1_reviewed.jsonl \
  --cutoff 2026-09-19T00:00:00Z \
  --out-dir artifacts/phase1/frozen_primary
```

The command writes `documents.jsonl` and a matching digest manifest only when both primary domains have at least 100 eligible source clusters. Keep source text artifacts out of Git. The evidence files in Git contain provenance metadata only.

Use the [corpus preparation notebook](../notebooks/03b_phase1_prepare_corpus.ipynb) on CPU before the first scoring run. It reads a digest-only candidate registry from the pinned benchmark, retains the first 140-title prefix in a 220-title sample, and resumes already saved Wikipedia evidence. It captures the revision wikitext fingerprint and emits separate evidence for cues in visible article text and captions. Each run retains progress after a source error and queries at most 110 new Wikipedia records in series. The news archive query stays within the fixed 136-item inventory.

The notebook writes `status.json` and two source review queues under `artifacts/phase1/corpus_intake/`. A source-text capture or absence of reuse cues leaves the row pending. Supply reviewed records in `artifacts/phase1/corpus_intake/reviewed.jsonl` after linking exact scored text to the source version and verifying its origin and rights. Once both domains meet the admission floor, the notebook calls the freezer and validates the resulting manifest before printing `READY FOR BENCHMARK`.

Primary corpus adjudication is now frozen (`artifacts/phase1/frozen_primary/`): `scripts/check_wikipedia_creation_log.py` matched all 220 deterministic Wikipedia candidates, `scripts/bind_wikipedia_revisions.py` verified first-revision identity, screened translations/imports/drafts/`{{Free-content attribution}}`, and computed first-revision 5-gram containment, and `scripts/adjudicate_phase1_corpus.py` combined 109 verified `wikipedia_english` (`CC-BY-SA-4.0`) documents with 158 verified `open_news` documents (87 original Global Voices `CC-BY-3.0` + 71 original EFF Deeplinks `CC-BY-4.0` over the identical September 19–November 30, 2026 window). The frozen manifest SHA-256 is `859bd9015746dd7826a61b4b8f1f5da3c96d65fbd9ea7ace11368a75ccad4442` (`documents.jsonl` SHA-256 `f41f05405fc3bf4ed83532c042c1713d6b3421e537a6ce496031e547a1e7cd11`). All 267 frozen documents passed 4-stage K2 tokenizer ID parity with zero added-token collisions (`300,932` scored tokens; `266/267` [99.6%] exact scored-byte alignment; see `evidence/phase1_frozen_tokenizer_check.json`).

```bash
python3 -m scripts.prepare_phase1_corpus --build-index /path/to/primary.parquet
python3 -m scripts.prepare_phase1_corpus --out-dir artifacts/phase1/corpus_intake
python3 -m scripts.adjudicate_phase1_corpus \
  --parquet /path/to/primary.parquet \
  --capture-dir artifacts/phase1/source_capture/20261201 \
  --out-reviewed artifacts/phase1/corpus_intake/reviewed.jsonl
```

## Likelihood evaluator

```bash
python3 -m scripts.score_raw_nll \
  --manifest artifacts/phase1/frozen_primary/manifest.json \
  --corpus artifacts/phase1/frozen_primary/documents.jsonl \
  --checkpoint mid_2_47684 \
  --out artifacts/phase1/mid_2_47684_nll.jsonl
```

The scorer checks frozen input bytes and per-document digests before touching CUDA or requesting weights. It checks the immutable checkpoint and tokenizer fingerprints, uses the single audited tokenizer, and requires native BF16. The first window scores positions 1 through its end minus one. Later windows use preceding tokens as context and score only the target positions that have not yet been counted. A short last window starts late enough to retain up to the configured context. Logit reduction uses FP32 cross-entropy and stores summed NLL, token counts, and the number of provably aligned UTF-8 bytes. Where the unscored first token and scored suffix cannot reconstruct the source exactly, the byte count is absent and the token estimate remains available. Record byte coverage when producing aggregates. The complete result is published after all documents succeed. A `.partial` file indicates an interrupted run and stays separate from a complete result. [Transformers fixed-length perplexity protocol](https://huggingface.co/docs/transformers/perplexity)

Validation covers the window math, an independent small causal reference, UTF-8 coverage, source admission and exact input bytes on CPU. Four hash-verified tokenizers produced identical IDs for 18 held-out Wikipedia `content` rows, and all 18 admitted exact scored-byte alignment with the canonical tokenizer. The L4 CUDA parity run matched native K2 masked loss at 29 scored positions per checkpoint under the single-window and overlapping-window settings, with maximum absolute NLL-sum difference 5.7221e-6. [Tokenization output](../evidence/phase1_tokenizer_validation.json) · [L4 parity output](../evidence/phase1_l4_evaluator_parity.json) · [L4 parity notebook](../notebooks/02_phase1_evaluation.ipynb)

Run the parity probe in the existing BF16 Colab environment with the pinned Phase 0 packages and the project directory mounted. It compares single-window and overlapping-window scores against the model's native masked loss.

```bash
python3 -u -m scripts.check_phase1_cuda --out artifacts/phase1/evaluator_parity.json
```

Once paired scoring results exist, use `python3 -m scripts.summarize_phase1 --before /path/to/mid_nll.jsonl --after /path/to/math_nll.jsonl --out artifacts/phase1/focal_summary.json`. The summarizer checks matched documents, manifests, tokenizer fingerprints and scoring settings. It reports per-domain and token-weighted perplexity, byte-aligned BPB and paired 95% intervals for domain-balanced and token-weighted ΔNLL. The default 10,000 bootstrap draws resample source clusters within domains under seed 42. The intervals reflect uncertainty across the admitted documents.

## Combined L4 session

Select NVIDIA L4 with standard host RAM, choose **Runtime → Run all**, and authorize Drive mounting when prompted. One runtime shares the dependency install and model download cache. In a separate environment with the pinned packages installed, the corresponding command is below. [Combined Colab notebook](../notebooks/03_phase1_l4_session.ipynb)

```bash
python3 -u -m scripts.run_phase1_l4_session \
  --frozen-dir artifacts/phase1/frozen_primary \
  --out-dir artifacts/phase1/sessions/local-l4-run
```

The session loads each combination of focal weights and released RoPE configurations, sequentially in BF16. It checks that configurations using the same RoPE donor instantiate the same rotary frequencies and compares explicit and native masked NLL on a synthetic input long enough to slide at both 512 and 1024 tokens. Crossed variants change only the RoPE configuration. The likelihood evaluator uses unpadded sequences. The two native variants also run 16 deterministic synthetic integer problems with greedy decoding and matching 96-token budgets for direct and brief-reasoning prompts. Report format compliance alongside exact-answer accuracy. This small pilot checks the generation and verification path. The final held-out reasoning suite and Pass@k require separate design and validation.

With an admitted frozen primary corpus, the same session scores all four configurations at context 1024 and stride 512 and produces paired native, fixed-mid-RoPE, and fixed-RL-RoPE summaries. If both corpus files are absent, it runs the diagnostics and records `awaiting_frozen_corpus`. A partial or invalid corpus fails before model weights are loaded. The Colab run writes a timestamped log and result directory under `artifacts/phase1/sessions/` in Drive. A successful session has a `complete.json` report and four window validation outputs.

The completed L4 run passed eight comparisons at 1,399 scored positions each. Maximum loss-sum discrepancy was 3.4190e-6 and peak allocated VRAM was 2.758 GiB. The synthetic direct and brief-reasoning prompts both returned zero completions in the required format, and all 64 reached the token cap. Some responses contained the correct calculation. Treat this as a prompt and termination diagnostic and calibrate a revised format on fresh validation tasks. [Verified L4 run](../evidence/phase1_l4_session.json)

## Primary document benchmark

The next notebook rechecks the frozen corpus on CPU before any model download. It scores the three focal contrasts and, in default `progression` scope, all 12 named checkpoint tags on the same document bytes. Use `focal` scope for the four focal configurations. Full progression downloads up to roughly 26 GB of weights into the runtime cache. Each model is released before loading the next. Completed score files can be resumed from the same output directory after verifying their provenance and protocol fields. The log records per-configuration elapsed time and peak allocated CUDA memory. [Primary benchmark notebook](../notebooks/04_phase1_benchmark.ipynb)

```bash
python3 -m scripts.run_phase1_benchmark --frozen-dir artifacts/phase1/frozen_primary
python3 -u -m scripts.run_phase1_benchmark \
  --frozen-dir artifacts/phase1/frozen_primary \
  --out-dir artifacts/phase1/benchmark/local-l4-run --scope progression
python3 -m scripts.analyze_phase1_primary \
  --bench-dir /path/to/benchmark/run \
  --out evidence/phase1_primary_decomposition.json
```

## Secondary domains and calibrated reasoning / Pass@k / retention

To test whether mathematical RLVR and subsequent code/STEM RL stages generalize across closer technical domains and held-out reasoning without forgetting factual knowledge, two additional frozen artifacts were audited and verified on CPU before GPU execution:

1. **Frozen secondary corpus (`artifacts/phase1/frozen_secondary/`, manifest `734f60733b073cc48a670a3ce08c54b039fd010c11d6ddf510fd0860e918a205`)**: 420 strictly post-cutoff documents (`295,353` scored tokens, 420/420 exact byte alignment, zero exact/near duplicates within secondary or against primary):
   - **arXiv `CC0-1.0` (`Fresh Text 2026-10`)**: 100 `arxiv_math`, 100 `arxiv_cs`, 100 `arxiv_physics`, each `v1` publication timestamp independently verified `> 2026-09-19T00:00:00Z` via the official arXiv Atom API.
   - **GitHub open-source code (`UncheatableEval-2026-10`)**: 40 `github_python`, 40 `github_cpp`, 40 `github_javascript` from 120 distinct non-fork, non-template repositories with explicit OSS license badges verified on GitHub and complete file-commit `.atom` histories confirming earliest file creation strictly `> 2026-09-19T00:00:00Z`. Scored strictly as raw UTF-8 text (never executed).
2. **Frozen held-out reasoning, Pass@k, and retention suite (`evidence/phase1_reasoning_suite.json`, SHA-256 `c33c2bd77d9f52fbefc6d3f7236895bb12b1f5ce13d2fcb2c3cfec8d2825ebed`)**:
   - `calibration_val`: 24 problems (6 families × 2 difficulties × 2 items, seed `2026120101`).
   - `test_id`: 60 problems across 3 ID families (`multi_step_arithmetic`, `linear_equation`, `modular_arithmetic`, 2 bands × 2 surface templates, seed `2026120102`).
   - `test_ood`: 60 problems across 3 disjoint OOD families (`gcd_lcm`, `combinatorics_counting`, `sequence_and_base`, 2 bands × 2 surface templates, seed `2026120103`).
   - `passk_subset`: 48 balanced ID/OOD items evaluated stochastically (`n=16`, `k ∈ {1, 4, 8, 16}`, `temperature=0.6`, `top_p=0.95`) plus fixed-total-token budget curves (`128..4096`).
   - `retention_mcq`: 40 verified non-math 4-choice factual items scored via exact log-likelihood (both single-letter and length-normalized full-choice).
   - Multi-mode prompts (`raw_direct`, `raw_cot`, native K2 `chat_think` preserving `</ifm|think_faster>`), per-sequence stopping criteria, and dual strict + relaxed answer extraction. Evaluated on `pretrain_600000`, `mid_2_47684` (with `rl_math1` YaRN RoPE to eliminate the RoPE confound), `rl_math1`, `rl_math2b`, and `rl-mopd_249`.

Execute both blocks sequentially and resumably on NVIDIA L4 (standard host RAM) via [Phase I completion notebook 05](../notebooks/05_phase1_reasoning_and_secondary.ipynb):

```bash
python3 -u -m scripts.run_phase1_secondary --frozen-dir artifacts/phase1/frozen_secondary
python3 -u -m scripts.run_phase1_reasoning --suite evidence/phase1_reasoning_suite.json
```
