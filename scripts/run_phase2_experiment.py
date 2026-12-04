"""Run the complete compute-matched Phase II experiment (M0-M4) with immediate evaluation and paired statistics."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from scripts.phase2_flop_ledger import ACCOUNTING_REVISION, load_pretrain_arch_config, relative_flop_spread
from scripts.phase2_trainer import (
    INIT_CHECKPOINT,
    clone_reference_model,
    load_pretrain_for_training,
    run_grpo_arm,
    run_supervised_arm,
    set_all_seeds,
    verify_phase2_pool,
)
from scripts.run_phase1_benchmark import require_corpus
from scripts.run_phase1_l4_session import CONTEXT, STRIDE, write_json
from scripts.run_phase1_reasoning import (
    COT_MAX_TOKENS,
    DIRECT_MAX_TOKENS,
    PASSK_SAMPLES,
    build_prompt,
    evaluate_retention_mcq,
    extract_relaxed,
    extract_strict,
    generate_one,
    summarize_greedy,
    summarize_passk,
    validate_suite,
)
from scripts.run_phase1_secondary import require_secondary_corpus
from scripts.score_raw_nll import ROOT, load_k2, score_documents
from scripts.summarize_phase1 import load_rows, paired_clusters, summarize, totals

DEFAULT_TARGET_FLOPS = 3.0e15
DEFAULT_LR = 5e-6
DEFAULT_GRAD_ACCUM = 4
DEFAULT_GROUP_SIZE = 8
DEFAULT_GRPO_TEMP = 0.8
DEFAULT_GRPO_TOP_P = 0.95
DEFAULT_KL_BETA = 0.04
DEFAULT_MAX_NEW_TOKENS = 256
ARMS_ORDER = ('M1', 'M2', 'M3', 'M4')
MAX_VRAM_FRACTION = 0.85
MAX_FLOP_SPREAD = 0.05
SMOKE_UPDATES = 2
SMOKE_GROUP_LIMIT = 8


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_bootstrap_pvalue(before_rows, after_rows, *, draws=10_000, seed=42):
    """Two-sided stratified cluster-bootstrap p-value for domain-balanced delta_log_ppl == 0."""
    clusters = paired_clusters(before_rows, after_rows)
    rng = random.Random(seed)
    ge_zero = 0
    le_zero = 0
    for _ in range(draws):
        dom_deltas = []
        for items in clusters.values():
            sample = rng.choices(items, k=len(items))
            b, a, tok = totals(sample)[:3]
            dom_deltas.append((a - b) / tok)
        macro = sum(dom_deltas) / len(dom_deltas)
        if macro >= 0.0:
            ge_zero += 1
        if macro <= 0.0:
            le_zero += 1
    p_two_sided = 2.0 * min((ge_zero + 1) / (draws + 1), (le_zero + 1) / (draws + 1))
    return min(1.0, p_two_sided)


def holm_adjust(pvalues):
    """Apply Holm-Bonferroni step-down adjustment to a dict {name: raw_p}."""
    m = len(pvalues)
    if m == 0:
        return {}
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    adjusted = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        val = min(1.0, (m - idx) * p)
        running_max = max(running_max, val)
        adjusted[name] = running_max
    return adjusted


def evaluate_model_reasoning(model, tokenizer, suite, suite_sha, tag, *, passk_n=PASSK_SAMPLES):
    """Run Phase I retention MCQ + greedy (raw_direct, raw_cot) + Pass@k (raw_cot) on an in-memory BF16 model."""
    started = perf_counter()
    model.eval()
    model.config.use_cache = True
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()

    retention = evaluate_retention_mcq(model, tokenizer, suite['retention_mcq'], device='cuda:0')
    print(
        f"  {tag} retention MCQ: letter={retention['accuracy_letter']:.3f}, "
        f"full={retention['accuracy_full_choice']:.3f}",
        flush=True,
    )

    all_items = suite['calibration_val'] + suite['test_id'] + suite['test_ood']
    greedy_records = []
    for mode, cap in (('raw_direct', DIRECT_MAX_TOKENS), ('raw_cot', COT_MAX_TOKENS)):
        t0 = perf_counter()
        for idx, item in enumerate(all_items, 1):
            prompt = build_prompt(item['question'], mode, suite['few_shot_examples'])
            comp = generate_one(model, tokenizer, prompt, mode, max_new_tokens=cap, do_sample=False, device='cuda:0')[0]
            sp = extract_strict(comp['response'], mode)
            rp = extract_relaxed(comp['response'])
            greedy_records.append({
                'id': item['id'], 'split': item['split'], 'family': item['family'],
                'difficulty': item['difficulty'], 'template_variant': item['template_variant'],
                'mode': mode, 'expected': item['expected'],
                'strict_parsed': sp, 'strict_correct': sp == item['expected'],
                'relaxed_parsed': rp, 'relaxed_correct': rp == item['expected'],
                'generated_tokens': comp['generated_tokens'], 'truncated': comp['truncated'],
                'response': comp['response'],
            })
            if idx % 72 == 0 or idx == len(all_items):
                print(f'  {tag} greedy {mode}: {idx}/{len(all_items)} ({perf_counter() - t0:.1f}s)', flush=True)

    passk_records = []
    if passk_n > 0:
        passk_set = set(suite['passk_subset_ids'])
        passk_items = [item for item in (suite['test_id'] + suite['test_ood']) if item['id'] in passk_set]
        t0 = perf_counter()
        for idx, item in enumerate(passk_items, 1):
            prompt = build_prompt(item['question'], 'raw_cot', suite['few_shot_examples'])
            samples = []
            remaining = passk_n
            chunk_idx = 0
            while remaining > 0:
                k_now = min(8, remaining)
                item_seed = int(hashlib.sha256(f'{item["id"]}:raw_cot:{chunk_idx}'.encode()).hexdigest()[:8], 16)
                batch = generate_one(
                    model, tokenizer, prompt, 'raw_cot', max_new_tokens=COT_MAX_TOKENS,
                    do_sample=True, temperature=0.6, top_p=0.95,
                    num_return_sequences=k_now, seed=item_seed, device='cuda:0',
                )
                for comp in batch:
                    sp = extract_strict(comp['response'], 'raw_cot')
                    rp = extract_relaxed(comp['response'])
                    samples.append({
                        'strict_parsed': sp, 'strict_correct': sp == item['expected'],
                        'relaxed_parsed': rp, 'relaxed_correct': rp == item['expected'],
                        'generated_tokens': comp['generated_tokens'], 'truncated': comp['truncated'],
                    })
                remaining -= k_now
                chunk_idx += 1
            passk_records.append({
                'id': item['id'], 'split': item['split'], 'family': item['family'],
                'difficulty': item['difficulty'], 'mode': 'raw_cot', 'expected': item['expected'],
                'samples': samples,
            })
            if idx % 16 == 0 or idx == len(passk_items):
                print(f'  {tag} pass@{passk_n} raw_cot: {idx}/{len(passk_items)} ({perf_counter() - t0:.1f}s)', flush=True)

    return {
        'schema': 'phase2-arm-reasoning-v1',
        'tag': tag,
        'suite_sha256': suite_sha,
        'elapsed_seconds': perf_counter() - started,
        'retention_mcq': retention,
        'greedy_summary': summarize_greedy(greedy_records),
        'passk_summary': summarize_passk(passk_records) if passk_records else {},
        'greedy_records': greedy_records,
        'passk_records': passk_records,
    }


def evaluate_in_memory_arm(
    model, tokenizer, arm_dir, tag, revision, tok_sha,
    primary_docs, primary_sha, secondary_docs, secondary_sha,
    suite, suite_sha, *, passk_n=PASSK_SAMPLES,
):
    """Score primary NLL, secondary NLL, and reasoning/Pass@k/retention for a BF16 model in arm_dir."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    for stale in ('primary_nll.jsonl', 'primary_nll.jsonl.partial',
                  'secondary_nll.jsonl', 'secondary_nll.jsonl.partial',
                  'reasoning_eval.json', 'reasoning_eval.json.tmp'):
        (arm_dir / stale).unlink(missing_ok=True)

    common_meta = dict(
        checkpoint=tag, revision=revision, tokenizer_sha256=tok_sha,
        context=CONTEXT, stride=STRIDE, precision='bfloat16',
    )
    print(f'Scoring {tag} on frozen primary corpus ({len(primary_docs)} docs)...', flush=True)
    score_documents(
        model, tokenizer, primary_docs, arm_dir / 'primary_nll.jsonl',
        metadata={**common_meta, 'manifest_sha256': primary_sha},
    )
    print(f'Scoring {tag} on frozen secondary corpus ({len(secondary_docs)} docs)...', flush=True)
    score_documents(
        model, tokenizer, secondary_docs, arm_dir / 'secondary_nll.jsonl',
        metadata={**common_meta, 'manifest_sha256': secondary_sha},
    )
    print(f'Evaluating {tag} on frozen reasoning + Pass@{passk_n} + retention suite...', flush=True)
    rea = evaluate_model_reasoning(model, tokenizer, suite, suite_sha, tag, passk_n=passk_n)
    rea_tmp = arm_dir / 'reasoning_eval.json.tmp'
    write_json(rea_tmp, rea)
    rea_tmp.replace(arm_dir / 'reasoning_eval.json')
    return {
        'primary_nll_sha256': file_sha256(arm_dir / 'primary_nll.jsonl'),
        'secondary_nll_sha256': file_sha256(arm_dir / 'secondary_nll.jsonl'),
        'reasoning_eval_sha256': file_sha256(arm_dir / 'reasoning_eval.json'),
        'retention_mcq': {
            'n': rea['retention_mcq']['n'],
            'accuracy_letter': rea['retention_mcq']['accuracy_letter'],
            'accuracy_full_choice': rea['retention_mcq']['accuracy_full_choice'],
        },
        'greedy_summary': rea['greedy_summary'],
        'passk_summary': rea['passk_summary'],
    }


def train_phase2_arm(arm, model, tok, local_snap, train_items, arch_cfg, *, target_flops, seed, lr,
                     offload_ref, smoke=False):
    supervised_steps = SMOKE_UPDATES if smoke else None
    if arm in ('M1', 'M4'):
        ledger, opt, cur, logs = run_supervised_arm(
            arm, model, tok, train_items, target_flops=target_flops, seed=seed, lr=lr,
            grad_accum=DEFAULT_GRAD_ACCUM, arch_cfg=arch_cfg, max_steps=supervised_steps,
        )
        return ledger, opt, logs, {'final_cursor': cur}

    ledger, cursor = None, 0
    if arm == 'M3':
        ledger, stage1_opt, cursor, stage1_logs = run_supervised_arm(
            'M1', model, tok, train_items, target_flops=0.5 * target_flops, seed=seed, lr=lr,
            grad_accum=DEFAULT_GRAD_ACCUM, arch_cfg=arch_cfg, max_steps=supervised_steps,
        )
        del stage1_opt
        gc.collect()
        torch.cuda.empty_cache()
        ledger.arm = 'M3'
    ref = clone_reference_model(model, local_snapshot_dir=local_snap, offload_to_cpu=offload_ref)
    ledger, opt, cur, logs, stats = run_grpo_arm(
        arm, model, ref, tok, train_items, target_flops=target_flops, seed=seed, lr=lr,
        group_size=DEFAULT_GROUP_SIZE, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, temperature=DEFAULT_GRPO_TEMP,
        top_p=DEFAULT_GRPO_TOP_P, kl_beta=DEFAULT_KL_BETA, arch_cfg=arch_cfg, offload_ref=offload_ref,
        ledger=ledger, start_cursor=cursor, max_steps=SMOKE_GROUP_LIMIT if smoke else None,
        max_optimizer_steps=SMOKE_UPDATES if smoke else None,
    )
    if arm == 'M3':
        return ledger, opt, {'stage1_cpt': stage1_logs, 'stage2_grpo': logs}, {
            'stage1_steps': len(stage1_logs), 'final_cursor': cur, 'stage2_grpo_stats': stats,
        }
    return ledger, opt, logs, {'final_cursor': cur, 'grpo_stats': stats}


def verify_training_envelope(out_dir, train_items, pool_sha, arch_cfg, *, target_flops, lr, offload_ref):
    """Run the final training paths through two updates, then compare measured peaks and FLOP increments."""
    gate_path = out_dir / 'gate3_training_check.json'
    gpu = torch.cuda.get_device_properties(0)
    contract = {
        'pool_train_sha256': pool_sha, 'target_flops': target_flops, 'lr': lr,
        'gpu': gpu.name, 'gpu_capacity_bytes': gpu.total_memory, 'offload_reference': offload_ref,
        'torch': torch.__version__, 'accounting_revision': ACCOUNTING_REVISION,
        'code_sha256': {
            name: file_sha256(ROOT / 'scripts' / name) for name in (
                'run_phase2_experiment.py', 'phase2_trainer.py', 'phase2_flop_ledger.py', 'run_phase1_reasoning.py',
            )
        },
    }
    if gate_path.is_file():
        existing = json.loads(gate_path.read_text(encoding='utf-8'))
        if existing.get('passed') and existing.get('contract') == contract:
            print('Reusing the passed training envelope check for this hardware and procedure.', flush=True)
            return existing

    arms = {}
    print('=== Gate 3 bounded training on M1–M4 (no benchmark evaluation) ===', flush=True)
    for arm in ('M2', 'M3', 'M1', 'M4'):
        torch.cuda.reset_peak_memory_stats()
        seed = 20261202
        set_all_seeds(seed)
        print(f'Gate 3 starting {arm}', flush=True)
        model, tok, _, _, local_snap = load_pretrain_for_training(grad_checkpointing=True)
        started = perf_counter()
        ledger, opt, step_logs, extra = train_phase2_arm(
            arm, model, tok, local_snap, train_items, arch_cfg, target_flops=target_flops,
            seed=seed, lr=lr, offload_ref=offload_ref, smoke=True,
        )
        torch.cuda.synchronize()
        entries = step_logs['stage1_cpt'] + step_logs['stage2_grpo'] if arm == 'M3' else step_logs
        if arm in ('M2', 'M3'):
            rl_entries = step_logs['stage2_grpo'] if arm == 'M3' else entries
            updates = sum(bool(entry['mixed']) for entry in rl_entries)
        else:
            updates = ledger.optimizer_steps
        cumulative = [0, *(entry['total_flops'] for entry in entries)]
        peak_fraction = ledger.to_dict()['peak_vram_fraction']
        passed = (
            updates == SMOKE_UPDATES and 0 < peak_fraction <= MAX_VRAM_FRACTION
            and opt.defaults.get('fused') is True
            and (arm != 'M3' or extra['stage1_steps'] == SMOKE_UPDATES)
        )
        arms[arm] = {
            'ledger': ledger.to_dict(), 'elapsed_wall_seconds': perf_counter() - started,
            'optimizer_updates_in_final_stage': updates, 'step_logs': step_logs,
            'largest_observed_budget_increment': max((b - a for a, b in zip(cumulative, cumulative[1:])), default=0),
            'fused_adamw': opt.defaults.get('fused') is True, 'passed': passed,
        }
        print(
            f'Gate 3 {arm}: updates={updates}, peak={ledger.peak_allocated_gib:.2f} GiB '
            f'({peak_fraction:.1%}), passed={passed}',
            flush=True,
        )
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    peak = max((value['ledger'] for value in arms.values()), key=lambda value: value['peak_vram_fraction'])
    largest_increment = max(value['largest_observed_budget_increment'] for value in arms.values())
    report = {
        'schema': 'phase2-training-envelope-v1', 'contract': contract, 'arms': arms,
        'gpu_name': gpu.name, 'gpu_capacity_gib': peak['gpu_capacity_gib'],
        'peak_allocated_gib': peak['peak_allocated_gib'], 'peak_vram_fraction': peak['peak_vram_fraction'],
        'largest_observed_increment_fraction_of_full_target': largest_increment / target_flops,
        'max_realized_flop_spread': MAX_FLOP_SPREAD,
        'passed': (
            all(value['passed'] for value in arms.values())
            and 0 < largest_increment <= MAX_FLOP_SPREAD * target_flops
        ),
    }
    temp = gate_path.with_suffix('.tmp')
    temp.unlink(missing_ok=True)
    write_json(temp, report)
    temp.replace(gate_path)
    print(
        f'Gate 3 report: {gate_path} | largest observed increment / full target '
        f'{largest_increment / target_flops:.2%} | passed={report["passed"]}',
        flush=True,
    )
    if not report['passed']:
        raise RuntimeError(f'Training envelope failed on at least one arm. See {gate_path}.')
    return report


def realized_compute(ledgers):
    spread = relative_flop_spread(ledgers)
    return {
        'flops_by_arm': {arm: ledger['total_model_flops'] for arm, ledger in ledgers.items()},
        'flop_relative_spread': spread,
        'flop_parity_le_5pct': spread <= MAX_FLOP_SPREAD,
    }


def summarize_completed_seed(m0_dir, seed_dir, seed):
    """Compute paired primary/secondary bootstrap CIs, Holm-adjusted H1/H2 p-values, and reasoning tables for one seed."""
    arms_done = {}
    for arm in ARMS_ORDER:
        comp_path = seed_dir / arm / 'complete.json'
        if not comp_path.is_file():
            return None
        arms_done[arm] = json.loads(comp_path.read_text(encoding='utf-8'))

    ledgers = {arm: arms_done[arm]['training_ledger'] for arm in ARMS_ORDER}
    compute = realized_compute(ledgers)
    compute_path = seed_dir / 'compute_check.json'
    if not compute_path.exists():
        write_json(compute_path, compute)
    if not compute['flop_parity_le_5pct']:
        raise RuntimeError(f"Seed {seed} realized FLOP spread {compute['flop_relative_spread']:.2%} exceeds 5%. See {compute_path}.")

    m0_comp = json.loads((m0_dir / 'complete.json').read_text(encoding='utf-8'))
    m0_pri = load_rows(m0_dir / 'primary_nll.jsonl')
    m0_sec = load_rows(m0_dir / 'secondary_nll.jsonl')

    pri_rows = {'M0': m0_pri, **{a: load_rows(seed_dir / a / 'primary_nll.jsonl') for a in ARMS_ORDER}}
    sec_rows = {'M0': m0_sec, **{a: load_rows(seed_dir / a / 'secondary_nll.jsonl') for a in ARMS_ORDER}}

    contrast_pairs = (
        ('M1_vs_M0', 'M0', 'M1'),
        ('H1_M2_vs_M0', 'M0', 'M2'),
        ('M3_vs_M0', 'M0', 'M3'),
        ('M4_vs_M0', 'M0', 'M4'),
        ('H2_M2_vs_M1', 'M1', 'M2'),
        ('M2_vs_M4', 'M4', 'M2'),
        ('M3_vs_M1', 'M1', 'M3'),
        ('M3_vs_M2', 'M2', 'M3'),
        ('M4_vs_M1', 'M1', 'M4'),
    )
    primary_contrasts = {}
    secondary_contrasts = {}
    for name, before, after in contrast_pairs:
        p_res = summarize(pri_rows[before], pri_rows[after], draws=10_000, seed=42)
        p_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(pri_rows[before], pri_rows[after], draws=10_000, seed=42)
        primary_contrasts[name] = p_res
        s_res = summarize(sec_rows[before], sec_rows[after], draws=10_000, seed=42)
        s_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(sec_rows[before], sec_rows[after], draws=10_000, seed=42)
        secondary_contrasts[name] = s_res

    confirmatory_raw_p = {
        'H1_M2_vs_M0': primary_contrasts['H1_M2_vs_M0']['bootstrap_p_two_sided'],
        'H2_M2_vs_M1': primary_contrasts['H2_M2_vs_M1']['bootstrap_p_two_sided'],
    }
    confirmatory_holm = holm_adjust(confirmatory_raw_p)

    reasoning_table = {
        'M0': {
            'retention_mcq': m0_comp['eval']['retention_mcq'],
            'greedy_summary': m0_comp['eval']['greedy_summary'],
            'passk_summary': m0_comp['eval']['passk_summary'],
        },
        **{
            a: {
                'retention_mcq': arms_done[a]['eval']['retention_mcq'],
                'greedy_summary': arms_done[a]['eval']['greedy_summary'],
                'passk_summary': arms_done[a]['eval']['passk_summary'],
            }
            for a in ARMS_ORDER
        },
    }
    return {
        'seed': seed,
        **compute,
        'ledgers': ledgers,
        'confirmatory_primary_holm': {
            k: {
                'delta_log_ppl': primary_contrasts[k]['domain_balanced']['delta_log_ppl'],
                'ci95': primary_contrasts[k]['domain_balanced']['delta_log_ppl_ci95'],
                'p_raw': confirmatory_raw_p[k],
                'p_holm': confirmatory_holm[k],
            }
            for k in ('H1_M2_vs_M0', 'H2_M2_vs_M1')
        },
        'primary_contrasts': primary_contrasts,
        'secondary_contrasts': secondary_contrasts,
        'reasoning': reasoning_table,
    }


def aggregate_across_seeds(seed_summaries):
    """Compute cross-seed mean/SD/min/max across all completed seeds."""
    if not seed_summaries:
        return {}
    seeds = sorted(seed_summaries.keys())

    def stats(vals):
        n = len(vals)
        mean = sum(vals) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        return {'n_seeds': n, 'mean': mean, 'sd': sd, 'min': min(vals), 'max': max(vals), 'values': vals}

    agg_primary = {}
    agg_secondary = {}
    sample_seed = seed_summaries[seeds[0]]
    for cname in sample_seed['primary_contrasts']:
        agg_primary[cname] = stats([
            seed_summaries[s]['primary_contrasts'][cname]['domain_balanced']['delta_log_ppl']
            for s in seeds
        ])
        agg_secondary[cname] = stats([
            seed_summaries[s]['secondary_contrasts'][cname]['domain_balanced']['delta_log_ppl']
            for s in seeds
        ])

    agg_reasoning = {}
    for arm in ('M0',) + ARMS_ORDER:
        agg_reasoning[arm] = {
            'retention_letter': stats([seed_summaries[s]['reasoning'][arm]['retention_mcq']['accuracy_letter'] for s in seeds]),
            'test_id_raw_cot_strict': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_id__raw_cot']['strict_accuracy'] for s in seeds
            ]),
            'test_ood_raw_cot_strict': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_ood__raw_cot']['strict_accuracy'] for s in seeds
            ]),
            'test_id_pass1': stats([
                seed_summaries[s]['reasoning'][arm]['passk_summary']['test_id__raw_cot']['strict']['pass@1'] for s in seeds
            ]) if 'test_id__raw_cot' in sample_seed['reasoning'][arm]['passk_summary'] else None,
            'test_ood_pass1': stats([
                seed_summaries[s]['reasoning'][arm]['passk_summary']['test_ood__raw_cot']['strict']['pass@1'] for s in seeds
            ]) if 'test_ood__raw_cot' in sample_seed['reasoning'][arm]['passk_summary'] else None,
            'test_ood_pass16': stats([
                seed_summaries[s]['reasoning'][arm]['passk_summary']['test_ood__raw_cot']['strict'].get('pass@16', 0.0) for s in seeds
            ]) if 'test_ood__raw_cot' in sample_seed['reasoning'][arm]['passk_summary'] else None,
        }

    return {
        'completed_seeds': seeds,
        'primary_delta_log_ppl': agg_primary,
        'secondary_delta_log_ppl': agg_secondary,
        'reasoning': agg_reasoning,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--primary-dir', type=Path, required=True)
    parser.add_argument('--secondary-dir', type=Path, required=True)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--verify-only', action='store_true', help='Run the bounded GPU training check and stop.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--target-flops', type=float, default=DEFAULT_TARGET_FLOPS)
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    parser.add_argument('--passk-n', type=int, default=PASSK_SAMPLES)
    args = parser.parse_args()
    if not math.isfinite(args.target_flops) or args.target_flops <= 0:
        parser.error('--target-flops must be finite and positive')
    if args.verify_only and args.out_dir is None:
        parser.error('--verify-only requires --out-dir')

    # CPU preflight across ALL four frozen inputs before touching CUDA or weights
    train_items, val_items, pool_manifest = verify_phase2_pool(args.data_dir)
    primary_docs, primary_sha = require_corpus(args.primary_dir)
    secondary_docs, secondary_sha, _ = require_secondary_corpus(args.secondary_dir)
    suite, suite_sha = validate_suite(args.suite)
    arch_cfg = load_pretrain_arch_config()
    print(
        f"Phase II preflight OK: pool={len(train_items)}/{len(val_items)}, "
        f"primary={len(primary_docs)} ({primary_sha[:12]}), "
        f"secondary={len(secondary_docs)} ({secondary_sha[:12]}), "
        f"reasoning_suite={suite['counts']} ({suite_sha[:12]})",
        flush=True,
    )
    if args.out_dir is None:
        return

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Phase II experiment requires a native-BF16 CUDA GPU (L4/A100/H100/G4)')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    offload_ref = gpu_cap_gib < 32.0
    print(
        f"Starting Phase II on {gpu_name} ({gpu_cap_gib:.1f} GiB) | seeds={args.seeds} | "
        f"target_flops={args.target_flops:.2e} | lr={args.lr:.1e} | offload_ref={offload_ref}",
        flush=True,
    )

    # 0. Gate 3 fused-AdamW VRAM verification
    gate3_vram = verify_training_envelope(
        args.out_dir, train_items, pool_manifest['train_sha256'], arch_cfg,
        target_flops=args.target_flops, lr=args.lr, offload_ref=offload_ref,
    )
    if args.verify_only:
        return

    # 1. Shared M0 (pretrain_600000) baseline evaluation
    m0_dir = args.out_dir / 'M0'
    m0_complete = m0_dir / 'complete.json'
    if m0_complete.is_file():
        m0_meta = json.loads(m0_complete.read_text(encoding='utf-8'))
        if (
            m0_meta.get('primary_manifest_sha256') == primary_sha
            and m0_meta.get('secondary_manifest_sha256') == secondary_sha
            and m0_meta.get('suite_sha256') == suite_sha
        ):
            print('Reusing completed M0 (pretrain_600000) baseline evaluation.', flush=True)
        else:
            raise ValueError('Existing M0/complete.json does not match current frozen corpora/suite.')
    else:
        print('=== Evaluating M0 (pretrain_600000 untouched baseline) ===', flush=True)
        model, tok, rev, tok_sha = load_k2(INIT_CHECKPOINT, CONTEXT)
        m0_eval = evaluate_in_memory_arm(
            model, tok, m0_dir, 'M0_pretrain_600000', rev, tok_sha,
            primary_docs, primary_sha, secondary_docs, secondary_sha,
            suite, suite_sha, passk_n=args.passk_n,
        )
        m0_tmp = m0_dir / 'complete.json.tmp'
        write_json(m0_tmp, {
            'schema': 'phase2-arm-complete-v1',
            'arm': 'M0', 'seed': None, 'init_checkpoint': INIT_CHECKPOINT, 'revision': rev,
            'tokenizer_sha256': tok_sha,
            'primary_manifest_sha256': primary_sha,
            'secondary_manifest_sha256': secondary_sha,
            'suite_sha256': suite_sha,
            'eval': m0_eval,
        })
        m0_tmp.replace(m0_complete)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Per-seed, per-arm compute-matched training + immediate evaluation
    seed_summaries = {}
    for seed in args.seeds:
        seed_dir = args.out_dir / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        for arm in ARMS_ORDER:
            arm_dir = seed_dir / arm
            comp_file = arm_dir / 'complete.json'
            if comp_file.is_file():
                existing = json.loads(comp_file.read_text(encoding='utf-8'))
                if (
                    existing.get('arm') == arm
                    and existing.get('seed') == seed
                    and existing.get('target_flops') == args.target_flops
                    and existing.get('lr') == args.lr
                    and existing.get('training_ledger', {}).get('accounting_revision') == ACCOUNTING_REVISION
                    and existing.get('primary_manifest_sha256') == primary_sha
                    and existing.get('secondary_manifest_sha256') == secondary_sha
                    and existing.get('suite_sha256') == suite_sha
                ):
                    print(f'Reusing completed seed={seed} arm={arm}.', flush=True)
                    continue
                raise ValueError(f'Incompatible existing arm output at {comp_file}')

            print(f'=== Training seed={seed} arm={arm} (target={args.target_flops:.2e} FLOPs, lr={args.lr:.1e}) ===', flush=True)
            arm_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            set_all_seeds(seed)
            model, tok, rev, tok_sha, local_snap = load_pretrain_for_training(grad_checkpointing=True)
            t0 = perf_counter()

            ledger, opt, step_logs, extra = train_phase2_arm(
                arm, model, tok, local_snap, train_items, arch_cfg, target_flops=args.target_flops,
                seed=seed, lr=args.lr, offload_ref=offload_ref,
            )

            train_wall_s = perf_counter() - t0
            ld = ledger.to_dict()
            print(
                f"  Trained seed={seed} {arm}: flops={ld['total_model_flops']:.3e}, steps={ld['optimizer_steps']}, "
                f"wall={train_wall_s:.1f}s, peak={ld['peak_allocated_gib']:.2f}/{ld['gpu_capacity_gib']:.1f} GiB "
                f"({ld['peak_vram_fraction']:.1%})",
                flush=True,
            )
            write_json(arm_dir / 'training_ledger.json', {
                'arm': arm, 'seed': seed, 'target_flops': args.target_flops, 'lr': args.lr,
                'train_wall_seconds': train_wall_s, 'ledger': ld, 'extra': extra,
            })
            write_json(arm_dir / 'step_logs.json', step_logs)
            if not 0 < ld['peak_vram_fraction'] <= MAX_VRAM_FRACTION:
                raise RuntimeError(f'Seed {seed} {arm} exceeded the verified GPU memory envelope: {ld["peak_vram_fraction"]:.1%}')

            # Release optimizer states before casting model to BF16 for exact Phase I-compatible evaluation
            del opt
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model.eval()
            model.to(dtype=torch.bfloat16)
            torch.cuda.empty_cache()

            tag = f'phase2_s{seed}_{arm}'
            eval_info = evaluate_in_memory_arm(
                model, tok, arm_dir, tag, rev, tok_sha,
                primary_docs, primary_sha, secondary_docs, secondary_sha,
                suite, suite_sha, passk_n=args.passk_n,
            )
            comp_tmp = arm_dir / 'complete.json.tmp'
            write_json(comp_tmp, {
                'schema': 'phase2-arm-complete-v1',
                'arm': arm, 'seed': seed, 'target_flops': args.target_flops, 'lr': args.lr,
                'init_checkpoint': INIT_CHECKPOINT, 'revision': rev, 'tokenizer_sha256': tok_sha,
                'primary_manifest_sha256': primary_sha,
                'secondary_manifest_sha256': secondary_sha,
                'suite_sha256': suite_sha,
                'training_ledger': ld,
                'training_extra': extra,
                'eval': eval_info,
            })
            comp_tmp.replace(comp_file)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # After all 4 arms of this seed complete, compute paired statistics & update master summary immediately
        s_sum = summarize_completed_seed(m0_dir, seed_dir, seed)
        if s_sum is not None:
            seed_summaries[seed] = s_sum
            write_json(seed_dir / 'seed_summary.json', s_sum)
            print(
                f"=== Seed {seed} COMPLETE | FLOP spread={s_sum['flop_relative_spread']:.2%} | "
                f"H1 (M2-M0)={s_sum['confirmatory_primary_holm']['H1_M2_vs_M0']['delta_log_ppl']:+.5f} "
                f"(p_holm={s_sum['confirmatory_primary_holm']['H1_M2_vs_M0']['p_holm']:.4f}) | "
                f"H2 (M2-M1)={s_sum['confirmatory_primary_holm']['H2_M2_vs_M1']['delta_log_ppl']:+.5f} "
                f"(p_holm={s_sum['confirmatory_primary_holm']['H2_M2_vs_M1']['p_holm']:.4f}) ===",
                flush=True,
            )

        master = {
            'schema': 'phase2-experiment-summary-v1',
            'gpu_name': gpu_name,
            'gpu_capacity_gib': gpu_cap_gib,
            'init_checkpoint': INIT_CHECKPOINT,
            'pool_train_sha256': pool_manifest['train_sha256'],
            'pool_val_sha256': pool_manifest['val_sha256'],
            'primary_manifest_sha256': primary_sha,
            'secondary_manifest_sha256': secondary_sha,
            'suite_sha256': suite_sha,
            'hyperparameters': {
                'target_flops': args.target_flops, 'lr': args.lr, 'grad_accum': DEFAULT_GRAD_ACCUM,
                'group_size': DEFAULT_GROUP_SIZE, 'grpo_temperature': DEFAULT_GRPO_TEMP,
                'grpo_top_p': DEFAULT_GRPO_TOP_P, 'kl_beta': DEFAULT_KL_BETA,
                'max_new_tokens': DEFAULT_MAX_NEW_TOKENS, 'passk_n': args.passk_n,
            },
            'gate3_fused_vram_check': gate3_vram,
            'seeds': {str(k): v for k, v in sorted(seed_summaries.items())},
            'cross_seed_aggregate': aggregate_across_seeds(seed_summaries),
        }
        tmp_sum = args.out_dir / 'summary_phase2.json.tmp'
        write_json(tmp_sum, master)
        tmp_sum.replace(args.out_dir / 'summary_phase2.json')

    print(f'Phase II master summary saved to {args.out_dir / "summary_phase2.json"}', flush=True)


if __name__ == '__main__':
    main()
