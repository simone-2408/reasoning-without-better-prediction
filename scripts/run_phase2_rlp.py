"""Exploratory Phase II extension runner: M5 (pure-RL RLP Algorithm 1) & M6 (RLP + supervised NTP) pilot and 3-seed evaluation."""

import argparse
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from scripts.phase2_flop_ledger import ACCOUNTING_REVISION, load_pretrain_arch_config, relative_flop_spread
from scripts.phase2_rlp import (
    DEFAULT_RLP_EMA_TAU,
    DEFAULT_RLP_GROUP_SIZE,
    DEFAULT_RLP_LR,
    DEFAULT_RLP_MAX_THOUGHT_TOKENS,
    DEFAULT_RLP_PROMPTS_PER_STEP,
    DEFAULT_RLP_TEMP,
    DEFAULT_RLP_TOP_P,
    run_rlp_arm,
)
from scripts.phase2_trainer import (
    INIT_CHECKPOINT,
    load_pretrain_for_training,
    set_all_seeds,
    verify_phase2_pool,
)
from scripts.run_phase1_benchmark import require_corpus
from scripts.run_phase1_l4_session import write_json
from scripts.run_phase1_reasoning import PASSK_SAMPLES, validate_suite
from scripts.run_phase1_secondary import require_secondary_corpus
from scripts.run_phase2_experiment import (
    DEFAULT_LR,
    DEFAULT_TARGET_FLOPS,
    MAX_FLOP_SPREAD,
    MAX_VRAM_FRACTION,
    evaluate_in_memory_arm,
    file_sha256,
    paired_bootstrap_pvalue,
)
from scripts.summarize_phase1 import load_rows, summarize

EXPLORATORY_ARMS = ('M5', 'M6')
PILOT_SEED = 20261203
PILOT_PROMPTS = 16


def write_json_atomic(path, payload):
    """Overwrite path atomically via a temporary sibling file so resumes never hit FileExistsError."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.unlink(missing_ok=True)
    write_json(tmp, payload)
    tmp.replace(path)


def run_rlp_pilot(out_dir, train_items, pool_sha, arch_cfg, *, arms, target_flops, lr, prompts_per_step, offload_ema):
    """Feasibility & compatibility pilot for M5 (pure-RL RLP) and M6 (RLP + NTP) before full 3-seed runs."""
    pilot_path = out_dir / 'rlp_pilot_report.json'
    gpu = torch.cuda.get_device_properties(0)
    algo_files = ('phase2_rlp.py', 'phase2_flop_ledger.py', 'phase2_trainer.py')
    contract = {
        'pool_train_sha256': pool_sha,
        'arms': list(arms),
        'target_flops': target_flops,
        'lr': lr,
        'prompts_per_step': prompts_per_step,
        'gpu': gpu.name,
        'gpu_capacity_bytes': gpu.total_memory,
        'offload_ema': offload_ema,
        'torch': torch.__version__,
        'accounting_revision': ACCOUNTING_REVISION,
        'code_sha256': {
            name: file_sha256(Path(__file__).resolve().parent / name)
            for name in ('phase2_rlp.py', 'run_phase2_rlp.py', 'phase2_flop_ledger.py', 'phase2_trainer.py')
        },
    }
    if pilot_path.is_file():
        existing = json.loads(pilot_path.read_text(encoding='utf-8'))
        ex_c = existing.get('contract', {})
        same_non_code = all(ex_c.get(k) == contract[k] for k in contract if k != 'code_sha256')
        same_algo = all(ex_c.get('code_sha256', {}).get(f) == contract['code_sha256'][f] for f in algo_files)
        if existing.get('passed') and same_non_code and same_algo:
            print('Reusing passed RLP pilot report for this hardware and algorithm revision.', flush=True)
            return existing

    print(f'=== Exploratory Phase II RLP Pilot ({arms}, {PILOT_PROMPTS} prompts each, batch={prompts_per_step}) ===', flush=True)
    arm_reports = {}
    for arm in arms:
        include_ntp = (arm == 'M6')
        print(f'--- Pilot starting {arm} (include_ntp_loss={include_ntp}) ---', flush=True)
        torch.cuda.reset_peak_memory_stats()
        set_all_seeds(PILOT_SEED)
        model, tok, _, _, local_snap = load_pretrain_for_training(grad_checkpointing=True)
        t0 = perf_counter()
        ledger, opt, _, step_logs, stats = run_rlp_arm(
            model, tok, train_items,
            target_flops=target_flops, seed=PILOT_SEED, lr=lr,
            arm=arm, include_ntp_loss=include_ntp,
            group_size=DEFAULT_RLP_GROUP_SIZE,
            max_thought_tokens=DEFAULT_RLP_MAX_THOUGHT_TOKENS,
            temperature=DEFAULT_RLP_TEMP, top_p=DEFAULT_RLP_TOP_P,
            ema_tau=DEFAULT_RLP_EMA_TAU, prompts_per_step=prompts_per_step,
            arch_cfg=arch_cfg, offload_ema=offload_ema, local_snapshot_dir=local_snap,
            max_prompts=PILOT_PROMPTS,
        )
        wall_s = perf_counter() - t0
        ld = ledger.to_dict()
        increments = []
        prev_f = 0
        for row in step_logs:
            if row['total_flops'] > prev_f:
                increments.append(row['total_flops'] - prev_f)
                prev_f = row['total_flops']
        max_inc = max(increments, default=0)
        max_inc_frac = max_inc / target_flops
        est_min_per_seed = (target_flops / max(1.0, ld['total_model_flops'])) * (wall_s / 60.0)
        vram_ok = ld['peak_vram_fraction'] <= MAX_VRAM_FRACTION
        var_ok = stats['nonzero_var_rate'] >= 0.80 and stats['mean_reward_std'] > 1e-4
        inc_ok = max_inc_frac <= MAX_FLOP_SPREAD
        no_collapse = (
            stats['last3_mean_thought_tokens'] >= 6.0
            and stats['last3_nonzero_var_rate'] >= 0.5
        )
        passed_arm = vram_ok and var_ok and inc_ok and no_collapse and stats['updates_done'] >= 2
        arm_reports[arm] = {
            'include_ntp_loss': include_ntp,
            'elapsed_wall_seconds': wall_s,
            'estimated_train_minutes_per_seed': est_min_per_seed,
            'ledger': ld,
            'stats': stats,
            'largest_step_flops': max_inc,
            'largest_step_fraction_of_target': max_inc_frac,
            'checks': {
                'vram_le_85pct': vram_ok,
                'reward_variance_healthy': var_ok,
                'no_thought_collapse': no_collapse,
                'step_increment_le_5pct': inc_ok,
                'updates_ge_2': stats['updates_done'] >= 2,
            },
            'passed': passed_arm,
            'step_logs': step_logs,
        }
        print(
            f"  Pilot {arm}: updates={stats['updates_done']}/{PILOT_PROMPTS} | "
            f"s_ema={stats['mean_s_ema']:+.3f} s_pred={stats['mean_s_pred']:+.3f} "
            f"reward={stats['mean_reward']:+.4f} (std={stats['mean_reward_std']:.4f}, pos={stats['mean_positive_reward_frac']:.1%}) | "
            f"think_tok={stats['mean_thought_tokens']:.1f} (last3={stats['last3_mean_thought_tokens']:.1f}, closed={stats['mean_closed_think_rate']:.1%}) | "
            f"peak={ld['peak_allocated_gib']:.2f}/{ld['gpu_capacity_gib']:.1f} GiB ({ld['peak_vram_fraction']:.1%}) | "
            f"est={est_min_per_seed:.1f} min/seed | passed={passed_arm}",
            flush=True,
        )
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    all_passed = all(r['passed'] for r in arm_reports.values())
    report = {
        'schema': 'phase2-rlp-pilot-v1',
        'contract': contract,
        'gpu_name': gpu.name,
        'gpu_capacity_gib': gpu.total_memory / 1024**3,
        'arms': {k: {kk: vv for kk, vv in v.items() if kk != 'step_logs'} for k, v in arm_reports.items()},
        'passed': all_passed,
    }
    write_json_atomic(pilot_path, report)
    write_json_atomic(out_dir / 'rlp_pilot_step_logs.json', {k: v['step_logs'] for k, v in arm_reports.items()})
    print(f'RLP pilot report saved to {pilot_path} | PASSED={all_passed}', flush=True)
    return report


def summarize_rlp_seed(baseline_run_dir, out_dir, seed, arms):
    """Compare completed M5/M6 against frozen M0, M1, M2, M4 from the baseline Phase II run."""
    m0_dir = baseline_run_dir / 'M0'
    base_seed_dir = baseline_run_dir / f'seed_{seed}'
    rlp_seed_dir = out_dir / f'seed_{seed}'
    if not (m0_dir / 'complete.json').is_file():
        raise FileNotFoundError(f'Baseline M0 missing in {baseline_run_dir}')

    pri_rows = {'M0': load_rows(m0_dir / 'primary_nll.jsonl')}
    sec_rows = {'M0': load_rows(m0_dir / 'secondary_nll.jsonl')}
    ledgers = {}
    reasoning = {'M0': json.loads((m0_dir / 'complete.json').read_text(encoding='utf-8'))['eval']}

    for base_arm in ('M1', 'M2', 'M3', 'M4'):
        cpath = base_seed_dir / base_arm / 'complete.json'
        if cpath.is_file():
            comp = json.loads(cpath.read_text(encoding='utf-8'))
            pri_rows[base_arm] = load_rows(base_seed_dir / base_arm / 'primary_nll.jsonl')
            sec_rows[base_arm] = load_rows(base_seed_dir / base_arm / 'secondary_nll.jsonl')
            ledgers[base_arm] = comp['training_ledger']
            reasoning[base_arm] = comp['eval']

    for arm in arms:
        cpath = rlp_seed_dir / arm / 'complete.json'
        if not cpath.is_file():
            return None
        comp = json.loads(cpath.read_text(encoding='utf-8'))
        pri_rows[arm] = load_rows(rlp_seed_dir / arm / 'primary_nll.jsonl')
        sec_rows[arm] = load_rows(rlp_seed_dir / arm / 'secondary_nll.jsonl')
        ledgers[arm] = comp['training_ledger']
        reasoning[arm] = comp['eval']

    primary_contrasts = {}
    secondary_contrasts = {}
    for arm in arms:
        for ref_arm in ('M0', 'M1', 'M2', 'M4'):
            if ref_arm not in pri_rows:
                continue
            cname = f'{arm}_vs_{ref_arm}'
            p_res = summarize(pri_rows[ref_arm], pri_rows[arm], draws=10_000, seed=42)
            p_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(pri_rows[ref_arm], pri_rows[arm], draws=10_000, seed=42)
            primary_contrasts[cname] = p_res
            s_res = summarize(sec_rows[ref_arm], sec_rows[arm], draws=10_000, seed=42)
            s_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(sec_rows[ref_arm], sec_rows[arm], draws=10_000, seed=42)
            secondary_contrasts[cname] = s_res
    if 'M5' in pri_rows and 'M6' in pri_rows:
        p_res = summarize(pri_rows['M5'], pri_rows['M6'], draws=10_000, seed=42)
        p_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(pri_rows['M5'], pri_rows['M6'], draws=10_000, seed=42)
        primary_contrasts['M6_vs_M5'] = p_res
        s_res = summarize(sec_rows['M5'], sec_rows['M6'], draws=10_000, seed=42)
        s_res['bootstrap_p_two_sided'] = paired_bootstrap_pvalue(sec_rows['M5'], sec_rows['M6'], draws=10_000, seed=42)
        secondary_contrasts['M6_vs_M5'] = s_res

    spread_all = relative_flop_spread(ledgers)
    return {
        'seed': seed,
        'arms_compared': sorted(ledgers.keys()),
        'all_arm_flop_relative_spread': spread_all,
        'all_arm_flop_parity_le_5pct': spread_all <= MAX_FLOP_SPREAD,
        'ledgers': {a: ledgers[a] for a in arms},
        'primary_contrasts': primary_contrasts,
        'secondary_contrasts': secondary_contrasts,
        'reasoning': {
            a: {
                'retention_mcq': reasoning[a]['retention_mcq'],
                'greedy_summary': reasoning[a]['greedy_summary'],
                'passk_summary': reasoning[a]['passk_summary'],
            }
            for a in arms
        },
    }


def aggregate_rlp_seeds(seed_summaries, arms):
    if not seed_summaries:
        return {}
    seeds = sorted(seed_summaries.keys())

    def stats(vals):
        n = len(vals)
        mean = sum(vals) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        return {'n_seeds': n, 'mean': mean, 'sd': sd, 'min': min(vals), 'max': max(vals), 'values': vals}

    sample = seed_summaries[seeds[0]]
    agg_pri = {
        cname: stats([seed_summaries[s]['primary_contrasts'][cname]['domain_balanced']['delta_log_ppl'] for s in seeds])
        for cname in sample['primary_contrasts']
    }
    agg_sec = {
        cname: stats([seed_summaries[s]['secondary_contrasts'][cname]['domain_balanced']['delta_log_ppl'] for s in seeds])
        for cname in sample['secondary_contrasts']
    }
    agg_rea = {}
    for arm in arms:
        agg_rea[arm] = {
            'retention_letter': stats([seed_summaries[s]['reasoning'][arm]['retention_mcq']['accuracy_letter'] for s in seeds]),
            'test_id_raw_cot_strict': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_id__raw_cot']['strict_accuracy'] for s in seeds
            ]),
            'test_id_raw_cot_relaxed': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_id__raw_cot']['relaxed_accuracy'] for s in seeds
            ]),
            'test_ood_raw_cot_strict': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_ood__raw_cot']['strict_accuracy'] for s in seeds
            ]),
            'test_ood_raw_cot_relaxed': stats([
                seed_summaries[s]['reasoning'][arm]['greedy_summary']['test_ood__raw_cot']['relaxed_accuracy'] for s in seeds
            ]),
            'test_ood_pass1': stats([
                seed_summaries[s]['reasoning'][arm]['passk_summary']['test_ood__raw_cot']['strict']['pass@1'] for s in seeds
            ]) if 'test_ood__raw_cot' in sample['reasoning'][arm]['passk_summary'] else None,
            'test_ood_pass16': stats([
                seed_summaries[s]['reasoning'][arm]['passk_summary']['test_ood__raw_cot']['strict'].get('pass@16', 0.0) for s in seeds
            ]) if 'test_ood__raw_cot' in sample['reasoning'][arm]['passk_summary'] else None,
        }
    return {
        'completed_seeds': seeds,
        'primary_delta_log_ppl': agg_pri,
        'secondary_delta_log_ppl': agg_sec,
        'reasoning': agg_rea,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--primary-dir', type=Path, required=True)
    parser.add_argument('--secondary-dir', type=Path, required=True)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--baseline-run-dir', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--mode', choices=('pilot', 'full'), default='pilot')
    parser.add_argument('--arms', nargs='+', choices=EXPLORATORY_ARMS, default=list(EXPLORATORY_ARMS))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--target-flops', type=float, default=DEFAULT_TARGET_FLOPS)
    parser.add_argument('--lr', type=float, default=DEFAULT_RLP_LR)
    parser.add_argument('--prompts-per-step', type=int, default=DEFAULT_RLP_PROMPTS_PER_STEP)
    parser.add_argument('--passk-n', type=int, default=PASSK_SAMPLES)
    args = parser.parse_args()

    # CPU preflight across all frozen inputs
    train_items, val_items, pool_manifest = verify_phase2_pool(args.data_dir)
    primary_docs, primary_sha = require_corpus(args.primary_dir)
    secondary_docs, secondary_sha, _ = require_secondary_corpus(args.secondary_dir)
    suite, suite_sha = validate_suite(args.suite)
    arch_cfg = load_pretrain_arch_config()
    if args.baseline_run_dir is not None and not (args.baseline_run_dir / 'M0' / 'complete.json').is_file():
        raise FileNotFoundError(f'Baseline Phase II run missing M0/complete.json in {args.baseline_run_dir}')
    print(
        f"Phase II RLP preflight OK: mode={args.mode}, arms={args.arms}, pool={len(train_items)}/{len(val_items)}, "
        f"primary={len(primary_docs)}, secondary={len(secondary_docs)}, suite={suite['counts']}",
        flush=True,
    )
    if args.out_dir is None:
        return

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Phase II RLP requires a native-BF16 CUDA GPU (A100/G4/L4/H100)')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    offload_ema = gpu_cap_gib < 32.0
    print(
        f"Starting Phase II RLP ({args.mode}) on {gpu_name} ({gpu_cap_gib:.1f} GiB) | "
        f"arms={args.arms} | target_flops={args.target_flops:.2e} | lr={args.lr:.1e} | "
        f"prompts_per_step={args.prompts_per_step} | offload_ema={offload_ema}",
        flush=True,
    )

    pilot_report = run_rlp_pilot(
        args.out_dir, train_items, pool_manifest['train_sha256'], arch_cfg,
        arms=args.arms, target_flops=args.target_flops, lr=args.lr,
        prompts_per_step=args.prompts_per_step, offload_ema=offload_ema,
    )
    if args.mode == 'pilot':
        if not pilot_report['passed']:
            raise RuntimeError('RLP pilot did not pass feasibility/VRAM/variance checks; inspect rlp_pilot_report.json.')
        return
    if not pilot_report['passed']:
        raise RuntimeError('Refusing full RLP run because pilot did not pass.')
    if args.baseline_run_dir is None:
        raise ValueError('--baseline-run-dir is required in --mode full for paired M0-M4 comparisons.')

    seed_summaries = {}
    for seed in args.seeds:
        seed_dir = args.out_dir / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        for arm in args.arms:
            include_ntp = (arm == 'M6')
            arm_dir = seed_dir / arm
            comp_file = arm_dir / 'complete.json'
            if comp_file.is_file():
                existing = json.loads(comp_file.read_text(encoding='utf-8'))
                if (
                    existing.get('arm') == arm
                    and existing.get('seed') == seed
                    and existing.get('target_flops') == args.target_flops
                    and existing.get('primary_manifest_sha256') == primary_sha
                    and existing.get('secondary_manifest_sha256') == secondary_sha
                    and existing.get('suite_sha256') == suite_sha
                ):
                    print(f'Reusing completed seed={seed} arm={arm}.', flush=True)
                    continue
                raise ValueError(f'Incompatible existing arm output at {comp_file}')

            print(f'=== Training seed={seed} arm={arm} (include_ntp={include_ntp}, target={args.target_flops:.2e}) ===', flush=True)
            arm_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            set_all_seeds(seed)
            model, tok, rev, tok_sha, local_snap = load_pretrain_for_training(grad_checkpointing=True)
            t0 = perf_counter()
            ledger, opt, cur, step_logs, rlp_stats = run_rlp_arm(
                model, tok, train_items,
                target_flops=args.target_flops, seed=seed, lr=args.lr,
                arm=arm, include_ntp_loss=include_ntp,
                group_size=DEFAULT_RLP_GROUP_SIZE,
                max_thought_tokens=DEFAULT_RLP_MAX_THOUGHT_TOKENS,
                temperature=DEFAULT_RLP_TEMP, top_p=DEFAULT_RLP_TOP_P,
                ema_tau=DEFAULT_RLP_EMA_TAU, prompts_per_step=args.prompts_per_step,
                arch_cfg=arch_cfg, offload_ema=offload_ema, local_snapshot_dir=local_snap,
            )
            train_wall_s = perf_counter() - t0
            ld = ledger.to_dict()
            print(
                f"  Trained seed={seed} {arm}: flops={ld['total_model_flops']:.3e}, steps={ld['optimizer_steps']}, "
                f"wall={train_wall_s:.1f}s, reward={rlp_stats['mean_reward']:+.4f} (std={rlp_stats['mean_reward_std']:.4f}), "
                f"peak={ld['peak_allocated_gib']:.2f}/{ld['gpu_capacity_gib']:.1f} GiB ({ld['peak_vram_fraction']:.1%})",
                flush=True,
            )
            write_json_atomic(arm_dir / 'training_ledger.json', {
                'arm': arm, 'seed': seed, 'include_ntp_loss': include_ntp,
                'target_flops': args.target_flops, 'lr': args.lr,
                'train_wall_seconds': train_wall_s, 'ledger': ld, 'rlp_stats': rlp_stats,
                'final_cursor': cur,
            })
            write_json_atomic(arm_dir / 'step_logs.json', step_logs)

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
            write_json_atomic(comp_file, {
                'schema': 'phase2-arm-complete-v1',
                'arm': arm, 'seed': seed, 'include_ntp_loss': include_ntp,
                'target_flops': args.target_flops, 'lr': args.lr,
                'init_checkpoint': INIT_CHECKPOINT, 'revision': rev, 'tokenizer_sha256': tok_sha,
                'primary_manifest_sha256': primary_sha,
                'secondary_manifest_sha256': secondary_sha,
                'suite_sha256': suite_sha,
                'training_ledger': ld,
                'rlp_stats': rlp_stats,
                'eval': eval_info,
            })
            del model
            gc.collect()
            torch.cuda.empty_cache()

        s_sum = summarize_rlp_seed(args.baseline_run_dir, args.out_dir, seed, args.arms)
        if s_sum is not None:
            seed_summaries[seed] = s_sum
            write_json_atomic(seed_dir / 'rlp_seed_summary.json', s_sum)
            parts = [
                f"{a}-M0={s_sum['primary_contrasts'][f'{a}_vs_M0']['domain_balanced']['delta_log_ppl']:+.5f}"
                for a in args.arms
            ]
            print(
                f"=== RLP Seed {seed} COMPLETE | all-arm FLOP spread={s_sum['all_arm_flop_relative_spread']:.2%} | "
                f"{' | '.join(parts)} ===",
                flush=True,
            )

        master = {
            'schema': 'phase2-rlp-extension-summary-v1',
            'exploratory_registration': 'Post-hoc exploratory Phase II extension registered after observing M0-M4.',
            'gpu_name': gpu_name,
            'gpu_capacity_gib': gpu_cap_gib,
            'init_checkpoint': INIT_CHECKPOINT,
            'baseline_run_dir': str(args.baseline_run_dir),
            'arms': list(args.arms),
            'hyperparameters': {
                'target_flops': args.target_flops, 'lr': args.lr,
                'group_size': DEFAULT_RLP_GROUP_SIZE, 'max_thought_tokens': DEFAULT_RLP_MAX_THOUGHT_TOKENS,
                'temperature': DEFAULT_RLP_TEMP, 'top_p': DEFAULT_RLP_TOP_P,
                'ema_tau': DEFAULT_RLP_EMA_TAU, 'kl_beta': 0.0, 'passk_n': args.passk_n,
            },
            'pilot_report': pilot_report,
            'seeds': {str(k): v for k, v in sorted(seed_summaries.items())},
            'cross_seed_aggregate': aggregate_rlp_seeds(seed_summaries, args.arms),
        }
        write_json_atomic(args.out_dir / 'summary_phase2_rlp.json', master)

    print(f'RLP extension summary saved to {args.out_dir / "summary_phase2_rlp.json"}', flush=True)


if __name__ == '__main__':
    main()
