"""Comprehensive pre-manuscript scientific, statistical, FLOP-ledger, and multiple-comparison audit.

Audits all archived Phase I, Phase II confirmatory (M0-M4), Phase II exploratory RLP (M5-M6),
and Phase I exploratory CoT-assisted predictive evaluation (Notebook 09) evidence files.
Explicitly distinguishes:
  1. Within-corpus cluster-bootstrap uncertainty (conditional on fixed weights)
  2. Cross-training-seed uncertainty (n=3, df=2 exact Student-t 95% CIs and p-values)
  3. Cross-inference-seed uncertainty (n=3 stochastic decodes in Notebook 09)
and applies exact Holm-Bonferroni corrections per hypothesis family.
"""

import hashlib
import json
import math
from pathlib import Path

from scripts.phase2_flop_ledger import (
    causal_attn_fwd_flops,
    forward_pass_flops,
    kv_decode_flops,
    linear_fwd_flops_per_token,
    load_pretrain_arch_config,
    train_pass_flops,
)


def holm_bonferroni(pvals_by_name):
    """Exact step-down Holm-Bonferroni adjusted p-values preserving key order."""
    ordered = sorted(pvals_by_name.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return {k: adjusted[k] for k in pvals_by_name}

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'

# Exact two-sided Student-t critical value and CDF for df = 2:
# For df = 2, F(t) = 0.5 + t / (2 * sqrt(t^2 + 2)), so two-sided p = 1 - |t| / sqrt(t^2 + 2)
# and t_{0.975, df=2} = sqrt(2 * 0.95^2 / (1 - 0.95^2)) = 4.302652729911275
T_CRIT_DF2_95 = math.sqrt(2.0 * (0.95 ** 2) / (1.0 - 0.95 ** 2))


def student_t_df2_stats(values):
    """Exact cross-seed Student-t inference for n=3 independent training seeds (df=2)."""
    n = len(values)
    if n != 3:
        raise ValueError(f'Expected n=3 training seeds, got {n}')
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    half_width = T_CRIT_DF2_95 * se
    if se == 0.0:
        t_stat = float('inf') if mean != 0.0 else 0.0
        p_two = 0.0 if mean != 0.0 else 1.0
    else:
        t_stat = mean / se
        p_two = max(0.0, min(1.0, 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)))
    return {
        'n_seeds': n,
        'df': 2,
        'values': values,
        'mean': mean,
        'sd': sd,
        'se': se,
        't_stat': t_stat,
        't_crit_95': T_CRIT_DF2_95,
        'seed_ci95': [mean - half_width, mean + half_width],
        'p_seed_two_sided': p_two,
        'all_same_sign': all(v > 0 for v in values) or all(v < 0 for v in values),
        'within_practical_equiv_0p01': abs(mean) < 0.01 and max(abs(mean - half_width), abs(mean + half_width)) < 0.01,
    }


def audit_artifact_integrity():
    required = [
        'source_audit.json',
        'phase1_frozen_manifest.json',
        'phase1_secondary_manifest.json',
        'phase1_primary_benchmark.json',
        'phase1_primary_decomposition.json',
        'phase1_secondary_benchmark.json',
        'phase1_reasoning_suite.json',
        'phase1_reasoning_benchmark.json',
        'phase1_cot_predictive_results.json',
        'phase2_pool_manifest.json',
        'phase2_pilot_l4_v1.json',
        'phase2_gate3_training_check.json',
        'phase2_experiment_results.json',
        'phase2_rlp_extension_results.json',
    ]
    files = {}
    for name in required:
        p = EVIDENCE / name
        if not p.is_file():
            raise FileNotFoundError(f'Missing archived evidence file: {p}')
        raw = p.read_bytes()
        data = json.loads(raw)
        files[name] = {
            'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest(),
            'exit_status': data.get('exit_status'),
        }

    p1_pri_sha = hashlib.sha256((EVIDENCE / 'phase1_frozen_manifest.json').read_bytes()).hexdigest()
    p1_sec_sha = hashlib.sha256((EVIDENCE / 'phase1_secondary_manifest.json').read_bytes()).hexdigest()
    suite_sha = hashlib.sha256((EVIDENCE / 'phase1_reasoning_suite.json').read_bytes()).hexdigest()

    p2 = json.loads((EVIDENCE / 'phase2_experiment_results.json').read_text())
    rlp = json.loads((EVIDENCE / 'phase2_rlp_extension_results.json').read_text())
    cot = json.loads((EVIDENCE / 'phase1_cot_predictive_results.json').read_text())
    pool = json.loads((EVIDENCE / 'phase2_pool_manifest.json').read_text())

    manifest_binding = {
        'primary_manifest_matches_phase2': p2['summary']['primary_manifest_sha256'] == p1_pri_sha,
        'secondary_manifest_matches_phase2': p2['summary']['secondary_manifest_sha256'] == p1_sec_sha,
        'suite_matches_phase2': p2['summary']['suite_sha256'] == suite_sha,
        'primary_manifest_matches_cot': cot['summary']['primary_manifest_sha256'] == p1_pri_sha,
        'secondary_manifest_matches_cot': cot['summary']['secondary_manifest_sha256'] == p1_sec_sha,
        'rlp_pool_matches_phase2': rlp['summary']['pilot_report']['contract']['pool_train_sha256'] == p2['summary']['pool_train_sha256'],
        'pool_train_sha_matches_manifest': pool['train_sha256'] == p2['summary']['pool_train_sha256'],
        'all_runs_exit_zero': all(
            d.get('exit_status') == 0 for d in (p2, rlp, cot)
        ),
    }
    return {
        'required_files_present': len(files),
        'manifest_binding': manifest_binding,
        'all_integrity_checks_passed': all(manifest_binding.values()),
        'files': files,
    }


def audit_flop_ledgers():
    cfg = load_pretrain_arch_config()
    lin_tok = linear_fwd_flops_per_token(cfg)
    # Cross-check dense matmul FLOPs against exact K2-Horizon-0.9B config
    L = cfg['num_hidden_layers']
    d = cfg['hidden_size']
    d_ff = cfg['intermediate_size']
    n_q = cfg['num_attention_heads']
    n_kv = cfg['num_key_value_heads']
    hd = cfg['head_dim']
    v = cfg['vocab_size']
    non_embed_params = L * (d * (n_q + 2 * n_kv) * hd + (n_q * hd) * d + 3 * d * d_ff) + d * v
    assert lin_tok == 2 * non_embed_params, f'Linear FLOP formula mismatch: {lin_tok} != {2 * non_embed_params}'
    assert train_pass_flops(cfg, 128, grad_checkpointing=True) == 4 * forward_pass_flops(cfg, 128)
    assert train_pass_flops(cfg, 128, grad_checkpointing=False) == 3 * forward_pass_flops(cfg, 128)
    assert kv_decode_flops(cfg, 100, 10) == 10 * lin_tok + 4 * L * n_q * hd * (10 * 100 + 55)
    assert causal_attn_fwd_flops(cfg, 10) == 4 * L * n_q * hd * 55

    p2 = json.loads((EVIDENCE / 'phase2_experiment_results.json').read_text())['summary']
    rlp = json.loads((EVIDENCE / 'phase2_rlp_extension_results.json').read_text())['summary']

    per_seed = {}
    all_checks_ok = True
    for s in ('42', '43', '44'):
        flops = {}
        vram = {}
        steps = {}
        gold_bytes = {}
        tokens = {}
        for arm in ('M1', 'M2', 'M3', 'M4'):
            ld = p2['seeds'][s]['ledgers'][arm]
            flops[arm] = ld['total_model_flops']
            vram[arm] = ld['peak_vram_fraction']
            steps[arm] = ld['optimizer_steps']
            gold_bytes[arm] = ld['gold_answer_bytes']
            tokens[arm] = {'train': ld['train_tokens_total'], 'gen': ld['generated_tokens']}
        for arm in ('M5', 'M6'):
            ld = rlp['seeds'][s]['ledgers'][arm]
            flops[arm] = ld['total_model_flops']
            vram[arm] = ld['peak_vram_fraction']
            steps[arm] = ld['optimizer_steps']
            gold_bytes[arm] = ld['gold_answer_bytes']
            tokens[arm] = {'train': ld['train_tokens_total'], 'gen': ld['generated_tokens']}
        f_vals = list(flops.values())
        spread_m1_m4 = (max(flops[a] for a in ('M1', 'M2', 'M3', 'M4')) - min(flops[a] for a in ('M1', 'M2', 'M3', 'M4'))) / max(flops[a] for a in ('M1', 'M2', 'M3', 'M4'))
        spread_all6 = (max(f_vals) - min(f_vals)) / max(f_vals)
        pure_rl_zero_gold = (gold_bytes['M2'] == 0) and (gold_bytes['M5'] == 0)
        vram_ok = all(v <= 0.85 for v in vram.values())
        spread_ok = (spread_m1_m4 <= 0.05) and (spread_all6 <= 0.05)
        all_checks_ok = all_checks_ok and pure_rl_zero_gold and vram_ok and spread_ok
        per_seed[s] = {
            'flops_by_arm': flops,
            'spread_confirmatory_m1_m4': spread_m1_m4,
            'spread_all_6_arms': spread_all6,
            'peak_vram_by_arm': vram,
            'optimizer_steps_by_arm': steps,
            'gold_answer_bytes_by_arm': gold_bytes,
            'tokens_by_arm': tokens,
            'checks': {
                'spread_le_5pct': spread_ok,
                'vram_le_85pct': vram_ok,
                'pure_rl_m2_m5_zero_gold_bytes': pure_rl_zero_gold,
            },
        }

    return {
        'formula_verified': True,
        'non_embedding_matmul_params': non_embed_params,
        'linear_fwd_flops_per_token': lin_tok,
        'target_flops': 3.0e15,
        'equiv_cpt_tokens_6ND': 3.0e15 / (3.0 * lin_tok),
        'equiv_cpt_tokens_8ND_grad_ckpt': 3.0e15 / (4.0 * lin_tok),
        'hyperparameter_disclosure': {
            'confirmatory_M1_M4_lr': p2['hyperparameters']['lr'],
            'exploratory_M5_M6_lr': rlp['hyperparameters']['lr'],
            'M5_M6_prompts_per_step': 4,
            'note': (
                'M5 and M6 used NVIDIA RLP Appendix 10 lr=1e-6 with 4-prompt batch accumulation because '
                'Pilot v2 showed lr=5e-6 with batch=1 caused empty-thought collapse in 6 steps. '
                'Consequently, M6 vs M5 is 100% hyperparameter-matched (34-37 steps, lr=1e-6), whereas '
                'cross-family comparisons of M5/M6 against M1-M4 (lr=5e-6, 96-1030 steps) reflect both '
                'objective differences and the learning-rate/step-count regime required for stable RLP.'
            ),
        },
        'all_ledger_checks_passed': all_checks_ok,
        'per_seed': per_seed,
    }


def audit_phase1_statistics():
    pri = json.loads((EVIDENCE / 'phase1_primary_benchmark.json').read_text())['summary']
    dec = json.loads((EVIDENCE / 'phase1_primary_decomposition.json').read_text())
    sec = json.loads((EVIDENCE / 'phase1_secondary_benchmark.json').read_text())['summary']
    rea = json.loads((EVIDENCE / 'phase1_reasoning_benchmark.json').read_text())['summary']
    cot = json.loads((EVIDENCE / 'phase1_cot_predictive_results.json').read_text())['summary']

    sec_fixed = sec['contrasts']['focal_fixed_yarn_rl_math1_vs_mid2']
    sec_pvals = {}
    for dom, dinfo in sorted(sec_fixed['domains'].items()):
        ci = dinfo['delta_log_ppl_ci95']
        sec_pvals[dom] = {
            'delta_log_ppl': dinfo['delta_log_ppl'],
            'ci95': ci,
            'ci95_excludes_zero': (ci[0] > 0.0) or (ci[1] < 0.0),
        }

    # Notebook 09 CoT multiple comparisons (3 post-RL checkpoints x 2 CoT budgets = 6 contrasts for absolute & DiD)
    cot_abs_p = {}
    cot_did_p = {}
    cot_dom_did_p = {}
    for name, blk in sorted(cot['paired_contrasts_vs_base'].items()):
        for b in ('cot_64', 'cot_128'):
            cot_abs_p[f'{name}__{b}'] = blk['overall'][b]['p_two_sided']
            cot_did_p[f'{name}__did_{b}'] = blk['overall'][f'did_{b}']['p_two_sided']
        for dom, dblk in sorted(blk['per_domain'].items()):
            cot_dom_did_p[f'{name}__{dom}__did_cot_128'] = dblk['did_cot_128']['p_two_sided']

    inter = dec['crossed_2x2']['interaction_rl_yarn_minus_default']
    return {
        'primary_focal': {
            'native_delta': pri['focal']['native']['domain_balanced']['delta_log_ppl'],
            'native_ci95': pri['focal']['native']['domain_balanced']['delta_log_ppl_ci95'],
            'fixed_yarn_delta': pri['focal']['fixed_rl_rope']['domain_balanced']['delta_log_ppl'],
            'fixed_yarn_ci95': pri['focal']['fixed_rl_rope']['domain_balanced']['delta_log_ppl_ci95'],
            'fixed_mid_delta': pri['focal']['fixed_mid_rope']['domain_balanced']['delta_log_ppl'],
            'fixed_mid_ci95': pri['focal']['fixed_mid_rope']['domain_balanced']['delta_log_ppl_ci95'],
            'rope_interaction': inter,
            'rope_confound_share_pct': 100.0 * (1.0 - abs(pri['focal']['fixed_rl_rope']['domain_balanced']['delta_log_ppl']) / abs(pri['focal']['native']['domain_balanced']['delta_log_ppl'])),
        },
        'secondary_focal_fixed_yarn': {
            'native_delta': sec['contrasts']['focal_native_rl_math1_vs_mid2']['domain_balanced']['delta_log_ppl'],
            'macro_delta': sec_fixed['domain_balanced']['delta_log_ppl'],
            'macro_ci95': sec_fixed['domain_balanced']['delta_log_ppl_ci95'],
            'per_domain': sec_pvals,
        },
        'reasoning_sharpening_summary': {
            cfg_key: {
                'retention_letter': cfg_val['retention_mcq']['accuracy_letter'],
                'test_id_raw_cot_strict': cfg_val['greedy_summary']['test_id__raw_cot']['strict_accuracy'],
                'test_ood_raw_cot_strict': cfg_val['greedy_summary']['test_ood__raw_cot']['strict_accuracy'],
                'test_ood_pass1': cfg_val['passk_summary'].get('test_ood__raw_cot', {}).get('strict', {}).get('pass@1'),
                'test_ood_pass16': cfg_val['passk_summary'].get('test_ood__raw_cot', {}).get('strict', {}).get('pass@16'),
            }
            for cfg_key, cfg_val in rea['configurations'].items()
        },
        'cot_eval_holm_bonferroni': {
            'uncertainty_note': (
                'Notebook 09 evaluates 4 fixed released checkpoints (1 training realization each): '
                'cluster-bootstrap 95% CIs reflect target-position/document sampling uncertainty across 1,000 positions, '
                'while SD across inference seeds (101, 102, 103) reflects stochastic decoding variance ONLY (not training-seed variance).'
            ),
            'overall_abs_cot_raw_p': cot_abs_p,
            'overall_abs_cot_holm_p': holm_bonferroni(cot_abs_p),
            'overall_did_raw_p': cot_did_p,
            'overall_did_holm_p': holm_bonferroni(cot_did_p),
            'per_domain_did_cot128_holm_p': holm_bonferroni(cot_dom_did_p),
        },
    }


def audit_phase2_seed_vs_document_uncertainty():
    p2 = json.loads((EVIDENCE / 'phase2_experiment_results.json').read_text())['summary']
    rlp = json.loads((EVIDENCE / 'phase2_rlp_extension_results.json').read_text())['summary']
    seeds = ('42', '43', '44')

    # 1. Confirmatory family (M0-M4)
    conf_primary = {}
    conf_secondary = {}
    for label, key in (
        ('M1_vs_M0', 'M1_vs_M0'),
        ('H1_M2_vs_M0', 'H1_M2_vs_M0'),
        ('M3_vs_M0', 'M3_vs_M0'),
        ('M4_vs_M0', 'M4_vs_M0'),
        ('H2_M2_vs_M1', 'H2_M2_vs_M1'),
        ('M2_vs_M4', 'M2_vs_M4'),
    ):
        pri_vals = [p2['seeds'][s]['primary_contrasts'][key]['domain_balanced']['delta_log_ppl'] for s in seeds]
        sec_vals = [p2['seeds'][s]['secondary_contrasts'][key]['domain_balanced']['delta_log_ppl'] for s in seeds]
        pri_within_p = [p2['seeds'][s]['primary_contrasts'][key].get('bootstrap_p_two_sided') for s in seeds]
        sec_within_p = [p2['seeds'][s]['secondary_contrasts'][key].get('bootstrap_p_two_sided') for s in seeds]
        conf_primary[label] = {**student_t_df2_stats(pri_vals), 'within_seed_doc_bootstrap_p': pri_within_p}
        conf_secondary[label] = {**student_t_df2_stats(sec_vals), 'within_seed_doc_bootstrap_p': sec_within_p}

    # Confirmatory Holm-Bonferroni on cross-seed t-test p-values for pre-registered H1 & H2
    conf_h12_seed_p = {
        'H1_M2_vs_M0': conf_primary['H1_M2_vs_M0']['p_seed_two_sided'],
        'H2_M2_vs_M1': conf_primary['H2_M2_vs_M1']['p_seed_two_sided'],
    }
    conf_h12_holm_per_seed = {
        s: p2['seeds'][s]['confirmatory_primary_holm'] for s in seeds
    }

    # 2. Exploratory RLP family (M5-M6)
    exp_primary = {}
    exp_secondary = {}
    for key in ('M5_vs_M0', 'M6_vs_M0', 'M6_vs_M5', 'M5_vs_M2', 'M6_vs_M2', 'M5_vs_M1', 'M6_vs_M1', 'M5_vs_M4', 'M6_vs_M4'):
        pri_vals = [rlp['seeds'][s]['primary_contrasts'][key]['domain_balanced']['delta_log_ppl'] for s in seeds]
        sec_vals = [rlp['seeds'][s]['secondary_contrasts'][key]['domain_balanced']['delta_log_ppl'] for s in seeds]
        pri_within_p = [rlp['seeds'][s]['primary_contrasts'][key]['bootstrap_p_two_sided'] for s in seeds]
        sec_within_p = [rlp['seeds'][s]['secondary_contrasts'][key]['bootstrap_p_two_sided'] for s in seeds]
        exp_primary[key] = {**student_t_df2_stats(pri_vals), 'within_seed_doc_bootstrap_p': pri_within_p}
        exp_secondary[key] = {**student_t_df2_stats(sec_vals), 'within_seed_doc_bootstrap_p': sec_within_p}

    # Holm-Bonferroni across the 3 core exploratory RLP contrasts (M5_vs_M0, M6_vs_M0, M6_vs_M5) at seed level (df=2)
    exp_core_pri_p = {k: exp_primary[k]['p_seed_two_sided'] for k in ('M5_vs_M0', 'M6_vs_M0', 'M6_vs_M5')}
    exp_core_sec_p = {k: exp_secondary[k]['p_seed_two_sided'] for k in ('M5_vs_M0', 'M6_vs_M0', 'M6_vs_M5')}

    # 3. Cross-seed Student-t inference on reasoning & retention deltas vs M0
    m0_r = p2['seeds']['42']['reasoning']['M0']
    m0_base = {
        'retention_letter': m0_r['retention_mcq']['accuracy_letter'],
        'test_id_strict': m0_r['greedy_summary']['test_id__raw_cot']['strict_accuracy'],
        'test_ood_strict': m0_r['greedy_summary']['test_ood__raw_cot']['strict_accuracy'],
        'test_ood_pass1': m0_r['passk_summary']['test_ood__raw_cot']['strict']['pass@1'],
        'test_ood_pass16': m0_r['passk_summary']['test_ood__raw_cot']['strict']['pass@16'],
    }
    reasoning_seed_deltas = {}
    for arm, src in (
        ('M1', p2), ('M2', p2), ('M3', p2), ('M4', p2), ('M5', rlp), ('M6', rlp),
    ):
        arm_d = {}
        for metric, getter in (
            ('retention_letter', lambda r: r['retention_mcq']['accuracy_letter']),
            ('test_id_strict', lambda r: r['greedy_summary']['test_id__raw_cot']['strict_accuracy']),
            ('test_ood_strict', lambda r: r['greedy_summary']['test_ood__raw_cot']['strict_accuracy']),
            ('test_ood_pass1', lambda r: r['passk_summary']['test_ood__raw_cot']['strict']['pass@1']),
            ('test_ood_pass16', lambda r: r['passk_summary']['test_ood__raw_cot']['strict']['pass@16']),
        ):
            vals = [getter(src['seeds'][s]['reasoning'][arm]) - m0_base[metric] for s in seeds]
            arm_d[metric] = student_t_df2_stats(vals)
        reasoning_seed_deltas[arm] = arm_d

    return {
        'df2_t_crit_95': T_CRIT_DF2_95,
        'confirmatory_M0_M4_primary': conf_primary,
        'confirmatory_M0_M4_secondary': conf_secondary,
        'confirmatory_H1_H2_within_seed_holm': conf_h12_holm_per_seed,
        'confirmatory_H1_H2_cross_seed_df2_raw_p': conf_h12_seed_p,
        'confirmatory_H1_H2_cross_seed_df2_holm_p': holm_bonferroni(conf_h12_seed_p),
        'exploratory_M5_M6_primary': exp_primary,
        'exploratory_M5_M6_secondary': exp_secondary,
        'exploratory_core3_primary_df2_holm_p': holm_bonferroni(exp_core_pri_p),
        'exploratory_core3_secondary_df2_holm_p': holm_bonferroni(exp_core_sec_p),
        'reasoning_deltas_vs_M0_df2': reasoning_seed_deltas,
    }


def main():
    report = {
        'schema': 'final-scientific-audit-v1',
        'integrity': audit_artifact_integrity(),
        'flop_ledgers': audit_flop_ledgers(),
        'phase1': audit_phase1_statistics(),
        'phase2_seed_vs_document': audit_phase2_seed_vs_document_uncertainty(),
    }
    out = EVIDENCE / 'final_scientific_audit.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {out} ({out.stat().st_size} bytes)')

    # Concise console audit summary
    print('\n=== 1. INTEGRITY & LEDGERS ===')
    print('Integrity passed:', report['integrity']['all_integrity_checks_passed'])
    print('FLOP ledgers passed:', report['flop_ledgers']['all_ledger_checks_passed'])
    for s, info in report['flop_ledgers']['per_seed'].items():
        print(f"  Seed {s}: spread(M1-M4)={info['spread_confirmatory_m1_m4']:.2%}, spread(M1-M6)={info['spread_all_6_arms']:.2%}, checks={info['checks']}")

    print('\n=== 2. PHASE II: WITHIN-SEED DOC BOOTSTRAP vs CROSS-SEED t(df=2) ===')
    p2s = report['phase2_seed_vs_document']
    for group_name, blk in (
        ('Confirmatory Primary (M0-M4)', p2s['confirmatory_M0_M4_primary']),
        ('Exploratory Primary (M5-M6)', p2s['exploratory_M5_M6_primary']),
        ('Exploratory Secondary (M5-M6)', p2s['exploratory_M5_M6_secondary']),
    ):
        print(f'-- {group_name} --')
        for k, st in blk.items():
            ci = st['seed_ci95']
            print(f"  {k:12s}: mean={st['mean']:+.5f} SD={st['sd']:.5f} | df=2 CI95=[{ci[0]:+.5f}, {ci[1]:+.5f}] p_seed={st['p_seed_two_sided']:.4f} | doc_p={[round(x,4) if x is not None else None for x in st['within_seed_doc_bootstrap_p']]}")

    print('\n=== 3. HOLM-BONFERRONI CROSS-SEED (df=2) ===')
    print('Confirmatory H1/H2 cross-seed Holm p:', p2s['confirmatory_H1_H2_cross_seed_df2_holm_p'])
    print('Exploratory Core3 Primary cross-seed Holm p:', p2s['exploratory_core3_primary_df2_holm_p'])
    print('Exploratory Core3 Secondary cross-seed Holm p:', p2s['exploratory_core3_secondary_df2_holm_p'])

    print('\n=== 4. PHASE II REASONING DELTAS vs M0 (df=2) ===')
    for arm, dm in p2s['reasoning_deltas_vs_M0_df2'].items():
        ood = dm['test_ood_strict']
        ret = dm['retention_letter']
        idp = dm['test_id_strict']
        print(f"  {arm}: ΔID={idp['mean']:+.3f} (p_seed={idp['p_seed_two_sided']:.3f}) | ΔOOD={ood['mean']:+.3f} [{ood['seed_ci95'][0]:+.3f},{ood['seed_ci95'][1]:+.3f}] (p_seed={ood['p_seed_two_sided']:.3f}) | Δret={ret['mean']:+.3f} (p_seed={ret['p_seed_two_sided']:.3f})")

    print('\n=== 5. PHASE I CoT EVAL HOLM-BONFERRONI (n=1,000) ===')
    ch = report['phase1']['cot_eval_holm_bonferroni']
    print('Abs CoT Holm p:', {k: round(v, 4) for k, v in ch['overall_abs_cot_holm_p'].items()})
    print('DiD CoT Holm p:', {k: round(v, 4) for k, v in ch['overall_did_holm_p'].items()})
    sig_dom = {k: round(v, 4) for k, v in ch['per_domain_did_cot128_holm_p'].items() if v < 0.05}
    print('Per-domain DiD128 surviving 24-test Holm (p<0.05):', sig_dom)


if __name__ == '__main__':
    main()
