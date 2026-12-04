"""Compute 2x2 crossed-RoPE decomposition and outlet subgroup sensitivity for Phase I primary scores."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from scripts.summarize_phase1 import load_rows, summarize


def bootstrap_interaction(m_def, m_yarn, r_def, r_yarn, draws=10_000, seed=42):
    """Stratified cluster bootstrap of [r_yarn - m_yarn] - [r_def - m_def]."""
    by_dom = {}
    for a, b, c, d in zip(m_def, m_yarn, r_def, r_yarn):
        if len({a['id'], b['id'], c['id'], d['id']}) != 1:
            raise ValueError('Mismatched document ordering across 2x2 RoPE score files')
        dom = a['domain']
        by_dom.setdefault(dom, []).append((
            a['scored_tokens'],
            (d['nll_sum'] - b['nll_sum']) - (c['nll_sum'] - a['nll_sum']),
        ))

    def point(sample_map):
        per_dom = {}
        tot_tok, tot_diff = 0, 0.0
        for dom, items in sample_map.items():
            toks = sum(t for t, _ in items)
            diff = sum(v for _, v in items)
            per_dom[dom] = diff / toks
            tot_tok += toks
            tot_diff += diff
        macro = sum(per_dom.values()) / len(per_dom)
        return macro, tot_diff / tot_tok, per_dom

    macro_pt, tw_pt, dom_pt = point(by_dom)
    rng = random.Random(seed)
    macro_draws, tw_draws = [], []
    dom_draws = {dom: [] for dom in by_dom}
    for _ in range(draws):
        sampled = {dom: rng.choices(items, k=len(items)) for dom, items in by_dom.items()}
        m, tw, dm = point(sampled)
        macro_draws.append(m)
        tw_draws.append(tw)
        for dom, val in dm.items():
            dom_draws[dom].append(val)

    def ci95(vals):
        ordered = sorted(vals)
        lo = ordered[int(0.025 * len(ordered))]
        hi = ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]
        return [lo, hi]

    return {
        'domain_balanced': {'interaction_delta_log_ppl': macro_pt, 'ci95': ci95(macro_draws)},
        'token_weighted': {'interaction_delta_log_ppl': tw_pt, 'ci95': ci95(tw_draws)},
        'domains': {dom: {'interaction_delta_log_ppl': dom_pt[dom], 'ci95': ci95(dom_draws[dom])} for dom in by_dom},
    }


def filter_subset(rows, predicate):
    return [row for row in rows if predicate(row)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    files = {
        'mid_def': args.bench_dir / 'mid_2_47684__rope_mid_2_47684.jsonl',
        'mid_yarn': args.bench_dir / 'mid_2_47684__rope_rl_math1.jsonl',
        'rl_def': args.bench_dir / 'rl_math1__rope_mid_2_47684.jsonl',
        'rl_yarn': args.bench_dir / 'rl_math1__rope_rl_math1.jsonl',
    }
    rows = {k: load_rows(p) for k, p in files.items()}
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()}

    # 2x2 contrasts required by PROTOCOL.md line 18
    within_weight_mid = summarize(rows['mid_def'], rows['mid_yarn'], draws=10_000, seed=42)
    within_weight_rl = summarize(rows['rl_def'], rows['rl_yarn'], draws=10_000, seed=42)
    within_rope_def = summarize(rows['mid_def'], rows['rl_def'], draws=10_000, seed=42)
    within_rope_yarn = summarize(rows['mid_yarn'], rows['rl_yarn'], draws=10_000, seed=42)
    native = summarize(rows['mid_def'], rows['rl_yarn'], draws=10_000, seed=42)
    interaction = bootstrap_interaction(rows['mid_def'], rows['mid_yarn'], rows['rl_def'], rows['rl_yarn'])

    # Outlet subgroup sensitivity inside open_news (Global Voices vs EFF Deeplinks)
    subgroups = {}
    for label, pred in (
        ('global_voices_only', lambda r: r['id'].startswith('gv-')),
        ('eff_deeplinks_only', lambda r: r['id'].startswith('eff-')),
        ('wiki_plus_global_voices', lambda r: r['domain'] == 'wikipedia_english' or r['id'].startswith('gv-')),
        ('wiki_plus_eff_deeplinks', lambda r: r['domain'] == 'wikipedia_english' or r['id'].startswith('eff-')),
    ):
        subgroups[label] = {
            'native': summarize(filter_subset(rows['mid_def'], pred), filter_subset(rows['rl_yarn'], pred), draws=10_000, seed=42),
            'fixed_rl_rope': summarize(filter_subset(rows['mid_yarn'], pred), filter_subset(rows['rl_yarn'], pred), draws=10_000, seed=42),
            'fixed_mid_rope': summarize(filter_subset(rows['mid_def'], pred), filter_subset(rows['rl_def'], pred), draws=10_000, seed=42),
        }

    report = {
        'kind': 'phase1_primary_decomposition',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'input_sha256': digests,
        'crossed_2x2': {
            'native_rl_minus_mid': native,
            'within_rope_default_rl_minus_mid': within_rope_def,
            'within_rope_yarn_rl_minus_mid': within_rope_yarn,
            'within_weight_mid_yarn_minus_default': within_weight_mid,
            'within_weight_rl_yarn_minus_default': within_weight_rl,
            'interaction_rl_yarn_minus_default': interaction,
        },
        'open_news_subgroup_sensitivity': subgroups,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print("=== 2x2 RoPE Decomposition (macro Δlog-PPL, 95% CI) ===")
    for k, v in (
        ('native (rl_yarn - mid_def)', native['domain_balanced']),
        ('within_rope_yarn (rl - mid)', within_rope_yarn['domain_balanced']),
        ('within_rope_default (rl - mid)', within_rope_def['domain_balanced']),
        ('within_weight_mid (yarn - def)', within_weight_mid['domain_balanced']),
        ('within_weight_rl (yarn - def)', within_weight_rl['domain_balanced']),
    ):
        print(f"  {k:34s}: {v['delta_log_ppl']:+.6f}  [{v['delta_log_ppl_ci95'][0]:+.6f}, {v['delta_log_ppl_ci95'][1]:+.6f}]")
    ib = interaction['domain_balanced']
    print(f"  {'interaction (yarn_eff_rl - mid)':34s}: {ib['interaction_delta_log_ppl']:+.6f}  [{ib['ci95'][0]:+.6f}, {ib['ci95'][1]:+.6f}]")

    print("\n=== Open News Subgroup Sensitivity (fixed_rl_rope vs fixed_mid_rope vs native) ===")
    for label, res in subgroups.items():
        fy = res['fixed_rl_rope']['domain_balanced']
        fm = res['fixed_mid_rope']['domain_balanced']
        nv = res['native']['domain_balanced']
        print(f"  {label:24s} | native={nv['delta_log_ppl']:+.5f} | fixed_YaRN={fy['delta_log_ppl']:+.5f} [{fy['delta_log_ppl_ci95'][0]:+.5f}, {fy['delta_log_ppl_ci95'][1]:+.5f}] | fixed_def={fm['delta_log_ppl']:+.5f} [{fm['delta_log_ppl_ci95'][0]:+.5f}, {fm['delta_log_ppl_ci95'][1]:+.5f}]")


if __name__ == '__main__':
    main()
