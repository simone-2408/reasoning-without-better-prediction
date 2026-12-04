"""Deterministically generate and freeze the Phase II shared training/validation math pool."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from scripts.build_phase1_reasoning_suite import FEW_SHOT_EXAMPLES
from scripts.phase2_verifier import verify_rlvr_response
from scripts.score_raw_nll import ROOT

PHASE2_SEEDS = {
    'train': 2026120201,
    'val': 2026120202,
}
TRAIN_PER_FAMILY = 1000   # 3,000 total unique ID training items
VAL_PER_FAMILY = 20       # 60 total unique ID validation items for Gate 3 mixed-success check
MOD_PRIMES = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]


def gen_p2_multi_step(rng, template_idx):
    a, b = rng.randint(45, 299), rng.randint(17, 79)
    c, d = rng.randint(31, 149), rng.randint(13, 59)
    e = rng.randint(50, 999)
    p1 = a * b
    p2 = c * d
    if template_idx == 0:
        q = f'Compute ({a} * {b}) + ({c} * {d}) - {e}. Give the exact integer result.'
        s1 = p1 + p2
        ans = s1 - e
        sol = (
            f'First multiply {a} * {b} = {p1} and {c} * {d} = {p2}. '
            f'Add them: {p1} + {p2} = {s1}. Subtract {e}: {s1} - {e} = {ans}.'
        )
    else:
        q = f'Evaluate the integer expression ({a} * {b}) - ({c} * {d}) + {e}.'
        s1 = p1 - p2
        ans = s1 + e
        sol = (
            f'First multiply {a} * {b} = {p1} and {c} * {d} = {p2}. '
            f'Subtract: {p1} - {p2} = {s1}. Add {e}: {s1} + {e} = {ans}.'
        )
    return q, sol, ans


def gen_p2_linear_two_sided(rng, template_idx):
    diff_a = rng.randint(7, 43)
    c = rng.randint(5, 45)
    a = c + diff_a
    x = rng.randint(-65, 85)
    if x == 0:
        x = 23
    b = rng.randint(-180, 180)
    d = diff_a * x + b
    sb = '+' if b >= 0 else '-'
    sd = '+' if d >= 0 else '-'
    if template_idx == 0:
        q = f'Solve for the integer x: {a}*x {sb} {abs(b)} = {c}*x {sd} {abs(d)}.'
    else:
        q = f'Find the exact integer value of x that satisfies {a}x {sb} {abs(b)} = {c}x {sd} {abs(d)}.'
    rhs = d - b
    assert a * x + b == c * x + d and rhs == diff_a * x
    sol = (
        f'Subtract {c}*x from both sides: ({a} - {c})*x = {diff_a}*x. '
        f'Move constants to the right: {d} - ({b}) = {rhs}. '
        f'Divide by {diff_a}: x = {rhs} / {diff_a} = {x}.'
    )
    return q, sol, x


def gen_p2_modular(rng, template_idx):
    m = rng.choice(MOD_PRIMES)
    a, b, c = rng.randint(85, 490), rng.randint(45, 340), rng.randint(25, 250)
    am, bm, cm = a % m, b % m, c % m
    abm = (am * bm) % m
    if template_idx == 0:
        ans = (a * b + c) % m
        q = f'What is the remainder when ({a} * {b} + {c}) is divided by {m}?'
        sol = (
            f'Reduce modulo {m}: {a} mod {m} = {am}, {b} mod {m} = {bm}, {c} mod {m} = {cm}. '
            f'Multiply: ({am} * {bm}) mod {m} = {abm}. '
            f'Add {cm}: ({abm} + {cm}) mod {m} = {ans}.'
        )
    else:
        ans = (a * b - c) % m
        q = f'Compute ({a} * {b} - {c}) mod {m} as an integer between 0 and {m - 1}.'
        sol = (
            f'Reduce modulo {m}: {a} mod {m} = {am}, {b} mod {m} = {bm}, {c} mod {m} = {cm}. '
            f'Multiply: ({am} * {bm}) mod {m} = {abm}. '
            f'Subtract {cm}: ({abm} - {cm}) mod {m} = {ans}.'
        )
    return q, sol, ans


FAMILIES = (
    ('multi_step_arithmetic', gen_p2_multi_step),
    ('linear_equation', gen_p2_linear_two_sided),
    ('modular_arithmetic', gen_p2_modular),
)


def load_phase1_forbidden_questions():
    suite_path = ROOT / 'evidence/phase1_reasoning_suite.json'
    suite = json.loads(suite_path.read_text(encoding='utf-8'))
    forbidden = {ex['question'] for ex in FEW_SHOT_EXAMPLES}
    for split in ('calibration_val', 'test_id', 'test_ood'):
        for item in suite[split]:
            forbidden.add(item['question'])
    return forbidden, hashlib.sha256(suite_path.read_bytes()).hexdigest()


def generate_split(split_name, per_family, seed, seen_questions):
    rng = random.Random(seed)
    items = []
    for fam, fn in FAMILIES:
        generated = 0
        while generated < per_family:
            tpl = generated % 2
            q, sol, ans = fn(rng, tpl)
            if q in seen_questions:
                continue
            # Self-verify derivation + strict verifier agreement
            full_completion = f' {sol}\nFINAL: {ans}'
            ver = verify_rlvr_response(full_completion, ans)
            if ver['reward'] != 1.0 or ver['parsed'] != ans:
                raise RuntimeError(f'Generated item failed self-verification: {q}')
            seen_questions.add(q)
            items.append({
                'id': f'p2_{split_name}_{fam[:4]}_{generated + 1:04d}',
                'split': split_name,
                'family': fam,
                'template_variant': tpl,
                'question': q,
                'solution': sol,
                'expected': ans,
                'cpt_document': f'Question: {q}\nSolution: {sol}\nFINAL: {ans}\n',
                'sft_completion': f' {sol}\nFINAL: {ans}\n',
                'gold_answer_bytes': len(f'{sol}\nFINAL: {ans}'.encode('utf-8')),
            })
            generated += 1
    # Deterministic interleave across families so any prefix of length K is family-balanced
    interleaved = []
    for i in range(per_family):
        for fam_idx in range(len(FAMILIES)):
            interleaved.append(items[fam_idx * per_family + i])
    return interleaved


def build_phase2_pool(train_per_family=TRAIN_PER_FAMILY, val_per_family=VAL_PER_FAMILY):
    seen, phase1_suite_sha = load_phase1_forbidden_questions()
    val_items = generate_split('val', val_per_family, PHASE2_SEEDS['val'], seen)
    train_items = generate_split('train', train_per_family, PHASE2_SEEDS['train'], seen)
    return {
        'schema': 'phase2-math-pool-v1',
        'seeds': PHASE2_SEEDS,
        'phase1_reasoning_suite_sha256': phase1_suite_sha,
        'families': [fam for fam, _ in FAMILIES],
        'counts': {
            'train': len(train_items),
            'val': len(val_items),
            'train_by_family': dict(Counter(x['family'] for x in train_items)),
            'val_by_family': dict(Counter(x['family'] for x in val_items)),
        },
        'val': val_items,
        'train': train_items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'artifacts/phase2')
    parser.add_argument('--out-manifest', type=Path, default=ROOT / 'evidence/phase2_pool_manifest.json')
    args = parser.parse_args()

    pool = build_phase2_pool()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_bytes = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in pool['train']).encode('utf-8')
    val_bytes = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in pool['val']).encode('utf-8')
    (args.out_dir / 'train.jsonl').write_bytes(train_bytes)
    (args.out_dir / 'val.jsonl').write_bytes(val_bytes)

    manifest = {
        'schema': pool['schema'],
        'seeds': pool['seeds'],
        'phase1_reasoning_suite_sha256': pool['phase1_reasoning_suite_sha256'],
        'families': pool['families'],
        'counts': pool['counts'],
        'train_sha256': hashlib.sha256(train_bytes).hexdigest(),
        'val_sha256': hashlib.sha256(val_bytes).hexdigest(),
        'few_shot_examples': FEW_SHOT_EXAMPLES,
        'val_items': pool['val'],
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({
        'counts': manifest['counts'],
        'train_sha256': manifest['train_sha256'],
        'val_sha256': manifest['val_sha256'],
    }, indent=2))


if __name__ == '__main__':
    main()
