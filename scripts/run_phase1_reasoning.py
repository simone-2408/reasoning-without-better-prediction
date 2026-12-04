"""Evaluate Phase I held-out reasoning (ID/OOD), Pass@k, and factual MCQ retention across K2 checkpoints."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from scripts.run_phase1_l4_session import CONTEXT, write_json
from scripts.score_raw_nll import ROOT, TOKENIZER_CHECKPOINT, load_k2

# Evaluate focal pair with matched YaRN RoPE plus pretrain, end-of-math-RL, and final MOPD endpoints.
DEFAULT_CONFIGURATIONS = (
    ('pretrain_600000', 'pretrain_600000'),
    ('mid_2_47684', 'rl_math1'),
    ('rl_math1', 'rl_math1'),
    ('rl_math2b', 'rl_math2b'),
    ('rl-mopd_249', 'rl-mopd_249'),
)
CHAT_CAPABLE = {'mid_2_47684', 'rl_math1', 'rl_math2b', 'rl-mopd_249'}
PASSK_CONFIGURATIONS = {
    ('pretrain_600000', 'pretrain_600000'),
    ('mid_2_47684', 'rl_math1'),
    ('rl_math1', 'rl_math1'),
    ('rl-mopd_249', 'rl-mopd_249'),
}
DIRECT_MAX_TOKENS = 24
COT_MAX_TOKENS = 384
CHAT_MAX_TOKENS = 512
PASSK_SAMPLES = 16
PASSK_KS = (1, 4, 8, 16)
TOKEN_BUDGETS = (128, 256, 384, 512, 1024, 2048, 4096)


def parse_int_token(raw):
    cleaned = raw.replace(',', '').replace('_', '').strip()
    if re.fullmatch(r'[+-]?\d{1,15}', cleaned):
        return int(cleaned)
    return None


def extract_strict(text, mode):
    """Require explicit FINAL: <int> (or \\boxed{<int>} / FINAL: <int> after thinking block in chat_think)."""
    if mode == 'raw_direct':
        first_line = text.splitlines()[0].strip() if text.strip() else ''
        first_line = re.sub(r'^FINAL:\s*', '', first_line, flags=re.I)
        return parse_int_token(first_line)
    if mode == 'raw_cot':
        matches = re.findall(r'(?im)^FINAL:\s*([+-]?[0-9][0-9,_]{0,18})\s*$', text)
        return parse_int_token(matches[0]) if matches else None
    if mode == 'chat_think':
        tail = text
        for closer in ('</ifm|think_faster>', '</ifm|think_fast>', '</ifm|think>'):
            if closer in tail:
                tail = tail.split(closer, 1)[1]
                break
        m = re.findall(r'(?i)FINAL:\s*([+-]?[0-9][0-9,_]{0,18})', tail)
        if m:
            return parse_int_token(m[-1])
        boxed = re.findall(r'\\boxed\{\s*([+-]?[0-9][0-9,_]{0,18})\s*\}', tail)
        if boxed:
            return parse_int_token(boxed[-1])
        return None
    raise ValueError(f'Unknown prompt mode: {mode}')


def extract_relaxed(text):
    """Format-independent final-integer extraction for separating reasoning from formatting."""
    if not text or not text.strip():
        return None
    # Cut off any repeated next-question hallucination before scanning
    trimmed = re.split(r'\n\s*Question:', text, maxsplit=1)[0]
    for closer in ('</ifm|think_faster>', '</ifm|think_fast>', '</ifm|think>'):
        if closer in trimmed:
            after = trimmed.split(closer, 1)[1].strip()
            if after:
                trimmed = after
            break
    for pattern in (
        r'(?i)FINAL:\s*([+-]?[0-9][0-9,_]{0,18})',
        r'\\boxed\{\s*([+-]?[0-9][0-9,_]{0,18})\s*\}',
        r'(?i)(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*\*?\*?([+-]?[0-9][0-9,_]{0,18})',
        r'(?i)\bx\s*=\s*([+-]?[0-9][0-9,_]{0,18})\b',
    ):
        matches = re.findall(pattern, trimmed)
        if matches:
            val = parse_int_token(matches[-1])
            if val is not None:
                return val
    # Fallback: last standalone integer on the final non-empty line
    lines = [ln.strip() for ln in trimmed.splitlines() if ln.strip()]
    if lines:
        nums = re.findall(r'(?<![A-Za-z0-9_.])([+-]?[0-9][0-9,_]{0,18})(?![A-Za-z0-9_.])', lines[-1])
        if nums:
            return parse_int_token(nums[-1])
    return None


def pass_at_k(n, c, k):
    if k > n:
        return None
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def build_prompt(question, mode, few_shot):
    if mode == 'raw_direct':
        blocks = [f"Question: {ex['question']}\nFINAL: {ex['answer']}" for ex in few_shot]
        blocks.append(f'Question: {question}\nFINAL:')
        return '\n\n'.join(blocks)
    if mode == 'raw_cot':
        blocks = [
            f"Question: {ex['question']}\nSolution: {ex['solution']}\nFINAL: {ex['answer']}"
            for ex in few_shot
        ]
        blocks.append(f'Question: {question}\nSolution:')
        return '\n\n'.join(blocks)
    if mode == 'chat_think':
        user_msg = (
            f'{question}\n'
            'Show brief reasoning and end with a single line of the form FINAL: <integer>.'
        )
        return (
            '<|begin_of_text|><|ifm|im_start|>user\n'
            f'{user_msg}<|ifm|im_end|>\n'
            '<|ifm|im_start|>assistant\n<ifm|think_faster>\n'
        )
    raise ValueError(f'Unknown mode: {mode}')


def validate_suite(suite_path):
    raw = suite_path.read_bytes()
    suite = json.loads(raw)
    if suite.get('schema') != 'phase1-reasoning-suite-v1':
        raise ValueError(f"Unexpected suite schema: {suite.get('schema')}")
    id_fams = {x['family'] for x in suite['test_id']}
    ood_fams = {x['family'] for x in suite['test_ood']}
    if id_fams & ood_fams:
        raise ValueError('ID and OOD families must be disjoint')
    all_qs = [x['question'] for split in ('calibration_val', 'test_id', 'test_ood') for x in suite[split]]
    if len(all_qs) != len(set(all_qs)):
        raise ValueError('Duplicate questions found across reasoning splits')
    return suite, hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def evaluate_retention_mcq(model, tokenizer, items, device='cuda:0'):
    """Score verified 4-choice factual retention items by exact choice log-likelihood (length-normalized)."""
    results = []
    for item in items:
        prefix = (
            f"Question: {item['question']}\n"
            f"A. {item['choices']['A']}\n"
            f"B. {item['choices']['B']}\n"
            f"C. {item['choices']['C']}\n"
            f"D. {item['choices']['D']}\n"
            'Answer:'
        )
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
        letter_scores = {}
        full_scores = {}
        for letter in ('A', 'B', 'C', 'D'):
            # 1) Single-letter continuation log-prob: " A"
            l_ids = tokenizer.encode(f' {letter}', add_special_tokens=False).ids
            seq = torch.tensor([prefix_ids + l_ids], device=device)
            logits = model(input_ids=seq, use_cache=False).logits[0, len(prefix_ids) - 1:-1].float()
            targets = seq[0, len(prefix_ids):]
            letter_scores[letter] = -cross_entropy(logits, targets, reduction='mean').item()
            # 2) Full choice text continuation log-prob (length-normalized): " A. <choice>"
            c_ids = tokenizer.encode(f" {letter}. {item['choices'][letter]}", add_special_tokens=False).ids
            seq2 = torch.tensor([prefix_ids + c_ids], device=device)
            logits2 = model(input_ids=seq2, use_cache=False).logits[0, len(prefix_ids) - 1:-1].float()
            targets2 = seq2[0, len(prefix_ids):]
            full_scores[letter] = -cross_entropy(logits2, targets2, reduction='mean').item()
        pred_letter = max(letter_scores, key=letter_scores.get)
        pred_full = max(full_scores, key=full_scores.get)
        results.append({
            'id': item['id'], 'topic': item['topic'], 'expected': item['answer'],
            'pred_letter': pred_letter, 'correct_letter': pred_letter == item['answer'],
            'pred_full': pred_full, 'correct_full': pred_full == item['answer'],
            'letter_logprobs': letter_scores,
        })
    return {
        'n': len(results),
        'accuracy_letter': sum(r['correct_letter'] for r in results) / len(results),
        'accuracy_full_choice': sum(r['correct_full'] for r in results) / len(results),
        'items': results,
    }


def make_stop_ids(tokenizer, model, mode):
    eos = model.config.eos_token_id
    ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    for tok in ('<|endoftext|>', '<|ifm|im_end|>'):
        tid = tokenizer.token_to_id(tok)
        if tid is not None and tid not in ids:
            ids.append(tid)
    return ids


def truncate_completion(text, mode):
    """Trim completion cleanly at logical stop boundary for raw few-shot modes."""
    if mode == 'raw_direct':
        stripped = text.lstrip('\r\n')
        if '\n' in stripped:
            return stripped.split('\n', 1)[0], True
        return stripped, False
    if mode == 'raw_cot':
        m = re.search(r'(?im)^FINAL:\s*[+-]?[0-9][0-9,_]{0,18}\s*(?:\n|$)', text)
        if m:
            return text[:m.end()].rstrip('\n'), True
        if '\nQuestion:' in text:
            return text.split('\nQuestion:', 1)[0].rstrip('\n'), True
        return text, False
    return text, False


@torch.inference_mode()
def generate_one(model, tokenizer, prompt, mode, *, max_new_tokens, do_sample=False,
                 temperature=0.6, top_p=0.95, num_return_sequences=1, seed=None, device='cuda:0'):
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    stop_ids = make_stop_ids(tokenizer, model, mode)
    pad_id = tokenizer.token_to_id('<|endoftext|>')
    if pad_id is None:
        pad_id = stop_ids[0]
    prompt_len = len(prompt_ids)

    class ModeStopCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            # Per-sequence stopping mask so finished samples stop immediately while batch finishes
            done = []
            for seq in input_ids:
                gen = seq[prompt_len:].tolist()
                if not gen:
                    done.append(False)
                    continue
                if gen[-1] in stop_ids:
                    done.append(True)
                    continue
                if mode == 'raw_direct':
                    decoded = tokenizer.decode(gen, skip_special_tokens=True).lstrip('\r\n')
                    done.append('\n' in decoded)
                elif mode == 'raw_cot':
                    decoded = tokenizer.decode(gen, skip_special_tokens=True)
                    done.append(bool(
                        re.search(r'(?im)^FINAL:\s*[+-]?[0-9][0-9,_]{0,18}\s*\n', decoded)
                        or '\nQuestion:' in decoded
                    ))
                else:
                    done.append(False)
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    if seed is not None and do_sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    gen_kwargs = dict(
        do_sample=do_sample,
        num_beams=1,
        num_return_sequences=num_return_sequences,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        eos_token_id=stop_ids,
        pad_token_id=pad_id,
    )
    if do_sample:
        gen_kwargs['temperature'] = temperature
        gen_kwargs['top_p'] = top_p
    gen_cfg = GenerationConfig(**gen_kwargs)
    input_ids = torch.tensor([prompt_ids], device=device)
    criteria = StoppingCriteriaList([ModeStopCriteria()]) if mode in ('raw_direct', 'raw_cot') else None
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        generation_config=gen_cfg,
        stopping_criteria=criteria,
    )
    completions = []
    for row in out:
        raw_gen = row[prompt_len:].tolist()
        # Strip trailing EOS/pad tokens from generated token count cleanly
        eff_tokens = []
        hit_eos = False
        for tid in raw_gen:
            if tid in stop_ids:
                hit_eos = True
                break
            eff_tokens.append(tid)
        decoded = tokenizer.decode(eff_tokens, skip_special_tokens=(mode != 'chat_think'))
        trimmed, hit_stop_str = truncate_completion(decoded, mode)
        truncated = (len(eff_tokens) >= max_new_tokens) and not hit_eos and not hit_stop_str
        completions.append({
            'response': trimmed,
            'generated_tokens': len(eff_tokens),
            'generation_rounds': len(raw_gen),
            'truncated': truncated,
        })
    return completions


def summarize_greedy(records):
    by_group = {}
    for rec in records:
        key = (rec['split'], rec['mode'])
        by_group.setdefault(key, []).append(rec)
    out = {}
    for (split, mode), rows in sorted(by_group.items()):
        n = len(rows)
        out[f'{split}__{mode}'] = {
            'n': n,
            'strict_accuracy': sum(r['strict_correct'] for r in rows) / n,
            'relaxed_accuracy': sum(r['relaxed_correct'] for r in rows) / n,
            'parse_valid_rate': sum(r['strict_parsed'] is not None for r in rows) / n,
            'truncation_rate': sum(r['truncated'] for r in rows) / n,
            'mean_tokens': sum(r['generated_tokens'] for r in rows) / n,
            'by_difficulty': {
                diff: {
                    'n': sum(r['difficulty'] == diff for r in rows),
                    'strict_accuracy': sum(r['strict_correct'] for r in rows if r['difficulty'] == diff)
                    / max(1, sum(r['difficulty'] == diff for r in rows)),
                    'relaxed_accuracy': sum(r['relaxed_correct'] for r in rows if r['difficulty'] == diff)
                    / max(1, sum(r['difficulty'] == diff for r in rows)),
                }
                for diff in ('easy', 'medium')
            },
            'by_family': {
                fam: {
                    'n': sum(r['family'] == fam for r in rows),
                    'strict_accuracy': sum(r['strict_correct'] for r in rows if r['family'] == fam)
                    / max(1, sum(r['family'] == fam for r in rows)),
                    'relaxed_accuracy': sum(r['relaxed_correct'] for r in rows if r['family'] == fam)
                    / max(1, sum(r['family'] == fam for r in rows)),
                }
                for fam in sorted({r['family'] for r in rows})
            },
        }
    return out


def summarize_passk(records, ks=PASSK_KS, budgets=TOKEN_BUDGETS):
    by_group = {}
    for rec in records:
        by_group.setdefault((rec['split'], rec['mode']), []).append(rec)
    out = {}
    for (split, mode), items in sorted(by_group.items()):
        n_items = len(items)
        n_samples = len(items[0]['samples'])
        metrics = {'n_items': n_items, 'samples_per_item': n_samples, 'strict': {}, 'relaxed': {}}
        for metric_key, flag in (('strict', 'strict_correct'), ('relaxed', 'relaxed_correct')):
            for k in ks:
                if k > n_samples:
                    continue
                vals = [
                    pass_at_k(len(it['samples']), sum(s[flag] for s in it['samples']), k)
                    for it in items
                ]
                metrics[metric_key][f'pass@{k}'] = sum(vals) / n_items
            # Fixed-total-token budget sensitivity (cumulative samples up to budget B)
            budget_curve = {}
            for B in budgets:
                solved = 0
                for it in items:
                    used = 0
                    hit = False
                    for s in it['samples']:
                        if used + s['generated_tokens'] > B and used > 0:
                            break
                        used += s['generated_tokens']
                        if s[flag]:
                            hit = True
                            break
                    solved += int(hit)
                budget_curve[str(B)] = solved / n_items
            metrics[metric_key]['fixed_token_budget_accuracy'] = budget_curve
        metrics['mean_tokens_per_sample'] = (
            sum(s['generated_tokens'] for it in items for s in it['samples'])
            / sum(len(it['samples']) for it in items)
        )
        metrics['truncation_rate'] = (
            sum(s['truncated'] for it in items for s in it['samples'])
            / sum(len(it['samples']) for it in items)
        )
        out[f'{split}__{mode}'] = metrics
    return out


def evaluate_checkpoint(checkpoint, donor, suite, suite_sha, out_dir, *, passk_n=PASSK_SAMPLES):
    tag = f'{checkpoint}__rope_{donor}'
    ckpt_file = out_dir / f'{tag}_reasoning.json'
    if ckpt_file.is_file():
        existing = json.loads(ckpt_file.read_text(encoding='utf-8'))
        if existing.get('suite_sha256') == suite_sha and existing.get('checkpoint') == checkpoint and existing.get('rope_from') == donor:
            print(f'Revalidating completed reasoning results for {tag}', flush=True)
            return existing
        raise ValueError(f'Existing reasoning file does not match suite SHA-256: {ckpt_file}')

    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f'Loading {checkpoint} (RoPE={donor}) for Phase I reasoning + retention...', flush=True)
    model, tokenizer, revision, tokenizer_sha = load_k2(
        checkpoint, CONTEXT, rope_from=None if donor == checkpoint else donor,
    )

    # 1. Retention MCQ (log-likelihood forced choice)
    retention = evaluate_retention_mcq(model, tokenizer, suite['retention_mcq'])
    print(
        f"{tag} retention MCQ: letter={retention['accuracy_letter']:.3f}, "
        f"full_choice={retention['accuracy_full_choice']:.3f} ({retention['n']} items)",
        flush=True,
    )

    # 2. Greedy evaluation across calibration_val + test_id + test_ood
    modes = ['raw_direct', 'raw_cot']
    if checkpoint in CHAT_CAPABLE:
        modes.append('chat_think')
    all_items = suite['calibration_val'] + suite['test_id'] + suite['test_ood']
    greedy_records = []
    for mode in modes:
        cap = DIRECT_MAX_TOKENS if mode == 'raw_direct' else COT_MAX_TOKENS if mode == 'raw_cot' else CHAT_MAX_TOKENS
        t0 = perf_counter()
        for idx, item in enumerate(all_items, 1):
            prompt = build_prompt(item['question'], mode, suite['few_shot_examples'])
            comp = generate_one(model, tokenizer, prompt, mode, max_new_tokens=cap, do_sample=False)[0]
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
            if idx % 36 == 0 or idx == len(all_items):
                print(f'  {tag} greedy {mode}: {idx}/{len(all_items)} ({perf_counter() - t0:.1f}s)', flush=True)

    # 3. Stochastic Pass@k on balanced 48-problem held-out subset for designated checkpoints
    passk_records = []
    if (checkpoint, donor) in PASSK_CONFIGURATIONS and passk_n > 0:
        passk_set = set(suite['passk_subset_ids'])
        passk_items = [item for item in (suite['test_id'] + suite['test_ood']) if item['id'] in passk_set]
        passk_modes = ['raw_cot'] + (['chat_think'] if checkpoint in CHAT_CAPABLE else [])
        for mode in passk_modes:
            cap = COT_MAX_TOKENS if mode == 'raw_cot' else CHAT_MAX_TOKENS
            t0 = perf_counter()
            for idx, item in enumerate(passk_items, 1):
                prompt = build_prompt(item['question'], mode, suite['few_shot_examples'])
                samples = []
                # Run in chunks of 8 return sequences for safe VRAM usage on L4
                remaining = passk_n
                chunk_idx = 0
                while remaining > 0:
                    k_now = min(8, remaining)
                    item_seed = int(hashlib.sha256(f'{item["id"]}:{mode}:{chunk_idx}'.encode()).hexdigest()[:8], 16)
                    batch_comps = generate_one(
                        model, tokenizer, prompt, mode, max_new_tokens=cap,
                        do_sample=True, temperature=0.6, top_p=0.95,
                        num_return_sequences=k_now, seed=item_seed,
                    )
                    for comp in batch_comps:
                        sp = extract_strict(comp['response'], mode)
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
                    'difficulty': item['difficulty'], 'mode': mode, 'expected': item['expected'],
                    'samples': samples,
                })
                if idx % 12 == 0 or idx == len(passk_items):
                    print(f'  {tag} pass@{passk_n} {mode}: {idx}/{len(passk_items)} ({perf_counter() - t0:.1f}s)', flush=True)

    result = {
        'schema': 'phase1-reasoning-result-v1',
        'checkpoint': checkpoint,
        'revision': revision,
        'rope_from': donor,
        'tokenizer_sha256': tokenizer_sha,
        'suite_sha256': suite_sha,
        'elapsed_seconds': perf_counter() - started,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
        'retention_mcq': retention,
        'greedy_summary': summarize_greedy(greedy_records),
        'passk_summary': summarize_passk(passk_records) if passk_records else {},
        'greedy_records': greedy_records,
        'passk_records': passk_records,
    }
    tmp = ckpt_file.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    write_json(tmp, result)
    tmp.replace(ckpt_file)
    print(f'{tag} completed in {result["elapsed_seconds"]:.1f}s, peak {result["peak_allocated_gib"]:.3f} GiB', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--passk-n', type=int, default=PASSK_SAMPLES)
    args = parser.parse_args()

    suite, suite_sha = validate_suite(args.suite)
    print(f"Reasoning suite verified: {suite['counts']}, sha256={suite_sha}", flush=True)
    if args.out_dir is None:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Phase I reasoning evaluation requires a native-BF16 CUDA runtime such as NVIDIA L4')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overview = {}
    for checkpoint, donor in DEFAULT_CONFIGURATIONS:
        res = evaluate_checkpoint(checkpoint, donor, suite, suite_sha, args.out_dir, passk_n=args.passk_n)
        overview[f'{checkpoint}__rope_{donor}'] = {
            'checkpoint': checkpoint,
            'rope_from': donor,
            'revision': res['revision'],
            'elapsed_seconds': res['elapsed_seconds'],
            'peak_allocated_gib': res['peak_allocated_gib'],
            'retention_mcq': {
                'n': res['retention_mcq']['n'],
                'accuracy_letter': res['retention_mcq']['accuracy_letter'],
                'accuracy_full_choice': res['retention_mcq']['accuracy_full_choice'],
            },
            'greedy_summary': res['greedy_summary'],
            'passk_summary': res['passk_summary'],
        }
        gc.collect()
        torch.cuda.empty_cache()

    summary_path = args.out_dir / 'summary_reasoning.json'
    tmp = summary_path.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    write_json(tmp, {
        'schema': 'phase1-reasoning-summary-v1',
        'suite_sha256': suite_sha,
        'suite_counts': suite['counts'],
        'passk_n': args.passk_n,
        'configurations': overview,
    })
    tmp.replace(summary_path)
    print(f'Reasoning summary saved to {summary_path}', flush=True)


if __name__ == '__main__':
    main()
