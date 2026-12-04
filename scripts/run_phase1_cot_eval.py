"""Exploratory Phase I CoT-assisted predictive evaluation across public K2-Horizon checkpoints (no retraining).

Evaluates identical stratified target-token positions from the frozen Phase I primary and secondary
corpora under four matched conditions:
  1. no_cot        — standard raw next-token prediction log p(x_t | x_<t)
  2. empty_thought — empty native think delimiters (<ifm|think_faster></ifm|think_faster>) formatting control
  3. cot_64        — CoT-assisted prediction with up to 64 reasoning tokens (3 inference seeds)
  4. cot_128       — CoT-assisted prediction with up to 128 reasoning tokens (3 inference seeds)

Uses only public released Phase I checkpoints sharing the identical tokenizer (7a42bd219df0) and
identical YaRN RoPE configuration (mid_2_47684 under fixed-YaRN, rl_math1, rl_rl-merged, rl-mopd_249).
Never exposes target tokens or future context during reasoning generation.
"""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.functional import log_softmax

from scripts.phase2_flop_ledger import (
    forward_pass_flops,
    kv_decode_flops,
    load_pretrain_arch_config,
)
from scripts.run_phase1_benchmark import require_corpus
from scripts.run_phase1_l4_session import CONTEXT, write_json
from scripts.run_phase1_secondary import require_secondary_corpus
from scripts.score_raw_nll import ROOT, TOKENIZER_CHECKPOINT, load_k2

# Four representative public Phase I stages sharing identical tokenizer SHA and YaRN RoPE (when mid_2 uses fixed-YaRN)
DEFAULT_CHECKPOINTS = ('mid_2_47684', 'rl_math1', 'rl_rl-merged', 'rl-mopd_249')
YARN_DONOR = 'rl_math1'

# Plain-text inline <think>...</think> delimiters (K2's special <ifm|think_faster> channel triggers
# long multi-hundred-token chat-assistant mode: only 1% closure within 128 tok and +5.45 nats format shift in Pilot v1).
OPEN_THINK_TAG = '<think>'
CLOSE_THINK_TAG = '</think>'

# Concise 2-shot inline continuation-and-reasoning prefix strictly disjoint from all frozen corpora.
# Demonstrates both leading-space prose continuation (" Moon") and space-preceded math continuation ("14").
COT_INLINE_PREFIX = (
    f'Insert a brief {OPEN_THINK_TAG}...{CLOSE_THINK_TAG} note before continuing the exact next token of the text.\n\n'
    'Text: In 1969, the Apollo 11 spacecraft landed on the'
    f'{OPEN_THINK_TAG}Apollo 11 landed on the Moon; the next word is " Moon".{CLOSE_THINK_TAG} Moon on July 20.\n\n'
    'Text: Let f(x) = 3x + 2. Evaluating at x = 4 gives f(4) = '
    f'{OPEN_THINK_TAG}3 * 4 + 2 = 14, so the next number is 14.{CLOSE_THINK_TAG} 14.\n\n'
    'Text: '
)

FULL_DOMAIN_QUOTAS = {
    'wikipedia_english': 200,
    'open_news': 200,
    'arxiv_math': 200,
    'arxiv_cs': 140,
    'arxiv_physics': 140,
    'github_python': 40,
    'github_cpp': 40,
    'github_javascript': 40,
}
PILOT_DOMAIN_QUOTAS = {
    'wikipedia_english': 8,
    'open_news': 8,
    'arxiv_math': 8,
    'arxiv_cs': 6,
    'arxiv_physics': 4,
    'github_python': 2,
    'github_cpp': 2,
    'github_javascript': 2,
}

POSITION_SEED = 20261204
DEFAULT_INFERENCE_SEEDS = (101, 102, 103)
COT_BUDGETS = (64, 128)
DEFAULT_TEMP = 0.7
DEFAULT_TOP_P = 0.95
MIN_PREFIX_TOKENS = 64
MAX_PREFIX_TOKENS = 512
DEFAULT_BATCH_SIZE = 32


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json_atomic(path, payload):
    """Overwrite path atomically via temporary sibling file so resumes never fail with FileExistsError."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.unlink(missing_ok=True)
    write_json(tmp, payload)
    tmp.replace(path)


def verify_checkpoint_provenance(checkpoints):
    """Verify exact pinned revisions, identical tokenizer SHA, and fixed-YaRN compatibility."""
    sources = json.loads((ROOT / 'configs/sources.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text(encoding='utf-8'))['checkpoints']
    canon_tok_sha = audit[TOKENIZER_CHECKPOINT]['file_sha256']['tokenizer.json']
    yarn_rope = audit[YARN_DONOR]['config']['rope_parameters']
    verified = {}
    for ckpt in checkpoints:
        if ckpt not in sources['checkpoints'] or ckpt not in audit:
            raise ValueError(f'Unknown Phase I checkpoint: {ckpt}')
        rev = sources['checkpoints'][ckpt]
        if audit[ckpt]['revision'] != rev:
            raise ValueError(f'Revision mismatch for {ckpt}')
        tok_sha = audit[ckpt]['file_sha256']['tokenizer.json']
        if tok_sha != canon_tok_sha:
            raise ValueError(
                f'Checkpoint {ckpt} tokenizer SHA {tok_sha[:12]} != canonical {canon_tok_sha[:12]}'
            )
        native_rope = audit[ckpt]['config']['rope_parameters']
        rope_from = None if native_rope.get('rope_type') == 'yarn' else YARN_DONOR
        verified[ckpt] = {
            'revision': rev,
            'tokenizer_sha256': tok_sha,
            'native_rope_type': native_rope.get('rope_type'),
            'eval_rope_from': rope_from or ckpt,
            'eval_rope_type': yarn_rope.get('rope_type'),
        }
    return verified, canon_tok_sha


def select_stratified_positions(
    all_docs, tokenizer, domain_quotas, *, seed=POSITION_SEED,
    min_prefix_tokens=MIN_PREFIX_TOKENS, max_prefix_tokens=MAX_PREFIX_TOKENS,
):
    """Deterministically sample stratified, clean-BPE-boundary target positions without future leakage."""
    by_domain = defaultdict(list)
    for doc in all_docs:
        by_domain[doc['domain']].append(doc)

    positions = []
    for domain in sorted(domain_quotas):
        quota = domain_quotas[domain]
        docs = sorted(by_domain.get(domain, []), key=lambda d: d['id'])
        if not docs:
            raise ValueError(f'Missing documents for domain {domain}')
        rng = random.Random(int(hashlib.sha256(f'{seed}:{domain}'.encode()).hexdigest()[:16], 16))
        # Precompute clean candidate indices per document
        doc_candidates = []
        for doc in docs:
            doc_ids = tokenizer.encode(doc['text'], add_special_tokens=False).ids
            if len(doc_ids) <= min_prefix_tokens + 2:
                continue
            hi = len(doc_ids) - 2
            cands = []
            for idx in range(min_prefix_tokens, hi + 1):
                tok_txt = tokenizer.decode([doc_ids[idx]], skip_special_tokens=False)
                if not tok_txt.strip():
                    continue
                if tok_txt.startswith(' '):
                    cands.append(idx)
                    continue
                prev_txt = tokenizer.decode([doc_ids[idx - 1]], skip_special_tokens=False)
                if prev_txt.endswith(' '):
                    cands.append(idx)
            if cands:
                rng.shuffle(cands)
                doc_candidates.append((doc, doc_ids, cands))
        if not doc_candidates:
            raise ValueError(f'No clean candidate positions in domain {domain}')
        rng.shuffle(doc_candidates)
        # Round-robin across documents to maximize distinct cluster coverage
        chosen = []
        pointers = [0] * len(doc_candidates)
        while len(chosen) < quota:
            progressed = False
            for d_idx, (doc, doc_ids, cands) in enumerate(doc_candidates):
                if len(chosen) >= quota:
                    break
                if pointers[d_idx] < len(cands):
                    t = cands[pointers[d_idx]]
                    pointers[d_idx] += 1
                    start = max(0, t - max_prefix_tokens)
                    prefix_ids = doc_ids[start:t]
                    target_id = doc_ids[t]
                    prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
                    target_text = tokenizer.decode([target_id], skip_special_tokens=False)
                    # Strict boundary invariant: target starts with space OR prefix ends with space
                    if not (target_text.startswith(' ') or prefix_text.endswith(' ')):
                        continue
                    chosen.append({
                        'pos_uid': f'{domain}__{len(chosen):04d}',
                        'domain': domain,
                        'doc_id': doc['id'],
                        'source_cluster': doc['source_cluster'],
                        'doc_text_sha256': doc['text_sha256'],
                        'token_index': t,
                        'prefix_len': len(prefix_ids),
                        'prefix_ids': prefix_ids,
                        'prefix_text': prefix_text,
                        'target_id': target_id,
                        'target_text': target_text,
                    })
                    progressed = True
            if not progressed:
                raise ValueError(f'Insufficient clean candidates in {domain}: got {len(chosen)}/{quota}')
        positions.extend(chosen)

    # Compute deterministic fingerprint over (doc_id, token_index, target_id) only (zero raw text leakage)
    sig_rows = [(p['pos_uid'], p['doc_id'], p['token_index'], p['target_id']) for p in positions]
    positions_sha = hashlib.sha256(json.dumps(sig_rows, separators=(',', ':')).encode('utf-8')).hexdigest()
    return positions, positions_sha


def build_cot_prompt_text(prefix_text):
    """Build leak-free inline prompt strictly conditioned on prefix_text only (never target/future)."""
    return f'{COT_INLINE_PREFIX}{prefix_text}{OPEN_THINK_TAG}'


def build_reasoned_context_ids(prompt_ids, thought_body_ids, target_text, tokenizer):
    """Build exact BPE-aligned context [prompt_ids, body_ids, </ifm|think_faster>(| )] for scoring."""
    suffix = CLOSE_THINK_TAG if target_text.startswith(' ') else f'{CLOSE_THINK_TAG} '
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False).ids
    return prompt_ids + thought_body_ids + suffix_ids


def parse_generated_thought(raw_gen_ids, max_budget, tokenizer, stop_ids, close_think_id):
    """Truncate a rollout causally at max_budget tokens (exact equivalence to max_new_tokens=max_budget)."""
    sliced = raw_gen_ids[:max_budget]
    eff = []
    closed = False
    for tid in sliced:
        if close_think_id is not None and tid == close_think_id:
            closed = True
            break
        if tid in stop_ids:
            break
        eff.append(tid)
    decoded = tokenizer.decode(eff, skip_special_tokens=False)
    if CLOSE_THINK_TAG in decoded:
        decoded = decoded.split(CLOSE_THINK_TAG, 1)[0]
        closed = True
    elif '\nText:' in decoded:
        decoded = decoded.split('\nText:', 1)[0]
    body = decoded.strip()
    body_ids = tokenizer.encode(body, add_special_tokens=False).ids if body else []
    if closed:
        close_len = len(tokenizer.encode(CLOSE_THINK_TAG, add_special_tokens=False).ids)
        decode_steps = min(len(sliced), len(body_ids) + close_len)
    else:
        decode_steps = len(eff)
    return {
        'body_ids': body_ids,
        'thought_tokens': len(body_ids),
        'decode_steps': max(1, decode_steps) if sliced else 0,
        'closed_think': closed,
        'empty_thought': len(body_ids) == 0,
    }


@torch.inference_mode()
def unpadded_next_token_logprob(model, context_ids, target_id, *, device='cuda:0', use_autocast=True):
    """Exact unpadded single-sequence log p(target_id | context_ids) in FP32."""
    device_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    seq = torch.tensor([context_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
        logits = model(input_ids=seq, use_cache=False).logits
    val = log_softmax(logits[0, -1, :].float(), dim=-1)[target_id].item()
    if not math.isfinite(val):
        raise ValueError(f'Non-finite logprob: {val}')
    return val


@torch.inference_mode()
def verify_left_padding_parity(model, prompt_id_lists, target_ids, pad_id, *, device='cuda:0', use_autocast=True):
    """Verify left-padded batched forward (with explicit position_ids) and greedy 1-step generate match unpadded."""
    device_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    unpadded_top1 = []
    unpadded_tgt = []
    for p_ids, t_id in zip(prompt_id_lists, target_ids):
        seq = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
            lgt = model(input_ids=seq, use_cache=False).logits[0, -1, :].float()
        lsm = log_softmax(lgt, dim=-1)
        top1_id = int(torch.argmax(lsm).item())
        unpadded_top1.append((top1_id, lsm[top1_id].item()))
        unpadded_tgt.append(lsm[t_id].item())

    max_len = max(len(p) for p in prompt_id_lists)
    padded = []
    masks = []
    for p in prompt_id_lists:
        pad_n = max_len - len(p)
        padded.append([pad_id] * pad_n + p)
        masks.append([0] * pad_n + [1] * len(p))
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attn_mask = torch.tensor(masks, dtype=torch.long, device=device)
    pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
        logits = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False).logits
    batched_top1_diff = []
    batched_tgt_diff = []
    for i, ((top1_id, u_top1), u_tgt, t_id) in enumerate(zip(unpadded_top1, unpadded_tgt, target_ids)):
        lsm = log_softmax(logits[i, -1, :].float(), dim=-1)
        batched_top1_diff.append(abs(u_top1 - lsm[top1_id].item()))
        batched_tgt_diff.append(abs(u_tgt - lsm[t_id].item()))
    max_top1_diff = max(batched_top1_diff)
    max_tgt_diff = max(batched_tgt_diff)

    # Also verify actual model.generate() greedy 1-token parity if model exposes generate()
    gen_match_rate = 1.0
    if hasattr(model, 'generate'):
        from transformers import GenerationConfig
        gen_cfg = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=1,
            use_cache=True, pad_token_id=pad_id,
        )
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
            b_out = model.generate(input_ids=input_ids, attention_mask=attn_mask, generation_config=gen_cfg)
        b_next = [int(row[max_len].item()) for row in b_out]
        u_next = []
        for p in prompt_id_lists:
            u_in = torch.tensor([p], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
                u_out = model.generate(input_ids=u_in, attention_mask=torch.ones_like(u_in), generation_config=gen_cfg)
            u_next.append(int(u_out[0, len(p)].item()))
        gen_match_rate = sum(int(a == b) for a, b in zip(b_next, u_next)) / max(1, len(u_next))

    # In BF16, cuBLAS/SDPA batching shifts individual logits by ~0.01-0.08; top1 <= 0.15 + 100% greedy match confirms exact RoPE/masking.
    return {
        'max_abs_logprob_diff': max_top1_diff,
        'max_abs_target_logprob_diff': max_tgt_diff,
        'generate_greedy_match_rate': gen_match_rate,
        'passed': (max_top1_diff <= 0.15) and (gen_match_rate >= 1.0),
        'n_checked': len(unpadded_top1),
    }


@torch.inference_mode()
def generate_thoughts_batched(
    model, tokenizer, prompt_id_lists, *, max_new_tokens=128,
    temperature=DEFAULT_TEMP, top_p=DEFAULT_TOP_P, seed=101,
    batch_size=DEFAULT_BATCH_SIZE, device='cuda:0', use_autocast=True,
):
    """Stochastically generate thoughts in left-padded batches without ever seeing target/future tokens."""
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    eos = getattr(model.config, 'eos_token_id', None)
    stop_ids = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    close_think_id = tokenizer.token_to_id(CLOSE_THINK_TAG)
    for tok in (CLOSE_THINK_TAG, '<|endoftext|>', '<|ifm|im_end|>'):
        tid = tokenizer.token_to_id(tok)
        if tid is not None and tid not in stop_ids:
            stop_ids.append(tid)
    pad_id = tokenizer.token_to_id('<|endoftext|>')
    if pad_id is None:
        pad_id = stop_ids[0] if stop_ids else 0

    device_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    model.config.use_cache = True
    gen_cfg = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        eos_token_id=stop_ids,
        pad_token_id=pad_id,
    )

    all_raw = []
    for b_idx in range(0, len(prompt_id_lists), batch_size):
        chunk = prompt_id_lists[b_idx:b_idx + batch_size]
        max_len = max(len(p) for p in chunk)
        padded = [[pad_id] * (max_len - len(p)) + p for p in chunk]
        masks = [[0] * (max_len - len(p)) + [1] * len(p) for p in chunk]
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=device)

        class BatchThinkStopCriteria(StoppingCriteria):
            def __call__(self, cur_ids, scores, **kwargs):
                done = []
                for seq in cur_ids:
                    gen = seq[max_len:].tolist()
                    if not gen:
                        done.append(False)
                        continue
                    if gen[-1] in stop_ids:
                        done.append(True)
                        continue
                    dec = tokenizer.decode(gen, skip_special_tokens=False)
                    done.append((CLOSE_THINK_TAG in dec) or ('\nText:' in dec))
                return torch.tensor(done, dtype=torch.bool, device=cur_ids.device)

        torch.manual_seed(seed * 100003 + b_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed * 100003 + b_idx)

        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                generation_config=gen_cfg,
                stopping_criteria=StoppingCriteriaList([BatchThinkStopCriteria()]),
            )
        for row in out:
            all_raw.append(row[max_len:].tolist())
    return all_raw, stop_ids, close_think_id


def paired_cluster_bootstrap(diffs_by_cluster, *, draws=10_000, seed=42):
    """Cluster-level paired bootstrap (mean, 95% CI, two-sided empirical p-value) over source_cluster."""
    clusters = sorted(diffs_by_cluster)
    if not clusters:
        return {'mean': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0, 'p_two_sided': 1.0, 'n_clusters': 0}
    c_sums = [sum(diffs_by_cluster[c]) for c in clusters]
    c_cnts = [len(diffs_by_cluster[c]) for c in clusters]
    point = sum(c_sums) / max(1, sum(c_cnts))
    n = len(clusters)
    rng = random.Random(seed)
    samples = []
    ge = 0
    le = 0
    for _ in range(draws):
        num = 0.0
        den = 0
        for _ in range(n):
            i = rng.randrange(n)
            num += c_sums[i]
            den += c_cnts[i]
        val = num / max(1, den)
        samples.append(val)
        if val >= 0.0:
            ge += 1
        if val <= 0.0:
            le += 1
    samples.sort()
    lo = samples[int(0.025 * (draws - 1))]
    hi = samples[int(0.975 * (draws - 1))]
    p_two = min(1.0, 2.0 * (min(ge, le) + 1) / (draws + 1))
    return {
        'mean': point,
        'ci95_low': lo,
        'ci95_high': hi,
        'p_two_sided': p_two,
        'n_clusters': n,
    }


def evaluate_checkpoint_positions(
    model, tokenizer, positions, arch_cfg, *,
    inference_seeds=DEFAULT_INFERENCE_SEEDS, batch_size=DEFAULT_BATCH_SIZE,
    temperature=DEFAULT_TEMP, top_p=DEFAULT_TOP_P, device='cuda:0',
    thought_generator=None, check_parity=True,
):
    """Evaluate one checkpoint across all 4 conditions (no_cot, empty_thought, cot_64, cot_128)."""
    device_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    use_autocast = (device_type == 'cuda')

    prompt_id_lists = []
    for pos in positions:
        p_text = build_cot_prompt_text(pos['prefix_text'])
        prompt_id_lists.append(tokenizer.encode(p_text, add_special_tokens=False).ids)

    pad_id = tokenizer.token_to_id('<|endoftext|>')
    if pad_id is None:
        eos = getattr(model.config, 'eos_token_id', 0)
        pad_id = eos[0] if isinstance(eos, (list, tuple)) else int(eos or 0)

    parity_info = None
    if check_parity and len(positions) >= 2:
        k = min(4, len(positions))
        parity_info = verify_left_padding_parity(
            model, prompt_id_lists[:k], [p['target_id'] for p in positions[:k]],
            pad_id, device=device, use_autocast=use_autocast,
        )
        if not parity_info['passed']:
            raise RuntimeError(f'Left-padding parity check failed: {parity_info}')

    t0 = perf_counter()
    # 1. Deterministic no_cot & empty_thought conditions (unpadded single-sequence scoring)
    per_pos = []
    for pos, p_ids in zip(positions, prompt_id_lists):
        lp_no_cot = unpadded_next_token_logprob(
            model, pos['prefix_ids'], pos['target_id'], device=device, use_autocast=use_autocast,
        )
        empty_ctx = build_reasoned_context_ids(p_ids, [], pos['target_text'], tokenizer)
        lp_empty = unpadded_next_token_logprob(
            model, empty_ctx, pos['target_id'], device=device, use_autocast=use_autocast,
        )
        per_pos.append({
            'pos_uid': pos['pos_uid'],
            'domain': pos['domain'],
            'doc_id': pos['doc_id'],
            'source_cluster': pos['source_cluster'],
            'prefix_len': len(pos['prefix_ids']),
            'prompt_len': len(p_ids),
            'no_cot_nll': -lp_no_cot,
            'empty_thought_nll': -lp_empty,
            'no_cot_flops': forward_pass_flops(arch_cfg, len(pos['prefix_ids']), logits_positions=1),
            'empty_thought_flops': forward_pass_flops(arch_cfg, len(empty_ctx), logits_positions=1),
            'seeds': {},
        })
    t_det = perf_counter() - t0

    # 2. Stochastic CoT generation (causal single rollout up to max(COT_BUDGETS)=128 per seed)
    t_gen_start = perf_counter()
    t_score_acc = 0.0
    max_budget = max(COT_BUDGETS)
    for inf_seed in inference_seeds:
        if thought_generator is not None:
            raw_gens, stop_ids, close_id = thought_generator(
                model, tokenizer, prompt_id_lists, max_budget, inf_seed,
            )
        else:
            raw_gens, stop_ids, close_id = generate_thoughts_batched(
                model, tokenizer, prompt_id_lists, max_new_tokens=max_budget,
                temperature=temperature, top_p=top_p, seed=inf_seed,
                batch_size=batch_size, device=device, use_autocast=use_autocast,
            )
        t_s0 = perf_counter()
        for row, pos, p_ids, raw_ids in zip(per_pos, positions, prompt_id_lists, raw_gens):
            seed_entry = {}
            parsed_cache = {}
            for budget in COT_BUDGETS:
                parsed = parse_generated_thought(raw_ids, budget, tokenizer, stop_ids, close_id)
                parsed_cache[budget] = parsed
                # Avoid duplicate forward pass if budget=128 produced identical thought body as budget=64
                prev_b = next((b for b in parsed_cache if b < budget and parsed_cache[b]['body_ids'] == parsed['body_ids']), None)
                ctx_ids = build_reasoned_context_ids(p_ids, parsed['body_ids'], pos['target_text'], tokenizer)
                if prev_b is not None:
                    nll_val = seed_entry[f'cot_{prev_b}']['nll']
                else:
                    lp_val = unpadded_next_token_logprob(
                        model, ctx_ids, pos['target_id'], device=device, use_autocast=use_autocast,
                    )
                    nll_val = -lp_val
                prefill_f = forward_pass_flops(arch_cfg, len(p_ids), logits_positions=1)
                decode_f = kv_decode_flops(arch_cfg, len(p_ids), parsed['decode_steps'])
                score_f = forward_pass_flops(arch_cfg, len(ctx_ids), logits_positions=1)
                seed_entry[f'cot_{budget}'] = {
                    'nll': nll_val,
                    'thought_tokens': parsed['thought_tokens'],
                    'decode_steps': parsed['decode_steps'],
                    'closed_think': parsed['closed_think'],
                    'empty_thought': parsed['empty_thought'],
                    'flops': prefill_f + decode_f + score_f,
                }
            row['seeds'][str(inf_seed)] = seed_entry
        t_score_acc += perf_counter() - t_s0

    total_wall = perf_counter() - t0
    gen_wall = (perf_counter() - t_gen_start) - t_score_acc
    return {
        'n_positions': len(per_pos),
        'inference_seeds': list(inference_seeds),
        'parity_check': parity_info,
        'timing_seconds': {
            'deterministic_no_cot_and_empty': t_det,
            'cot_generation': gen_wall,
            'cot_unpadded_scoring': t_score_acc,
            'total': total_wall,
        },
        'rows': per_pos,
    }


def summarize_checkpoint_eval(rows, inference_seeds, *, draws=10_000):
    """Aggregate overall, domain-balanced, per-domain NLL, gains, FLOPs, length, and inference-seed SD."""
    seed_keys = [str(s) for s in inference_seeds]
    domains = sorted({r['domain'] for r in rows})

    def subset_summary(sub_rows):
        n = len(sub_rows)
        no_cot_mean = sum(r['no_cot_nll'] for r in sub_rows) / n
        empty_mean = sum(r['empty_thought_nll'] for r in sub_rows) / n
        no_cot_flops = sum(r['no_cot_flops'] for r in sub_rows) / n
        empty_flops = sum(r['empty_thought_flops'] for r in sub_rows) / n

        # Format shift (empty_thought - no_cot)
        fmt_by_c = defaultdict(list)
        for r in sub_rows:
            fmt_by_c[r['source_cluster']].append(r['empty_thought_nll'] - r['no_cot_nll'])

        out = {
            'n_positions': n,
            'no_cot': {'mean_nll': no_cot_mean, 'ppl': math.exp(min(50.0, no_cot_mean)), 'mean_flops': no_cot_flops},
            'empty_thought': {
                'mean_nll': empty_mean, 'ppl': math.exp(min(50.0, empty_mean)), 'mean_flops': empty_flops,
                'delta_vs_no_cot': paired_cluster_bootstrap(fmt_by_c, draws=draws, seed=42),
            },
        }
        for budget in COT_BUDGETS:
            ck = f'cot_{budget}'
            seed_means = []
            seed_gains_empty = []
            seed_gains_no_cot = []
            seed_toks = []
            seed_closed = []
            seed_empty_rate = []
            seed_flops = []
            for sk in seed_keys:
                s_nll = sum(r['seeds'][sk][ck]['nll'] for r in sub_rows) / n
                seed_means.append(s_nll)
                seed_gains_empty.append(s_nll - empty_mean)
                seed_gains_no_cot.append(s_nll - no_cot_mean)
                seed_toks.append(sum(r['seeds'][sk][ck]['thought_tokens'] for r in sub_rows) / n)
                seed_closed.append(sum(int(r['seeds'][sk][ck]['closed_think']) for r in sub_rows) / n)
                seed_empty_rate.append(sum(int(r['seeds'][sk][ck]['empty_thought']) for r in sub_rows) / n)
                seed_flops.append(sum(r['seeds'][sk][ck]['flops'] for r in sub_rows) / n)

            def seed_stats(vals):
                m = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
                return {'mean': m, 'sd_across_inference_seeds': sd, 'min': min(vals), 'max': max(vals), 'per_seed': vals}

            # Cluster bootstrap on per-position seed-averaged NLL (separates position/cluster CI from inference-seed SD)
            vs_empty_c = defaultdict(list)
            vs_nocot_c = defaultdict(list)
            for r in sub_rows:
                avg_nll = sum(r['seeds'][sk][ck]['nll'] for sk in seed_keys) / len(seed_keys)
                vs_empty_c[r['source_cluster']].append(avg_nll - r['empty_thought_nll'])
                vs_nocot_c[r['source_cluster']].append(avg_nll - r['no_cot_nll'])
            nll_st = seed_stats(seed_means)
            flops_mean = sum(seed_flops) / len(seed_flops)
            out[ck] = {
                'nll': nll_st,
                'ppl': math.exp(min(50.0, nll_st['mean'])),
                'delta_vs_empty_thought': paired_cluster_bootstrap(vs_empty_c, draws=draws, seed=43 + budget),
                'delta_vs_no_cot': paired_cluster_bootstrap(vs_nocot_c, draws=draws, seed=53 + budget),
                'delta_vs_empty_inference_seed_stats': seed_stats(seed_gains_empty),
                'delta_vs_no_cot_inference_seed_stats': seed_stats(seed_gains_no_cot),
                'thought_tokens': seed_stats(seed_toks),
                'closed_think_rate': sum(seed_closed) / len(seed_closed),
                'empty_thought_rate': sum(seed_empty_rate) / len(seed_empty_rate),
                'mean_flops': flops_mean,
                'flop_multiplier_vs_no_cot': flops_mean / max(1.0, no_cot_flops),
            }
        return out

    per_domain = {d: subset_summary([r for r in rows if r['domain'] == d]) for d in domains}
    groups = {
        'primary_prose': [r for r in rows if r['domain'] in ('wikipedia_english', 'open_news')],
        'arxiv_all': [r for r in rows if r['domain'].startswith('arxiv_')],
        'github_all': [r for r in rows if r['domain'].startswith('github_')],
    }
    return {
        'overall': subset_summary(rows),
        'domain_groups': {g: subset_summary(rs) for g, rs in groups.items() if rs},
        'per_domain': per_domain,
    }


def compare_checkpoints_paired(base_rows, after_rows, inference_seeds, *, draws=10_000):
    """Paired cluster-bootstrap contrasts and Difference-in-Differences (overall + per-domain)."""
    seed_keys = [str(s) for s in inference_seeds]
    if len(base_rows) != len(after_rows):
        raise ValueError('Mismatched row counts in paired checkpoint comparison')

    def run_subset(b_sub, a_sub):
        by_cond = {k: defaultdict(list) for k in ('no_cot', 'empty_thought', 'cot_64', 'cot_128', 'did_cot_64', 'did_cot_128')}
        for b, a in zip(b_sub, a_sub):
            if b['pos_uid'] != a['pos_uid']:
                raise ValueError(f'Position alignment mismatch: {b["pos_uid"]} != {a["pos_uid"]}')
            c = b['source_cluster']
            by_cond['no_cot'][c].append(a['no_cot_nll'] - b['no_cot_nll'])
            by_cond['empty_thought'][c].append(a['empty_thought_nll'] - b['empty_thought_nll'])
            for budget in COT_BUDGETS:
                ck = f'cot_{budget}'
                b_avg = sum(b['seeds'][sk][ck]['nll'] for sk in seed_keys) / len(seed_keys)
                a_avg = sum(a['seeds'][sk][ck]['nll'] for sk in seed_keys) / len(seed_keys)
                by_cond[ck][c].append(a_avg - b_avg)
                # DiD: (CoT - empty)_after - (CoT - empty)_before; negative => RL/distill made CoT MORE helpful
                by_cond[f'did_{ck}'][c].append((a_avg - a['empty_thought_nll']) - (b_avg - b['empty_thought_nll']))
        return {
            k: paired_cluster_bootstrap(v, draws=draws, seed=100 + i)
            for i, (k, v) in enumerate(sorted(by_cond.items()))
        }

    domains = sorted({r['domain'] for r in base_rows})
    return {
        'overall': run_subset(base_rows, after_rows),
        'per_domain': {
            d: run_subset(
                [r for r in base_rows if r['domain'] == d],
                [r for r in after_rows if r['domain'] == d],
            )
            for d in domains
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-dir', type=Path, required=True)
    parser.add_argument('--secondary-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--mode', choices=('pilot', 'full'), default='pilot')
    parser.add_argument('--checkpoints', nargs='+', default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument('--inference-seeds', type=int, nargs='+', default=list(DEFAULT_INFERENCE_SEEDS))
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--temperature', type=float, default=DEFAULT_TEMP)
    parser.add_argument('--top-p', type=float, default=DEFAULT_TOP_P)
    args = parser.parse_args()

    primary_docs, primary_sha = require_corpus(args.primary_dir)
    secondary_docs, secondary_sha, _ = require_secondary_corpus(args.secondary_dir)
    ckpt_meta, canon_tok_sha = verify_checkpoint_provenance(args.checkpoints)
    arch_cfg = load_pretrain_arch_config()

    quotas = PILOT_DOMAIN_QUOTAS if args.mode == 'pilot' else FULL_DOMAIN_QUOTAS
    print(
        f"Phase I CoT Predictive Eval preflight OK: mode={args.mode}, checkpoints={list(args.checkpoints)}, "
        f"target_positions={sum(quotas.values())}, inference_seeds={list(args.inference_seeds)}, "
        f"tokenizer_sha={canon_tok_sha[:12]}, fixed_rope=yarn",
        flush=True,
    )
    if args.out_dir is None:
        return

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Phase I CoT predictive evaluation requires a native-BF16 CUDA GPU (L4/A100/G4)')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    all_docs = primary_docs + secondary_docs

    # Load canonical tokenizer once to freeze exact stratified positions before evaluating any checkpoint
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text(encoding='utf-8'))
    tok_entry = audit['checkpoints'][TOKENIZER_CHECKPOINT]
    tok_file = Path(hf_hub_download(audit['model'], 'tokenizer.json', revision=tok_entry['revision']))
    if hashlib.sha256(tok_file.read_bytes()).hexdigest() != canon_tok_sha:
        raise ValueError('Canonical tokenizer SHA mismatch at runtime')
    canon_tok = Tokenizer.from_file(str(tok_file))
    canon_tok.no_truncation()
    canon_tok.no_padding()
    # Explicitly validate think-delimiter + trailing-space BPE boundary (never merges '>' with ' ')
    close_ids = canon_tok.encode(CLOSE_THINK_TAG, add_special_tokens=False).ids
    close_space_ids = canon_tok.encode(f'{CLOSE_THINK_TAG} ', add_special_tokens=False).ids
    if len(close_space_ids) != len(close_ids) + 1 or close_space_ids[:len(close_ids)] != close_ids:
        raise ValueError(f'Close-think + space boundary unexpectedly merged: {close_ids} vs {close_space_ids}')

    positions, positions_sha = select_stratified_positions(all_docs, canon_tok, quotas, seed=POSITION_SEED)
    print(
        f"Frozen {len(positions)} stratified positions across {len(quotas)} domains "
        f"(positions_sha={positions_sha[:16]}) on {gpu_name} ({gpu_cap_gib:.1f} GiB)",
        flush=True,
    )
    # Save digest-only position manifest (no raw corpus text!)
    write_json_atomic(args.out_dir / f'positions_{args.mode}_manifest.json', {
        'schema': 'phase1-cot-positions-v1',
        'mode': args.mode,
        'position_seed': POSITION_SEED,
        'n_positions': len(positions),
        'domain_quotas': quotas,
        'primary_manifest_sha256': primary_sha,
        'secondary_manifest_sha256': secondary_sha,
        'tokenizer_sha256': canon_tok_sha,
        'positions_sha256': positions_sha,
    })

    draws = 2_000 if args.mode == 'pilot' else 10_000
    ckpt_outputs = {}
    ckpt_summaries = {}
    total_eval_wall = 0.0

    for ckpt in args.checkpoints:
        out_file = args.out_dir / f'{ckpt}__{args.mode}_cot_eval.json'
        if out_file.is_file():
            existing = json.loads(out_file.read_text(encoding='utf-8'))
            if (
                existing.get('checkpoint') == ckpt
                and existing.get('positions_sha256') == positions_sha
                and existing.get('inference_seeds') == list(args.inference_seeds)
                and existing.get('eval_rope_from') == ckpt_meta[ckpt]['eval_rope_from']
            ):
                print(f'Reusing completed {args.mode} CoT eval for {ckpt}.', flush=True)
                ckpt_outputs[ckpt] = existing
                ckpt_summaries[ckpt] = summarize_checkpoint_eval(existing['rows'], args.inference_seeds, draws=draws)
                total_eval_wall += existing['timing_seconds']['total']
                continue
            raise ValueError(f'Incompatible existing CoT eval output at {out_file}')

        rope_donor = None if ckpt_meta[ckpt]['eval_rope_from'] == ckpt else ckpt_meta[ckpt]['eval_rope_from']
        print(f'=== Evaluating {ckpt} (rope_from={rope_donor or ckpt}, mode={args.mode}, n={len(positions)}) ===', flush=True)
        torch.cuda.reset_peak_memory_stats()
        model, tok, rev, tok_sha = load_k2(ckpt, CONTEXT, rope_from=rope_donor)
        if rev != ckpt_meta[ckpt]['revision'] or tok_sha != canon_tok_sha:
            raise ValueError(f'Provenance mismatch for {ckpt}')

        res = evaluate_checkpoint_positions(
            model, tok, positions, arch_cfg,
            inference_seeds=args.inference_seeds, batch_size=args.batch_size,
            temperature=args.temperature, top_p=args.top_p, device='cuda:0',
            check_parity=True,
        )
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        payload = {
            'schema': 'phase1-cot-ckpt-eval-v1',
            'mode': args.mode,
            'checkpoint': ckpt,
            'revision': rev,
            'tokenizer_sha256': tok_sha,
            'native_rope_type': ckpt_meta[ckpt]['native_rope_type'],
            'eval_rope_from': ckpt_meta[ckpt]['eval_rope_from'],
            'eval_rope_type': ckpt_meta[ckpt]['eval_rope_type'],
            'positions_sha256': positions_sha,
            'temperature': args.temperature,
            'top_p': args.top_p,
            'batch_size': args.batch_size,
            'peak_allocated_gib': peak_gib,
            **res,
        }
        write_json_atomic(out_file, payload)

        ckpt_outputs[ckpt] = payload
        ckpt_summaries[ckpt] = summarize_checkpoint_eval(payload['rows'], args.inference_seeds, draws=draws)
        total_eval_wall += payload['timing_seconds']['total']
        ov = ckpt_summaries[ckpt]['overall']
        print(
            f"  {ckpt}: no_cot={ov['no_cot']['mean_nll']:.4f} | empty={ov['empty_thought']['mean_nll']:.4f} "
            f"(Δfmt={ov['empty_thought']['delta_vs_no_cot']['mean']:+.4f}) | "
            f"cot64={ov['cot_64']['nll']['mean']:.4f} (Δth={ov['cot_64']['delta_vs_empty_thought']['mean']:+.4f}, tok={ov['cot_64']['thought_tokens']['mean']:.1f}) | "
            f"cot128={ov['cot_128']['nll']['mean']:.4f} (Δth={ov['cot_128']['delta_vs_empty_thought']['mean']:+.4f}, tok={ov['cot_128']['thought_tokens']['mean']:.1f}) | "
            f"wall={payload['timing_seconds']['total']:.1f}s | peak={peak_gib:.2f} GiB",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-checkpoint paired contrasts & Difference-in-Differences relative to the first checkpoint (mid_2_47684)
    base_ckpt = args.checkpoints[0]
    paired_contrasts = {}
    for ckpt in args.checkpoints[1:]:
        paired_contrasts[f'{ckpt}_vs_{base_ckpt}'] = compare_checkpoints_paired(
            ckpt_outputs[base_ckpt]['rows'], ckpt_outputs[ckpt]['rows'], args.inference_seeds, draws=draws,
        )

    scale_to_full = sum(FULL_DOMAIN_QUOTAS.values()) / max(1, len(positions))
    est_full_minutes = (total_eval_wall * scale_to_full) / 60.0
    all_parity_ok = all(
        (ckpt_outputs[c]['parity_check'] or {}).get('passed', False) for c in args.checkpoints
    )

    summary = {
        'schema': 'phase1-cot-predictive-summary-v1',
        'exploratory_registration': (
            'Post-hoc exploratory Phase I extension (zero retraining): CoT-assisted predictive likelihood '
            'evaluated separately from conventional unprompted raw teacher-forced log-perplexity.'
        ),
        'mode': args.mode,
        'gpu_name': gpu_name,
        'gpu_capacity_gib': gpu_cap_gib,
        'n_positions': len(positions),
        'domain_quotas': quotas,
        'positions_sha256': positions_sha,
        'primary_manifest_sha256': primary_sha,
        'secondary_manifest_sha256': secondary_sha,
        'tokenizer_sha256': canon_tok_sha,
        'checkpoints': ckpt_meta,
        'decoding': {
            'inference_seeds': list(args.inference_seeds),
            'budgets': list(COT_BUDGETS),
            'temperature': args.temperature,
            'top_p': args.top_p,
            'batch_size': args.batch_size,
            'open_think_tag': OPEN_THINK_TAG,
            'close_think_tag': CLOSE_THINK_TAG,
        },
        'parity_checks': {c: ckpt_outputs[c]['parity_check'] for c in args.checkpoints},
        'timing_summary': {
            'total_wall_seconds': total_eval_wall,
            'per_checkpoint_seconds': {c: ckpt_outputs[c]['timing_seconds']['total'] for c in args.checkpoints},
            'estimated_full_1000_minutes': est_full_minutes,
        },
        'passed': all_parity_ok,
        'checkpoint_summaries': ckpt_summaries,
        'paired_contrasts_vs_base': paired_contrasts,
    }
    report_name = 'cot_pilot_report.json' if args.mode == 'pilot' else 'summary_phase1_cot_eval.json'
    write_json_atomic(args.out_dir / report_name, summary)
    print(
        f"Saved {args.out_dir / report_name} | passed={all_parity_ok} | "
        f"wall={total_eval_wall:.1f}s | est_full_1000={est_full_minutes:.1f} min",
        flush=True,
    )
    if not all_parity_ok:
        raise RuntimeError('Left-padding parity check failed on one or more checkpoints.')


if __name__ == '__main__':
    main()
