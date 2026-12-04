"""Official RLP (arXiv:2510.01265, ICLR 2026) pure-RL information-gain pretraining engine for Phase II M5."""

import hashlib
import math
import random
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy, log_softmax

from scripts.phase2_flop_ledger import FlopLedger, load_pretrain_arch_config
from scripts.phase2_trainer import (
    clone_reference_model,
    encode_cpt_example,
    make_optimizer,
    sequence_token_logprobs,
    update_peak_vram,
)

# Fixed 2-shot inline continuation-and-reasoning prefix adapted from Appendix 10 of arXiv:2510.01265
# for base pretrained checkpoints without chat templates or special <think> tokens.
# Strictly disjoint from all Phase I/II items and evaluation corpora.
# Uses inline </think> continuation (no sentence-breaking header) covering both
# number-start ("= <think>...</think> 24") and mid-phrase word-start ("from<think>...</think> both").
RLP_FEW_SHOT_PREFIX = (
    'Insert a brief <think>...</think> note before continuing the exact next token of the text.\n\n'
    'Question: Compute (3 * 8) + 4. Give the exact integer result.\n'
    'Solution: First multiply 3 * 8 = <think>3 * 8 equals 24.</think> 24 and add 4 to get 28.\n\n'
    'Question: Solve for the integer x: 4*x - 2 = 10.\n'
    'Solution: Subtract 0 from<think>Next words are " both sides".</think> both sides, add 2: '
    '4*x = 12. Divide by 4: x = <think>12 divided by 4 is 3.</think> 3.\n\n'
)

DEFAULT_RLP_GROUP_SIZE = 8
DEFAULT_RLP_MAX_THOUGHT_TOKENS = 128
DEFAULT_RLP_TEMP = 0.7
DEFAULT_RLP_TOP_P = 0.95
DEFAULT_RLP_EMA_TAU = 0.999
DEFAULT_RLP_PROMPTS_PER_STEP = 4
DEFAULT_RLP_LR = 1e-6


def select_rlp_split(doc_text, tokenizer, rng):
    """Select one random clean word/number boundary target token x_t in the solution/body of doc_text."""
    doc_ids = tokenizer.encode(doc_text, add_special_tokens=False).ids
    if len(doc_ids) < 6:
        raise ValueError(f'Document too short for RLP split: {len(doc_ids)} tokens')
    marker_pos = doc_text.find('Solution:')
    if marker_pos != -1:
        sol_prefix_ids = tokenizer.encode(doc_text[:marker_pos + len('Solution:')], add_special_tokens=False).ids
        lo = min(max(4, len(sol_prefix_ids)), len(doc_ids) - 2)
    else:
        lo = min(max(8, len(doc_ids) // 4), len(doc_ids) - 2)
    hi = len(doc_ids) - 2  # exclude trailing newline/EOS if any; target is doc_ids[t]
    # Prefer clean whitespace-bounded content tokens (avoid standalone space tokens & mid-number splits).
    candidates = []
    for idx in range(lo, hi + 1):
        tok_txt = tokenizer.decode([doc_ids[idx]], skip_special_tokens=False)
        if not tok_txt.strip():
            continue
        if tok_txt.startswith(' '):
            candidates.append(idx)
            continue
        prev_txt = tokenizer.decode([doc_ids[idx - 1]], skip_special_tokens=False)
        if prev_txt.endswith((' ', '\n')):
            candidates.append(idx)
    if candidates:
        t = rng.choice(candidates)
    else:
        t = rng.randint(lo, hi) if lo < hi else lo
    prefix_ids = doc_ids[:t]
    target_id = doc_ids[t]
    prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    target_text = tokenizer.decode([target_id], skip_special_tokens=False)
    return prefix_ids, target_id, prefix_text, target_text


def build_rlp_thought_prompt(prefix_text):
    """Base-model-compatible inline continuation-and-reasoning prompt eliciting <think>...</think>."""
    return f'{RLP_FEW_SHOT_PREFIX}{prefix_text}<think>'


def build_rlp_reasoned_context_ids(prompt_ids, thought_body_ids, target_text, tokenizer):
    """Build exact BPE-aligned inline context [p, x_<t, <think>, c_t, </think>(| )] for S_pred."""
    # ByteLevel BPE with \\p{N}{1,3} attaches leading space to word tokens (" both")
    # and keeps a standalone space token before number tokens ("17"); '>' + ' ' never merges.
    suffix = '</think>' if target_text.startswith(' ') else '</think> '
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False).ids
    return prompt_ids + thought_body_ids + suffix_ids


def truncate_rlp_thought(raw_text):
    """Extract clean thought body before </think> or next-example boundary."""
    closed = '</think>' in raw_text
    if closed:
        body = raw_text.split('</think>', 1)[0]
    elif '\nQuestion:' in raw_text:
        body = raw_text.split('\nQuestion:', 1)[0]
    elif '\nPrefix:' in raw_text:
        body = raw_text.split('\nPrefix:', 1)[0]
    else:
        body = raw_text
    body = body.strip()
    return body, closed


def compute_rlp_advantages(rewards):
    """Unbiased inclusive-mean group-relative advantages (Eq. 7 of arXiv:2510.01265): A_i = G/(G-1) * (r_i - r_bar)."""
    g = len(rewards)
    if g < 2:
        return [0.0] * g, False, 0.0
    mean_r = sum(rewards) / g
    var_r = sum((r - mean_r) ** 2 for r in rewards) / g
    std_r = math.sqrt(var_r)
    if std_r < 1e-8:
        return [0.0] * g, False, 0.0
    scale = g / (g - 1)
    advs = [scale * (r - mean_r) for r in rewards]
    return advs, True, std_r


def update_ema_fp32_state(ema_fp32_state, model, tau=DEFAULT_RLP_EMA_TAU):
    """Exact FP32 EMA update on CPU: phi <- tau * phi + (1 - tau) * theta (avoids BF16 rounding stall)."""
    alpha = 1.0 - tau
    with torch.no_grad():
        for name, param in model.named_parameters():
            ema_fp32_state[name].mul_(tau).add_(param.detach().to(device='cpu', dtype=torch.float32), alpha=alpha)


def sync_ema_model_from_fp32(ema_model, ema_fp32_state, *, dtype=torch.bfloat16):
    """Copy current FP32 EMA master weights into the BF16 EMA inference model."""
    with torch.no_grad():
        for name, param in ema_model.named_parameters():
            param.copy_(ema_fp32_state[name].to(device=param.device, dtype=dtype))


@torch.inference_mode()
def generate_rlp_thoughts(
    model, tokenizer, prompt, *, group_size=DEFAULT_RLP_GROUP_SIZE,
    max_new_tokens=DEFAULT_RLP_MAX_THOUGHT_TOKENS, temperature=DEFAULT_RLP_TEMP,
    top_p=DEFAULT_RLP_TOP_P, seed=None, device='cuda:0',
):
    """Sample G thoughts c_t^(i) ~ pi_theta(. | prompt) stopping per-sequence at </think> or \\nPrefix:."""
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    eos = model.config.eos_token_id
    stop_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    for tok in ('<|endoftext|>', '<|ifm|im_end|>'):
        tid = tokenizer.token_to_id(tok)
        if tid is not None and tid not in stop_ids:
            stop_ids.append(tid)
    pad_id = tokenizer.token_to_id('<|endoftext|>')
    if pad_id is None:
        pad_id = stop_ids[0]
    prompt_len = len(prompt_ids)

    class ThinkStopCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = []
            for seq in input_ids:
                gen = seq[prompt_len:].tolist()
                if not gen:
                    done.append(False)
                    continue
                if gen[-1] in stop_ids:
                    done.append(True)
                    continue
                decoded = tokenizer.decode(gen, skip_special_tokens=True)
                done.append(('</think>' in decoded) or ('\nQuestion:' in decoded) or ('\nPrefix:' in decoded))
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    gen_cfg = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_beams=1,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        eos_token_id=stop_ids,
        pad_token_id=pad_id,
    )
    input_ids = torch.tensor([prompt_ids], device=device)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        generation_config=gen_cfg,
        stopping_criteria=StoppingCriteriaList([ThinkStopCriteria()]),
    )
    thoughts = []
    for row in out:
        raw_gen = row[prompt_len:].tolist()
        eff_tokens = []
        for tid in raw_gen:
            if tid in stop_ids:
                break
            eff_tokens.append(tid)
        raw_decoded = tokenizer.decode(eff_tokens, skip_special_tokens=True)
        body, closed = truncate_rlp_thought(raw_decoded)
        # Keep the exact generated text up through </think> (if closed) for policy gradient alignment
        pg_text = raw_decoded.split('</think>', 1)[0] + '</think>' if closed else body
        pg_ids = tokenizer.encode(pg_text, add_special_tokens=False).ids
        if not pg_ids:
            pg_ids = eff_tokens[:1] if eff_tokens else [pad_id]
        body_ids = tokenizer.encode(body, add_special_tokens=False).ids if body else []
        thoughts.append({
            'thought_body': body,
            'body_ids': body_ids,
            'pg_ids': pg_ids,
            'closed_think': closed,
            'generated_tokens': len(eff_tokens),
            'generation_rounds': len(raw_gen),
        })
    return prompt_ids, thoughts


@torch.inference_mode()
def next_token_logprob(model, context_ids, target_id, *, device='cuda:0', use_autocast=True, device_type='cuda'):
    """Return exact log p(target_id | context_ids) in FP32 with no gradient."""
    seq = torch.tensor([context_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
        logits = model(input_ids=seq, use_cache=False).logits
    last_logits = logits[0, -1, :].float()
    return log_softmax(last_logits, dim=-1)[target_id].item()


def rlp_thought_policy_loss(thought_logprobs, advantages):
    """Pure-RL RLP Eq. 8 loss over thought tokens only (mu=1 on-policy, kl_beta=0, no NTP CE loss)."""
    g = len(thought_logprobs)
    if g == 0:
        return None
    total = torch.zeros((), dtype=torch.float32, device=thought_logprobs[0].device)
    valid = 0
    for lp, adv in zip(thought_logprobs, advantages):
        if lp.numel() == 0:
            continue
        ratio = torch.exp(lp - lp.detach())
        total = total + (-(adv * ratio)).mean()
        valid += 1
    return total / valid if valid > 0 else None


def run_rlp_arm(
    model, tokenizer, train_items, *, target_flops, seed, lr=DEFAULT_RLP_LR,
    arm='M5', include_ntp_loss=False, ntp_loss_weight=1.0,
    group_size=DEFAULT_RLP_GROUP_SIZE, max_thought_tokens=DEFAULT_RLP_MAX_THOUGHT_TOKENS,
    temperature=DEFAULT_RLP_TEMP, top_p=DEFAULT_RLP_TOP_P, ema_tau=DEFAULT_RLP_EMA_TAU,
    prompts_per_step=DEFAULT_RLP_PROMPTS_PER_STEP,
    max_grad_norm=1.0, arch_cfg=None, device='cuda:0', offload_ema=True,
    local_snapshot_dir=None, ledger=None, optimizer=None, start_cursor=0,
    max_prompts=None, max_optimizer_steps=None, thought_generator=None,
):
    """Run M5 (pure-RL RLP Algorithm 1, zero CE) or M6 (RLP + supervised document NTP CE) at matched FLOPs."""
    assert arm in ('M5', 'M6')
    if prompts_per_step < 1:
        raise ValueError('prompts_per_step must be >= 1')
    if arm == 'M5' and include_ntp_loss:
        raise ValueError('M5 is strictly pure-RL (include_ntp_loss must be False); use M6 for RLP+NTP.')
    if arm == 'M6' and not include_ntp_loss:
        raise ValueError('M6 requires include_ntp_loss=True to isolate RL+NTP vs pure-RL M5.')
    arch_cfg = arch_cfg or load_pretrain_arch_config()
    device_type = 'cuda' if device.startswith('cuda') else 'cpu'
    use_autocast = (device_type == 'cuda')
    if optimizer is None:
        optimizer = make_optimizer(model, lr=lr, device=device)
    if ledger is None:
        ledger = FlopLedger(arm=arm, seed=seed, grad_checkpointing=True)

    # Exact FP32 EMA master weights on CPU + BF16 inference model (lazy-initialized to theta on step 1)
    ema_fp32_state = {
        name: param.detach().to(device='cpu', dtype=torch.float32).clone()
        for name, param in model.named_parameters()
    }
    ema_model = clone_reference_model(
        model, local_snapshot_dir=local_snapshot_dir, offload_to_cpu=offload_ema,
    )
    if not use_autocast:
        ema_model.to(dtype=torch.float32)

    order_rng = random.Random(seed * 10007 + 17)
    order = list(range(len(train_items)))
    order_rng.shuffle(order)
    split_rng = random.Random(seed * 31337 + 91)

    cursor = start_cursor
    seen_ids = {train_items[idx]['id'] for idx in order[:min(cursor, len(order))]}
    step_logs = []
    prompts_processed = 0
    updates_done = 0
    nonzero_var_groups = 0
    observed_target_bytes = 0

    while ledger.total_model_flops < target_flops:
        if max_prompts is not None and prompts_processed >= max_prompts:
            break
        if max_optimizer_steps is not None and updates_done >= max_optimizer_steps:
            break

        # Gather up to prompts_per_step prompts for one accumulated optimizer & EMA update
        chunk = []
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True

        for _ in range(prompts_per_step):
            if ledger.total_model_flops >= target_flops and chunk:
                break
            if max_prompts is not None and prompts_processed >= max_prompts:
                break
            item = train_items[order[cursor % len(order)]]
            seen_ids.add(item['id'])
            cursor += 1
            prompts_processed += 1
            ledger.prompt_exposures += 1
            ledger.unique_prompts = len(seen_ids)

            t_data = perf_counter()
            doc_text = item.get('cpt_document') or item['text']
            prefix_ids, target_id, prefix_text, target_text = select_rlp_split(doc_text, tokenizer, split_rng)
            observed_target_bytes += len(target_text.encode('utf-8'))
            thought_prompt = build_rlp_thought_prompt(prefix_text)
            ledger.data_seconds += perf_counter() - t_data

            # 1. Sample G thoughts c_t^(i) ~ pi_theta(. | prompt)
            t_roll = perf_counter()
            roll_seed = int(hashlib.sha256(f'{seed}:{arm}:{cursor}:{item["id"]}'.encode()).hexdigest()[:8], 16)
            if thought_generator is not None:
                prompt_ids, thoughts = thought_generator(model, tokenizer, thought_prompt, group_size, roll_seed)
            else:
                with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
                    prompt_ids, thoughts = generate_rlp_thoughts(
                        model, tokenizer, thought_prompt,
                        group_size=group_size, max_new_tokens=max_thought_tokens,
                        temperature=temperature, top_p=top_p, seed=roll_seed, device=device,
                    )
            roll_elapsed = perf_counter() - t_roll
            gen_rounds = max((t['generation_rounds'] for t in thoughts), default=1)
            comp_lens = [t['generated_tokens'] for t in thoughts]
            ledger.add_batched_rollout(arch_cfg, len(prompt_ids), gen_rounds, comp_lens, elapsed_s=roll_elapsed)
            update_peak_vram(ledger, device)
            chunk.append({
                'prompt_idx': prompts_processed, 'item': item,
                'prefix_ids': prefix_ids, 'target_id': target_id, 'target_text': target_text,
                'prompt_ids': prompt_ids, 'thoughts': thoughts,
            })

        if not chunk:
            break

        # 2. Compute no-think EMA counterfactual S_ema = log p_phi(x_t | x_<t) ONCE per chunk
        t_ema = perf_counter()
        ema_dtype = torch.bfloat16 if use_autocast else torch.float32
        sync_ema_model_from_fp32(ema_model, ema_fp32_state, dtype=ema_dtype)
        if offload_ema and device_type == 'cuda':
            ema_model.to(device=device, dtype=torch.bfloat16)
        ema_lens = []
        for entry in chunk:
            entry['s_ema'] = next_token_logprob(
                ema_model, entry['prefix_ids'], entry['target_id'],
                device=device, use_autocast=use_autocast, device_type=device_type,
            )
            ema_lens.append(len(entry['prefix_ids']))
        if offload_ema and device_type == 'cuda':
            ema_model.to(device='cpu')
            torch.cuda.empty_cache()
        ledger.add_ema_forward(arch_cfg, ema_lens, logits_positions=1, elapsed_s=perf_counter() - t_ema)
        update_peak_vram(ledger, device)

        # 3. Compute reasoned log-evidence S_pred^(i) = log p_theta(x_t | p, x_<t, <think>c_t</think>)
        t_pred = perf_counter()
        model.config.use_cache = False
        reasoned_lens = []
        for entry in chunk:
            s_preds = []
            for th in entry['thoughts']:
                r_ids = build_rlp_reasoned_context_ids(
                    entry['prompt_ids'], th['body_ids'], entry['target_text'], tokenizer,
                )
                reasoned_lens.append(len(r_ids))
                s_preds.append(next_token_logprob(
                    model, r_ids, entry['target_id'],
                    device=device, use_autocast=use_autocast, device_type=device_type,
                ))
            entry['mean_s_pred'] = sum(s_preds) / group_size
            rewards = [sp - entry['s_ema'] for sp in s_preds]
            advantages, has_var, reward_std = compute_rlp_advantages(rewards)
            entry['rewards'] = rewards
            entry['advantages'] = advantages
            entry['has_var'] = has_var
            entry['reward_std'] = reward_std
            entry['closed_rate'] = sum(int(t['closed_think']) for t in entry['thoughts']) / group_size
            entry['mean_th_tok'] = sum(t['generated_tokens'] for t in entry['thoughts']) / group_size
            entry['pos_frac'] = sum(int(r > 0.0) for r in rewards) / group_size
        ledger.add_reasoned_pred_forward(arch_cfg, reasoned_lens, logits_positions=1, elapsed_s=perf_counter() - t_pred)

        active_rl_entries = [e for e in chunk if e['has_var']]
        nonzero_var_groups += len(active_rl_entries)

        # Restore train mode + gradient checkpointing
        model.config.use_cache = False
        if ledger.grad_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()

        if not active_rl_entries and not include_ntp_loss:
            for entry in chunk:
                step_logs.append({
                    'prompt_idx': entry['prompt_idx'], 'optimizer_step': ledger.optimizer_steps,
                    'target_text': entry['target_text'], 's_ema': entry['s_ema'],
                    'mean_s_pred': entry['mean_s_pred'],
                    'mean_reward': sum(entry['rewards']) / group_size, 'reward_std': 0.0,
                    'min_reward': min(entry['rewards']), 'max_reward': max(entry['rewards']),
                    'positive_reward_frac': entry['pos_frac'], 'closed_think_rate': entry['closed_rate'],
                    'mean_thought_tokens': entry['mean_th_tok'], 'updated': False,
                    'rl_loss': 0.0, 'ntp_loss': 0.0, 'loss': 0.0, 'grad_norm': 0.0,
                    'total_flops': ledger.total_model_flops, 'peak_gib': ledger.peak_allocated_gib,
                })
            continue

        # 5. Accumulated policy backward across chunk: Eq. 8 thought-token RL (+ optional M6 doc NTP CE)
        t_train = perf_counter()
        train_seq_lens = []
        total_sup_toks = 0
        rl_denom = max(1, len(active_rl_entries) * group_size)
        ntp_denom = len(chunk)
        for entry in chunk:
            entry['rl_loss'] = 0.0
            entry['ntp_loss'] = 0.0
            if entry['has_var']:
                for th, adv in zip(entry['thoughts'], entry['advantages']):
                    pg_ids = th['pg_ids']
                    full_ids = entry['prompt_ids'] + pg_ids
                    train_seq_lens.append(len(full_ids))
                    total_sup_toks += len(pg_ids)
                    seq = torch.tensor([full_ids], dtype=torch.long, device=device)
                    lp = sequence_token_logprobs(
                        model, seq, len(entry['prompt_ids']),
                        use_autocast=use_autocast, device_type=device_type,
                    )
                    ratio = torch.exp(lp - lp.detach())
                    loss_i = (-(adv * ratio)).mean() / rl_denom
                    if not torch.isfinite(loss_i):
                        raise RuntimeError(f'{arm} non-finite RL loss at step {ledger.optimizer_steps}: {loss_i.item()}')
                    loss_i.backward()
                    entry['rl_loss'] += loss_i.item()

            if include_ntp_loss:
                doc_ids = encode_cpt_example(tokenizer, entry['item'])
                doc_seq = torch.tensor([doc_ids], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
                    doc_logits = model(input_ids=doc_seq, use_cache=False).logits
                    ntp_loss = cross_entropy(doc_logits[0, :-1, :].float(), doc_seq[0, 1:], reduction='mean')
                    scaled_ntp = (ntp_loss_weight * ntp_loss) / ntp_denom
                if not torch.isfinite(scaled_ntp):
                    raise RuntimeError(f'{arm} non-finite NTP loss at step {ledger.optimizer_steps}: {scaled_ntp.item()}')
                scaled_ntp.backward()
                entry['ntp_loss'] = ntp_loss.item()
                train_seq_lens.append(len(doc_ids))
                total_sup_toks += len(doc_ids) - 1
                ledger.gold_answer_bytes += int(entry['item'].get('gold_answer_bytes', 0))

        ledger.add_train_step(
            arch_cfg, train_seq_lens, total_sup_toks, padding_tokens=0,
            elapsed_s=perf_counter() - t_train,
        )
        t_opt = perf_counter()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
        if not math.isfinite(grad_norm):
            raise RuntimeError(f'{arm} non-finite grad_norm at step {ledger.optimizer_steps}: {grad_norm}')
        optimizer.step()
        ledger.optimizer_steps += 1
        updates_done += 1
        ledger.optimizer_seconds += perf_counter() - t_opt

        # 6. Exact FP32 EMA teacher update on CPU ONCE per chunk (phi <- tau*phi + (1-tau)*theta)
        t_ema_upd = perf_counter()
        update_ema_fp32_state(ema_fp32_state, model, tau=ema_tau)
        ledger.ema_update_seconds += perf_counter() - t_ema_upd
        update_peak_vram(ledger, device)

        for entry in chunk:
            step_logs.append({
                'prompt_idx': entry['prompt_idx'], 'optimizer_step': ledger.optimizer_steps,
                'target_text': entry['target_text'], 's_ema': entry['s_ema'],
                'mean_s_pred': entry['mean_s_pred'],
                'mean_reward': sum(entry['rewards']) / group_size, 'reward_std': entry['reward_std'],
                'min_reward': min(entry['rewards']), 'max_reward': max(entry['rewards']),
                'positive_reward_frac': entry['pos_frac'], 'closed_think_rate': entry['closed_rate'],
                'mean_thought_tokens': entry['mean_th_tok'], 'updated': True,
                'rl_loss': entry['rl_loss'], 'ntp_loss': entry['ntp_loss'],
                'loss': entry['rl_loss'] + ntp_loss_weight * entry['ntp_loss'], 'grad_norm': grad_norm,
                'total_flops': ledger.total_model_flops, 'peak_gib': ledger.peak_allocated_gib,
            })

    del ema_model, ema_fp32_state
    tail_n = max(3, prompts_per_step)
    tail = step_logs[-tail_n:] if step_logs else []
    stats = {
        'prompts_processed': prompts_processed,
        'updates_done': updates_done,
        'prompts_per_step': prompts_per_step,
        'nonzero_var_groups': nonzero_var_groups,
        'nonzero_var_rate': nonzero_var_groups / max(1, prompts_processed),
        'mean_s_ema': sum(s['s_ema'] for s in step_logs) / max(1, len(step_logs)),
        'mean_s_pred': sum(s['mean_s_pred'] for s in step_logs) / max(1, len(step_logs)),
        'mean_reward_std': sum(s['reward_std'] for s in step_logs) / max(1, len(step_logs)),
        'mean_reward': sum(s['mean_reward'] for s in step_logs) / max(1, len(step_logs)),
        'mean_positive_reward_frac': sum(s['positive_reward_frac'] for s in step_logs) / max(1, len(step_logs)),
        'mean_closed_think_rate': sum(s['closed_think_rate'] for s in step_logs) / max(1, len(step_logs)),
        'mean_thought_tokens': sum(s['mean_thought_tokens'] for s in step_logs) / max(1, len(step_logs)),
        'last3_mean_thought_tokens': sum(s['mean_thought_tokens'] for s in tail) / max(1, len(tail)),
        'last3_nonzero_var_rate': sum(int(s['reward_std'] > 1e-8) for s in tail) / max(1, len(tail)),
        'observed_target_bytes': observed_target_bytes,
    }
    return ledger, optimizer, cursor, step_logs, stats
