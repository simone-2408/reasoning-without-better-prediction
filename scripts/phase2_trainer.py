"""Compute-matched full-parameter BF16 training engine for Phase II arms M1 (CPT), M2 (GRPO), M3 (CPT->GRPO), M4 (SFT)."""

import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy, log_softmax

from scripts.build_phase1_reasoning_suite import FEW_SHOT_EXAMPLES
from scripts.phase2_flop_ledger import FlopLedger, load_pretrain_arch_config
from scripts.phase2_verifier import score_raw_completion
from scripts.run_phase1_l4_session import write_json
from scripts.run_phase1_reasoning import build_prompt, generate_one
from scripts.score_raw_nll import ROOT, TOKENIZER_CHECKPOINT

INIT_CHECKPOINT = 'pretrain_600000'


def verify_phase2_pool(data_dir, manifest_path=None):
    """Verify deterministic Phase II train/val JSONL files match the frozen manifest SHA-256."""
    manifest_path = manifest_path or (ROOT / 'evidence/phase2_pool_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'phase2-math-pool-v1':
        raise ValueError(f"Unexpected Phase II manifest schema: {manifest.get('schema')}")
    train_path = data_dir / 'train.jsonl'
    val_path = data_dir / 'val.jsonl'
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f'Missing train.jsonl or val.jsonl in {data_dir}')
    train_raw = train_path.read_bytes()
    val_raw = val_path.read_bytes()
    if hashlib.sha256(train_raw).hexdigest() != manifest['train_sha256']:
        raise ValueError('Phase II train.jsonl SHA-256 mismatch against frozen manifest')
    if hashlib.sha256(val_raw).hexdigest() != manifest['val_sha256']:
        raise ValueError('Phase II val.jsonl SHA-256 mismatch against frozen manifest')
    train_items = [json.loads(line) for line in train_raw.decode('utf-8').splitlines() if line.strip()]
    val_items = [json.loads(line) for line in val_raw.decode('utf-8').splitlines() if line.strip()]
    return train_items, val_items, manifest


def set_all_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(model, lr, device='cuda:0'):
    """Use fused AdamW on CUDA to avoid the ~4 GiB foreach temporary buffer spike during optimizer.step()."""
    use_fused = device.startswith('cuda') and torch.cuda.is_available()
    kwargs = {'lr': lr, 'betas': (0.9, 0.95), 'weight_decay': 0.01}
    if use_fused:
        kwargs['fused'] = True
    return torch.optim.AdamW(model.parameters(), **kwargs)


def load_pretrain_for_training(*, device='cuda:0', grad_checkpointing=True):
    """Load exact pinned pretrain_600000 in FP32 master weights for autocast BF16 training + canonical tokenizer."""
    if device.startswith('cuda'):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('Phase II training requires a native-BF16 CUDA runtime (L4/A100/H100/G4)')

    sources = json.loads((ROOT / 'configs/sources.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text(encoding='utf-8'))
    entry = audit['checkpoints'][INIT_CHECKPOINT]
    if entry['revision'] != sources['checkpoints'][INIT_CHECKPOINT]:
        raise ValueError('pretrain_600000 revision mismatch')

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    from scripts.smoke_k2 import verified_snapshot

    tok_entry = audit['checkpoints'][TOKENIZER_CHECKPOINT]
    tok_file = Path(hf_hub_download(audit['model'], 'tokenizer.json', revision=tok_entry['revision']))
    tok_sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
    if tok_sha != tok_entry['file_sha256']['tokenizer.json']:
        raise ValueError('Canonical tokenizer SHA-256 mismatch')
    tokenizer = Tokenizer.from_file(str(tok_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    local = verified_snapshot(audit['model'], entry, 2_300_000_000)
    # FP32 master weights on GPU for exact small AdamW updates under torch.amp.autocast(bf16)
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, device_map={'': device}, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    return model, tokenizer, entry['revision'], tok_sha, local


def clone_reference_model(model, *, local_snapshot_dir=None, offload_to_cpu=True):
    """Create a frozen BF16 snapshot of the current policy weights with zero extra CUDA peak VRAM."""
    target_device = 'cpu' if offload_to_cpu else next(model.parameters()).device
    if local_snapshot_dir is not None:
        from transformers import AutoModelForCausalLM

        ref = AutoModelForCausalLM.from_pretrained(
            local_snapshot_dir, trust_remote_code=True, local_files_only=True, use_safetensors=True,
            dtype=torch.bfloat16, device_map={'': 'cpu'}, attn_implementation='sdpa',
        )
        cpu_bf16_state = {k: v.detach().to(device='cpu', dtype=torch.bfloat16) for k, v in model.state_dict().items()}
        ref.load_state_dict(cpu_bf16_state, strict=True)
        if target_device != 'cpu':
            ref.to(device=target_device)
    else:
        ref = copy.deepcopy(model).to(device=target_device, dtype=torch.bfloat16)
    ref.eval()
    ref.config.use_cache = False
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def encode_cpt_example(tokenizer, item):
    eos_id = tokenizer.token_to_id('<|endoftext|>')
    ids = tokenizer.encode(item['cpt_document'], add_special_tokens=False).ids
    if eos_id is not None:
        ids = ids + [eos_id]
    return ids


def encode_sft_example(tokenizer, item):
    eos_id = tokenizer.token_to_id('<|endoftext|>')
    prompt = build_prompt(item['question'], 'raw_cot', FEW_SHOT_EXAMPLES)
    p_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    c_ids = tokenizer.encode(item['sft_completion'], add_special_tokens=False).ids
    if eos_id is not None:
        c_ids = c_ids + [eos_id]
    return p_ids, c_ids


def sequence_token_logprobs(model, input_ids, completion_start, *, use_autocast=True, device_type='cuda'):
    """Compute exact per-token log-probabilities for target positions [completion_start .. T-1] in FP32."""
    # input_ids: (1, T)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
        logits = model(input_ids=input_ids, use_cache=False).logits
    # Position t-1 predicts token t
    shift_logits = logits[0, completion_start - 1:-1, :].float()
    shift_targets = input_ids[0, completion_start:]
    lprobs = log_softmax(shift_logits, dim=-1)
    return lprobs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)


def compute_grpo_advantages(rewards):
    """Standard group-relative normalized advantages; returns (advantages, is_mixed)."""
    g = len(rewards)
    if g == 0:
        return [], False
    mean_r = sum(rewards) / g
    var_r = sum((r - mean_r) ** 2 for r in rewards) / g
    std_r = math.sqrt(var_r)
    if std_r < 1e-8:
        return [0.0] * g, False
    return [(r - mean_r) / (std_r + 1e-8) for r in rewards], True


def grpo_token_loss(policy_logprobs, ref_logprobs, advantages, *, kl_beta=0.04):
    """Token-normalized on-policy GRPO surrogate + unbiased Schulman KL estimator across a group.

    policy_logprobs, ref_logprobs: lists of 1D FP32 tensors (one per completion in the group).
    advantages: list of float group-normalized advantages (length G).
    """
    total_tokens = sum(lp.numel() for lp in policy_logprobs)
    if total_tokens == 0:
        return None, 0.0
    total_loss = torch.zeros((), dtype=torch.float32, device=policy_logprobs[0].device)
    total_kl = 0.0
    for lp, rlp, adv in zip(policy_logprobs, ref_logprobs, advantages):
        if lp.numel() == 0:
            continue
        # On-policy (mu=1) ratio = exp(lp - lp.detach()) has value 1.0 and exact policy gradient d(lp)
        ratio = torch.exp(lp - lp.detach())
        log_ratio_ref = (rlp.detach() - lp).clamp(-20.0, 20.0)
        kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
        total_loss = total_loss + (-(adv * ratio) + kl_beta * kl).sum()
        total_kl += kl.detach().sum().item()
    return total_loss / total_tokens, total_kl / total_tokens


def save_training_checkpoint(ckpt_dir, model, optimizer, ledger, cursor, rng_state, extra=None):
    """Atomically save full resumable training state (weights + optimizer + ledger + cursor + RNG)."""
    t0 = perf_counter()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_dir / 'trainer_state.pt.tmp'
    final_pt = ckpt_dir / 'trainer_state.pt'
    payload = {
        'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'optimizer_state_dict': optimizer.state_dict(),
        'cursor': cursor,
        'rng_state': rng_state,
        'extra': extra or {},
    }
    torch.save(payload, tmp_pt)
    tmp_pt.replace(final_pt)
    ledger.checkpoint_io_seconds += perf_counter() - t0
    meta_tmp = ckpt_dir / 'ledger.json.tmp'
    write_json(meta_tmp, {'cursor': cursor, 'ledger': ledger.to_dict(), 'extra': extra or {}})
    meta_tmp.replace(ckpt_dir / 'ledger.json')


def load_training_checkpoint(ckpt_dir, model, optimizer, device='cuda:0'):
    """Restore full resumable training state (weights + optimizer + ledger + cursor + RNG)."""
    state = torch.load(ckpt_dir / 'trainer_state.pt', map_location='cpu', weights_only=False)
    model.load_state_dict({k: v.to(device) for k, v in state['model_state_dict'].items()})
    optimizer.load_state_dict(state['optimizer_state_dict'])
    # Move optimizer state tensors onto target device
    for st in optimizer.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)
    meta = json.loads((ckpt_dir / 'ledger.json').read_text(encoding='utf-8'))
    ledger = FlopLedger.from_dict(meta['ledger'])
    return ledger, state['cursor'], state['rng_state'], state.get('extra', {})


def capture_rng_state():
    state = {
        'py': random.getstate(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state['py'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all(state['cuda'])


def update_peak_vram(ledger, device='cuda:0'):
    if device.startswith('cuda') and torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**3
        cap = torch.cuda.get_device_properties(0).total_memory / 1024**3
        ledger.peak_allocated_gib = max(ledger.peak_allocated_gib, peak)
        ledger.gpu_capacity_gib = cap


def run_supervised_arm(
    arm, model, tokenizer, train_items, *, target_flops, seed, lr=1e-5,
    grad_accum=4, max_grad_norm=1.0, arch_cfg=None, device='cuda:0',
    ledger=None, optimizer=None, start_cursor=0, max_steps=None,
    ckpt_dir=None, save_every_steps=0,
):
    """Run M1 (CPT) or M4 (masked SFT) until total_model_flops >= target_flops (or max_steps)."""
    assert arm in ('M1', 'M4')
    arch_cfg = arch_cfg or load_pretrain_arch_config()
    device_type = 'cuda' if device.startswith('cuda') else 'cpu'
    use_autocast = (device_type == 'cuda')
    if optimizer is None:
        optimizer = make_optimizer(model, lr=lr, device=device)
    if ledger is None:
        ledger = FlopLedger(arm=arm, seed=seed, grad_checkpointing=True)

    # Deterministic per-seed permutation of shared problem pool
    order_rng = random.Random(seed * 10007 + 17)
    order = list(range(len(train_items)))
    order_rng.shuffle(order)

    cursor = start_cursor
    seen_ids = {train_items[idx]['id'] for idx in order[:min(cursor, len(order))]}
    step_logs = []
    model.train()
    model.config.use_cache = False

    steps_done = 0
    while ledger.total_model_flops < target_flops:
        if max_steps is not None and steps_done >= max_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        batch_seq_lens = []
        batch_sup_tokens = 0
        t_train = perf_counter()

        for _ in range(grad_accum):
            item = train_items[order[cursor % len(order)]]
            seen_ids.add(item['id'])
            cursor += 1
            ledger.prompt_exposures += 1
            ledger.gold_answer_bytes += int(item['gold_answer_bytes'])

            t_data = perf_counter()
            if arm == 'M1':
                ids = encode_cpt_example(tokenizer, item)
                comp_start = 1
            else:
                p_ids, c_ids = encode_sft_example(tokenizer, item)
                ids = p_ids + c_ids
                comp_start = len(p_ids)
            ledger.data_seconds += perf_counter() - t_data

            seq = torch.tensor([ids], dtype=torch.long, device=device)
            sup_len = len(ids) - comp_start
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
                logits = model(input_ids=seq, use_cache=False).logits
                shift_logits = logits[0, comp_start - 1:-1, :].float()
                shift_targets = seq[0, comp_start:]
                loss = cross_entropy(shift_logits, shift_targets, reduction='mean') / grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f'{arm} non-finite loss at step {ledger.optimizer_steps}: {loss.item()}')
            loss.backward()
            batch_loss += loss.item()
            batch_seq_lens.append(len(ids))
            batch_sup_tokens += sup_len

        ledger.add_train_step(
            arch_cfg, batch_seq_lens, batch_sup_tokens, padding_tokens=0,
            elapsed_s=perf_counter() - t_train,
        )
        t_opt = perf_counter()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
        if not math.isfinite(grad_norm):
            raise RuntimeError(f'{arm} non-finite grad_norm at step {ledger.optimizer_steps}: {grad_norm}')
        optimizer.step()
        ledger.optimizer_steps += 1
        ledger.optimizer_seconds += perf_counter() - t_opt
        ledger.unique_prompts = len(seen_ids)
        update_peak_vram(ledger, device)
        steps_done += 1

        step_logs.append({
            'step': ledger.optimizer_steps,
            'loss': batch_loss,
            'grad_norm': grad_norm,
            'total_flops': ledger.total_model_flops,
            'peak_gib': ledger.peak_allocated_gib,
        })
        if ckpt_dir is not None and save_every_steps > 0 and ledger.optimizer_steps % save_every_steps == 0:
            save_training_checkpoint(ckpt_dir, model, optimizer, ledger, cursor, capture_rng_state())

    return ledger, optimizer, cursor, step_logs


def run_grpo_arm(
    arm, model, ref_model, tokenizer, train_items, *, target_flops, seed, lr=1e-5,
    group_size=8, max_new_tokens=256, temperature=0.7, top_p=0.95, kl_beta=0.04,
    max_grad_norm=1.0, arch_cfg=None, device='cuda:0', offload_ref=True,
    ledger=None, optimizer=None, start_cursor=0, max_steps=None, max_optimizer_steps=None,
    ckpt_dir=None, save_every_steps=0,
):
    """Run pure binary-verifier GRPO (M2, or stage 2 of M3) until total_model_flops >= target_flops."""
    assert arm in ('M2', 'M3')
    arch_cfg = arch_cfg or load_pretrain_arch_config()
    device_type = 'cuda' if device.startswith('cuda') else 'cpu'
    use_autocast = (device_type == 'cuda')
    if optimizer is None:
        optimizer = make_optimizer(model, lr=lr, device=device)
    if ledger is None:
        ledger = FlopLedger(arm=arm, seed=seed, grad_checkpointing=True)

    order_rng = random.Random(seed * 10007 + 17)
    order = list(range(len(train_items)))
    order_rng.shuffle(order)

    cursor = start_cursor
    seen_ids = {train_items[idx]['id'] for idx in order[:min(cursor, len(order))]}
    step_logs = []
    prompts_processed = 0
    mixed_groups = 0
    zero_groups = 0
    all_groups = 0
    first_optimizer_step = ledger.optimizer_steps

    while ledger.total_model_flops < target_flops:
        if max_steps is not None and prompts_processed >= max_steps:
            break
        if max_optimizer_steps is not None and ledger.optimizer_steps - first_optimizer_step >= max_optimizer_steps:
            break
        item = train_items[order[cursor % len(order)]]
        seen_ids.add(item['id'])
        cursor += 1
        prompts_processed += 1
        ledger.prompt_exposures += 1
        ledger.unique_prompts = len(seen_ids)

        prompt = build_prompt(item['question'], 'raw_cot', FEW_SHOT_EXAMPLES)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids

        # 1. On-policy rollout generation (eval + KV cache + autocast BF16, zero gradients)
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        t_roll = perf_counter()
        rollout_seed = int(hashlib.sha256(f'{seed}:{arm}:{cursor}:{item["id"]}'.encode()).hexdigest()[:8], 16)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast):
            comps = generate_one(
                model, tokenizer, prompt, 'raw_cot',
                max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=top_p,
                num_return_sequences=group_size, seed=rollout_seed, device=device,
            )
        roll_elapsed = perf_counter() - t_roll

        # 2. Binary strict verifier (zero gold tokens ever enter the model)
        t_ver = perf_counter()
        rewards = []
        comp_token_seqs = []
        gen_lengths = []
        parse_valid_count = 0
        for comp in comps:
            ver = score_raw_completion(comp['response'], item['expected'])
            rewards.append(ver['reward'])
            parse_valid_count += int(ver['parse_valid'])
            c_ids = tokenizer.encode(comp['response'], add_special_tokens=False).ids
            if not c_ids:
                eos_id = tokenizer.token_to_id('<|endoftext|>') or 1
                c_ids = [eos_id]
            comp_token_seqs.append(c_ids)
            gen_lengths.append(comp['generated_tokens'])
        ledger.verifier_seconds += perf_counter() - t_ver
        rounds = {comp['generation_rounds'] for comp in comps}
        if len(comps) != group_size or len(rounds) != 1 or min(rounds) < 1:
            raise RuntimeError('Rollout output does not match the fixed-width generation batch')
        ledger.add_batched_rollout(arch_cfg, len(prompt_ids), rounds.pop(), gen_lengths, elapsed_s=roll_elapsed)
        update_peak_vram(ledger, device)

        advantages, is_mixed = compute_grpo_advantages(rewards)
        n_correct = int(sum(rewards))
        if is_mixed:
            mixed_groups += 1
        elif n_correct == 0:
            zero_groups += 1
            ledger.failed_rollouts += group_size
        else:
            all_groups += 1

        # Restore train mode + gradient checkpointing
        model.config.use_cache = False
        if ledger.grad_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()

        if not is_mixed:
            # Zero-advantage group: skip no-op backward while keeping rollout cost in ledger
            step_logs.append({
                'prompt_idx': prompts_processed,
                'optimizer_step': ledger.optimizer_steps,
                'mean_reward': sum(rewards) / group_size,
                'parse_valid_rate': parse_valid_count / group_size,
                'mixed': False,
                'loss': 0.0,
                'kl': 0.0,
                'grad_norm': 0.0,
                'total_flops': ledger.total_model_flops,
                'peak_gib': ledger.peak_allocated_gib,
            })
            continue

        # 3. Reference policy log-probabilities (CPU-offloaded ref_model swapped in cleanly while grads=None)
        t_ref = perf_counter()
        if offload_ref and device_type == 'cuda':
            ref_model.to(device=device, dtype=torch.bfloat16)
        ref_logprobs = []
        seq_lens = []
        with torch.inference_mode():
            for c_ids in comp_token_seqs:
                full_ids = prompt_ids + c_ids
                seq_lens.append(len(full_ids))
                seq = torch.tensor([full_ids], dtype=torch.long, device=device)
                rlp = sequence_token_logprobs(
                    ref_model, seq, len(prompt_ids), use_autocast=use_autocast, device_type=device_type,
                )
                ref_logprobs.append(rlp.detach())
        if offload_ref and device_type == 'cuda':
            ref_model.to(device='cpu')
            torch.cuda.empty_cache()
        ledger.add_ref_forward(arch_cfg, seq_lens, elapsed_s=perf_counter() - t_ref)
        update_peak_vram(ledger, device)

        # 4. On-policy GRPO forward + backward (microbatch=1 per rollout to keep peak VRAM tiny)
        t_train = perf_counter()
        total_comp_tokens = sum(len(c_ids) for c_ids in comp_token_seqs)
        accum_loss = 0.0
        accum_kl = 0.0
        for c_ids, rlp, adv in zip(comp_token_seqs, ref_logprobs, advantages):
            full_ids = prompt_ids + c_ids
            seq = torch.tensor([full_ids], dtype=torch.long, device=device)
            lp = sequence_token_logprobs(
                model, seq, len(prompt_ids), use_autocast=use_autocast, device_type=device_type,
            )
            ratio = torch.exp(lp - lp.detach())
            log_ratio_ref = (rlp - lp).clamp(-20.0, 20.0)
            kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
            loss_i = (-(adv * ratio) + kl_beta * kl).sum() / total_comp_tokens
            if not torch.isfinite(loss_i):
                raise RuntimeError(f'{arm} non-finite GRPO loss at step {ledger.optimizer_steps}: {loss_i.item()}')
            loss_i.backward()
            accum_loss += loss_i.item()
            accum_kl += kl.detach().sum().item() / total_comp_tokens

        ledger.add_train_step(
            arch_cfg, seq_lens, total_comp_tokens, padding_tokens=0,
            elapsed_s=perf_counter() - t_train,
        )
        t_opt = perf_counter()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
        if not math.isfinite(grad_norm):
            raise RuntimeError(f'{arm} non-finite GRPO grad_norm at step {ledger.optimizer_steps}: {grad_norm}')
        optimizer.step()
        ledger.optimizer_steps += 1
        ledger.optimizer_seconds += perf_counter() - t_opt
        update_peak_vram(ledger, device)

        step_logs.append({
            'prompt_idx': prompts_processed,
            'optimizer_step': ledger.optimizer_steps,
            'mean_reward': sum(rewards) / group_size,
            'parse_valid_rate': parse_valid_count / group_size,
            'mixed': True,
            'loss': accum_loss,
            'kl': accum_kl,
            'grad_norm': grad_norm,
            'total_flops': ledger.total_model_flops,
            'peak_gib': ledger.peak_allocated_gib,
        })
        if ckpt_dir is not None and save_every_steps > 0 and ledger.optimizer_steps % save_every_steps == 0:
            save_training_checkpoint(ckpt_dir, model, optimizer, ledger, cursor, capture_rng_state())

    summary_stats = {
        'prompts_processed': prompts_processed,
        'mixed_groups': mixed_groups,
        'zero_groups': zero_groups,
        'all_correct_groups': all_groups,
        'mixed_group_rate': mixed_groups / max(1, prompts_processed),
    }
    return ledger, optimizer, cursor, step_logs, summary_stats
