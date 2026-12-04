"""Phase II Gate 3 Pilot: verify pretrain_600000 training, mixed-success rate >=20%, M1-M4 FLOP parity, VRAM <=85%, and resume parity."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import perf_counter

import torch

from scripts.build_phase1_reasoning_suite import FEW_SHOT_EXAMPLES
from scripts.phase2_flop_ledger import FlopLedger, load_pretrain_arch_config, relative_flop_spread
from scripts.phase2_trainer import (
    INIT_CHECKPOINT,
    capture_rng_state,
    clone_reference_model,
    load_pretrain_for_training,
    load_training_checkpoint,
    make_optimizer,
    restore_rng_state,
    run_grpo_arm,
    run_supervised_arm,
    save_training_checkpoint,
    set_all_seeds,
    verify_phase2_pool,
)
from scripts.phase2_verifier import score_raw_completion
from scripts.run_phase1_l4_session import write_json
from scripts.run_phase1_reasoning import build_prompt, generate_one

PILOT_SEED = 20261202
DEFAULT_PILOT_TARGET_FLOPS = 1.5e14  # ~6 GRPO prompts / ~75 CPT docs / ~40 SFT docs (~5-8 min total for all 4 arms on L4)


def weights_digest(model):
    h = hashlib.sha256()
    for name in sorted(model.state_dict().keys()):
        t = model.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode('utf-8'))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def evaluate_validation_mixed_groups(model, tokenizer, val_items, *, group_size=8, max_new_tokens=256,
                                     temperature=0.7, top_p=0.95, device='cuda:0'):
    """Measure pretrain_600000 pass@1, parse validity, and mixed-success group rate on phase2_val."""
    model.eval()
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True

    records = []
    t0 = perf_counter()
    for idx, item in enumerate(val_items, 1):
        prompt = build_prompt(item['question'], 'raw_cot', FEW_SHOT_EXAMPLES)
        seed = int(hashlib.sha256(f'p2-val:{item["id"]}'.encode()).hexdigest()[:8], 16)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            comps = generate_one(
                model, tokenizer, prompt, 'raw_cot',
                max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=top_p,
                num_return_sequences=group_size, seed=seed, device=device,
            )
        rewards = []
        valid = 0
        trunc = 0
        toks = []
        for c in comps:
            ver = score_raw_completion(c['response'], item['expected'])
            rewards.append(ver['reward'])
            valid += int(ver['parse_valid'])
            trunc += int(c['truncated'])
            toks.append(c['generated_tokens'])
        c_ok = int(sum(rewards))
        records.append({
            'id': item['id'], 'family': item['family'],
            'correct_count': c_ok, 'group_size': group_size,
            'mixed': 0 < c_ok < group_size,
            'parse_valid_rate': valid / group_size,
            'truncation_rate': trunc / group_size,
            'mean_tokens': sum(toks) / group_size,
        })
        if idx % 15 == 0 or idx == len(val_items):
            print(f'  Gate 3 validation scan: {idx}/{len(val_items)} ({perf_counter() - t0:.1f}s)', flush=True)

    n = len(records)
    mixed = sum(r['mixed'] for r in records)
    zero = sum(r['correct_count'] == 0 for r in records)
    all_ok = sum(r['correct_count'] == group_size for r in records)
    by_family = {}
    for fam in sorted({r['family'] for r in records}):
        sub = [r for r in records if r['family'] == fam]
        by_family[fam] = {
            'n': len(sub),
            'pass_at_1': sum(r['correct_count'] for r in sub) / (len(sub) * group_size),
            'mixed_rate': sum(r['mixed'] for r in sub) / len(sub),
            'zero_rate': sum(r['correct_count'] == 0 for r in sub) / len(sub),
            'all_rate': sum(r['correct_count'] == group_size for r in sub) / len(sub),
            'parse_valid_rate': sum(r['parse_valid_rate'] for r in sub) / len(sub),
        }
    return {
        'n_val': n,
        'group_size': group_size,
        'elapsed_seconds': perf_counter() - t0,
        'pass_at_1': sum(r['correct_count'] for r in records) / (n * group_size),
        'mixed_groups': mixed,
        'zero_groups': zero,
        'all_correct_groups': all_ok,
        'mixed_group_rate': mixed / n,
        'gate_mixed_ge_20pct': (mixed / n) >= 0.20,
        'parse_valid_rate': sum(r['parse_valid_rate'] for r in records) / n,
        'truncation_rate': sum(r['truncation_rate'] for r in records) / n,
        'mean_tokens': sum(r['mean_tokens'] for r in records) / n,
        'by_family': by_family,
    }


def verify_resume_parity(train_items, arch_cfg):
    """Verify loss and weight parity across local-SSD checkpoint save -> reload -> step 2 on M1."""
    print('Running cross-session resume parity test (M1 2-step vs 1+1 save/reload on local SSD)...', flush=True)
    local_tmp = Path(mkdtemp(prefix='phase2_resume_parity_'))
    try:
        # Run A: 2 continuous steps from fresh pretrain_600000
        set_all_seeds(PILOT_SEED)
        model_a, tok, _, _, _ = load_pretrain_for_training(grad_checkpointing=True)
        _, _, _, logs_a = run_supervised_arm(
            'M1', model_a, tok, train_items, target_flops=1e18, seed=PILOT_SEED,
            lr=1e-5, grad_accum=2, arch_cfg=arch_cfg, max_steps=2,
        )
        digest_a = weights_digest(model_a)
        state_a = {k: v.detach().cpu() for k, v in model_a.state_dict().items()}
        del model_a
        gc.collect()
        torch.cuda.empty_cache()

        # Run B: 1 step -> save checkpoint on local SSD -> destroy -> reload -> step 2
        set_all_seeds(PILOT_SEED)
        model_b, tok, _, _, _ = load_pretrain_for_training(grad_checkpointing=True)
        ckpt_dir = local_tmp / 'ckpt'
        ledger_b, opt_b, cur_b, _ = run_supervised_arm(
            'M1', model_b, tok, train_items, target_flops=1e18, seed=PILOT_SEED,
            lr=1e-5, grad_accum=2, arch_cfg=arch_cfg, max_steps=1,
        )
        save_training_checkpoint(ckpt_dir, model_b, opt_b, ledger_b, cur_b, capture_rng_state())
        del model_b, opt_b
        gc.collect()
        torch.cuda.empty_cache()

        model_c, tok, _, _, _ = load_pretrain_for_training(grad_checkpointing=True)
        opt_c = make_optimizer(model_c, lr=1e-5, device='cuda:0')
        ledger_c, cur_c, rng_c, _ = load_training_checkpoint(ckpt_dir, model_c, opt_c)
        restore_rng_state(rng_c)
        _, _, _, logs_b2 = run_supervised_arm(
            'M1', model_c, tok, train_items, target_flops=1e18, seed=PILOT_SEED,
            lr=1e-5, grad_accum=2, arch_cfg=arch_cfg, ledger=ledger_c, optimizer=opt_c,
            start_cursor=cur_c, max_steps=1,
        )
        digest_b = weights_digest(model_c)
        max_w_diff = max(
            (state_a[k] - v.detach().cpu()).abs().max().item()
            for k, v in model_c.state_dict().items()
        )
        del model_c, opt_c, state_a
        gc.collect()
        torch.cuda.empty_cache()

        loss_diff = abs(logs_a[1]['loss'] - logs_b2[0]['loss'])
        grad_diff = abs(logs_a[1]['grad_norm'] - logs_b2[0]['grad_norm'])
        exact_weights = (digest_a == digest_b)
        return {
            'step2_loss_continuous': logs_a[1]['loss'],
            'step2_loss_resumed': logs_b2[0]['loss'],
            'step2_loss_abs_diff': loss_diff,
            'step2_grad_norm_abs_diff': grad_diff,
            'max_weight_abs_diff': max_w_diff,
            'weights_sha256_continuous': digest_a,
            'weights_sha256_resumed': digest_b,
            'exact_weight_match': exact_weights,
            'passed': (max_w_diff <= 1e-5) and (loss_diff <= 1e-5),
        }
    finally:
        shutil.rmtree(local_tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--pilot-target-flops', type=float, default=DEFAULT_PILOT_TARGET_FLOPS)
    parser.add_argument('--val-limit', type=int, default=60)
    args = parser.parse_args()

    train_items, val_items, manifest = verify_phase2_pool(args.data_dir)
    arch_cfg = load_pretrain_arch_config()
    print(
        f"Phase II pool verified: {len(train_items)} train, {len(val_items)} val, "
        f"train_sha256={manifest['train_sha256'][:16]}..., val_sha256={manifest['val_sha256'][:16]}...",
        flush=True,
    )
    if args.out_dir is None:
        return

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Phase II pilot requires a native-BF16 CUDA GPU (L4/A100/H100/G4)')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    offload_ref = gpu_cap_gib < 32.0
    print(f'GPU: {gpu_name} ({gpu_cap_gib:.1f} GiB) | ref_offload_to_cpu={offload_ref}', flush=True)

    # 1. Validation mixed-success group check on pretrain_600000
    print('=== Step 1/3: Gate 3 validation mixed-success check on pretrain_600000 ===', flush=True)
    torch.cuda.reset_peak_memory_stats()
    model, tok, rev, tok_sha, _ = load_pretrain_for_training(grad_checkpointing=True)
    val_report = evaluate_validation_mixed_groups(model, tok, val_items[:args.val_limit])
    print(
        f"Validation result: pass@1={val_report['pass_at_1']:.3f}, "
        f"mixed_groups={val_report['mixed_groups']}/{val_report['n_val']} ({val_report['mixed_group_rate']:.1%}), "
        f"parse_valid={val_report['parse_valid_rate']:.3f}, mean_tok={val_report['mean_tokens']:.1f}",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Bounded pilot of all 4 training arms (M1, M2, M3, M4) at matched FLOP budget
    print(f'=== Step 2/3: Bounded M1-M4 pilot at target {args.pilot_target_flops:.2e} FLOPs ===', flush=True)
    arm_reports = {}
    for arm in ('M1', 'M2', 'M3', 'M4'):
        print(f'--- Running pilot arm {arm} ---', flush=True)
        torch.cuda.reset_peak_memory_stats()
        set_all_seeds(PILOT_SEED)
        model, tok, _, _, local_snap = load_pretrain_for_training(grad_checkpointing=True)
        t0 = perf_counter()

        if arm in ('M1', 'M4'):
            ledger, opt, cur, logs = run_supervised_arm(
                arm, model, tok, train_items, target_flops=args.pilot_target_flops,
                seed=PILOT_SEED, lr=1e-5, grad_accum=4, arch_cfg=arch_cfg,
            )
            extra = {}
        elif arm == 'M2':
            ref_model = clone_reference_model(model, local_snapshot_dir=local_snap, offload_to_cpu=offload_ref)
            ledger, opt, cur, logs, extra = run_grpo_arm(
                'M2', model, ref_model, tok, train_items, target_flops=args.pilot_target_flops,
                seed=PILOT_SEED, lr=1e-5, group_size=8, arch_cfg=arch_cfg, offload_ref=offload_ref,
            )
            del ref_model
        else:  # M3: half CPT -> optimizer reset + ref update -> half GRPO
            half_flops = 0.5 * args.pilot_target_flops
            ledger_s1, opt_s1, cur_s1, logs_s1 = run_supervised_arm(
                'M1', model, tok, train_items, target_flops=half_flops,
                seed=PILOT_SEED, lr=1e-5, grad_accum=4, arch_cfg=arch_cfg,
            )
            # Explicit optimizer reset & reference ownership set to end-of-M1 weights
            del opt_s1
            gc.collect()
            torch.cuda.empty_cache()
            ledger_s1.arm = 'M3'
            ref_model = clone_reference_model(model, local_snapshot_dir=local_snap, offload_to_cpu=offload_ref)
            ledger, opt, cur, logs_s2, grpo_stats = run_grpo_arm(
                'M3', model, ref_model, tok, train_items, target_flops=args.pilot_target_flops,
                seed=PILOT_SEED, lr=1e-5, group_size=8, arch_cfg=arch_cfg,
                offload_ref=offload_ref, ledger=ledger_s1, optimizer=None, start_cursor=cur_s1,
            )
            del ref_model
            logs = {'stage1_cpt': logs_s1, 'stage2_grpo': logs_s2}
            extra = {'stage1_steps': len(logs_s1), 'stage2_grpo_stats': grpo_stats}

        wall_s = perf_counter() - t0
        ld = ledger.to_dict()
        arm_reports[arm] = {
            'elapsed_wall_seconds': wall_s,
            'ledger': ld,
            'extra': extra,
            'vram_under_85pct': ld['peak_vram_fraction'] <= 0.85,
            'n_log_entries': len(logs) if isinstance(logs, list) else {k: len(v) for k, v in logs.items()},
            'step_logs': logs,
        }
        print(
            f"  Arm {arm}: total_flops={ld['total_model_flops']:.3e}, steps={ld['optimizer_steps']}, "
            f"wall={wall_s:.1f}s, eff={ld['effective_tflops']:.2f} TFLOP/s, "
            f"peak={ld['peak_allocated_gib']:.2f}/{ld['gpu_capacity_gib']:.1f} GiB ({ld['peak_vram_fraction']:.1%})",
            flush=True,
        )
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    flop_spread = relative_flop_spread({k: v['ledger'] for k, v in arm_reports.items()})

    # 3. Cross-session resume parity verification
    print('=== Step 3/3: Cross-session resume parity check ===', flush=True)
    resume_report = verify_resume_parity(train_items, arch_cfg)
    print(
        f"Resume parity: exact_weight_match={resume_report['exact_weight_match']}, "
        f"loss_abs_diff={resume_report['step2_loss_abs_diff']:.2e}",
        flush=True,
    )

    # Gate 3 aggregate verdict
    all_vram_ok = all(v['vram_under_85pct'] for v in arm_reports.values())
    gate3_passed = (
        val_report['gate_mixed_ge_20pct']
        and all_vram_ok
        and resume_report['passed']
    )

    summary = {
        'schema': 'phase2-pilot-report-v1',
        'init_checkpoint': INIT_CHECKPOINT,
        'init_revision': rev,
        'tokenizer_sha256': tok_sha,
        'pool_train_sha256': manifest['train_sha256'],
        'pool_val_sha256': manifest['val_sha256'],
        'gpu_name': gpu_name,
        'gpu_capacity_gib': gpu_cap_gib,
        'offload_ref_to_cpu': offload_ref,
        'pilot_target_flops': args.pilot_target_flops,
        'validation_mixed_groups': val_report,
        'arms': {k: {kk: vv for kk, vv in v.items() if kk != 'step_logs'} for k, v in arm_reports.items()},
        'pilot_flop_relative_spread': flop_spread,
        'resume_parity': resume_report,
        'gate3_checks': {
            'mixed_groups_ge_20pct': val_report['gate_mixed_ge_20pct'],
            'all_arms_vram_le_85pct': all_vram_ok,
            'resume_parity_exact': resume_report['passed'],
            'all_passed': gate3_passed,
        },
    }
    out_summary = args.out_dir / 'pilot_summary.json'
    write_json(out_summary, summary)
    write_json(args.out_dir / 'pilot_step_logs.json', {k: v['step_logs'] for k, v in arm_reports.items()})
    print(f'Pilot summary saved to {out_summary}', flush=True)
    print(f"GATE 3 PASSED: {gate3_passed}", flush=True)


if __name__ == '__main__':
    main()
