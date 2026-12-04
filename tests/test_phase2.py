import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from scripts.build_phase2_data import build_phase2_pool, load_phase1_forbidden_questions
from scripts.phase2_flop_ledger import (
    FlopLedger,
    causal_attn_fwd_flops,
    forward_pass_flops,
    kv_decode_flops,
    linear_fwd_flops_per_token,
    load_pretrain_arch_config,
    relative_flop_spread,
    train_pass_flops,
)
from scripts.phase2_trainer import (
    capture_rng_state,
    compute_grpo_advantages,
    grpo_token_loss,
    load_training_checkpoint,
    make_optimizer,
    restore_rng_state,
    run_grpo_arm,
    run_supervised_arm,
    save_training_checkpoint,
    sequence_token_logprobs,
    verify_phase2_pool,
)
from scripts.phase2_verifier import score_raw_completion, verify_rlvr_response
from scripts.run_phase2_experiment import holm_adjust, paired_bootstrap_pvalue, realized_compute
from scripts.score_raw_nll import ROOT


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=128, dim=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, vocab_size)
        self.config = SimpleNamespace(use_cache=False, eos_token_id=1)

    def forward(self, input_ids, use_cache=False):
        h = torch.tanh(self.embed(input_ids))
        return SimpleNamespace(logits=self.proj(h))


class ByteTestTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[max(2, ord(c) % 126) for c in text])

    def token_to_id(self, tok):
        return 1 if tok == '<|endoftext|>' else None


class PhaseTwoTests(unittest.TestCase):
    def test_verifier_positive_and_adversarial_cases(self):
        # Positive cases
        self.assertEqual(verify_rlvr_response('Step 1.\nFINAL: 42', 42)['reward'], 1.0)
        self.assertEqual(verify_rlvr_response('Compute.\nFINAL: -1,250  ', -1250)['reward'], 1.0)
        self.assertEqual(verify_rlvr_response('FINAL: 0', 0)['reward'], 1.0)
        self.assertEqual(verify_rlvr_response('Wrong.\nFINAL: 41', 42)['reward'], 0.0)
        self.assertTrue(verify_rlvr_response('Wrong.\nFINAL: 41', 42)['parse_valid'])
        self.assertEqual(score_raw_completion('Work.\nFINAL: 42\nQuestion: next', 42)['reward'], 1.0)

        # Adversarial reward-hacking rejections
        for bad, expected_reason in (
            ('', 'empty'),
            ('The answer is 42.', 'missing_final'),
            ('FINAL: 1\nFINAL: 42', 'multiple_final_lines'),
            ('FINAL: 42\nFINAL: 99', 'multiple_final_lines'),
            ('Question: 2+2?\nFINAL: 42', 'question_before_final'),
            ('Step 1.\nFINAL: 42 or 43', 'malformed_or_trailing_text'),
            ('Step 1.\nFINAL: 42\nExtra trailing line', 'malformed_or_trailing_text'),
            ('Step 1.\nFINAL: 42.0', 'malformed_or_trailing_text'),
            ('Step 1.\nFINAL: NaN', 'malformed_or_trailing_text'),
        ):
            res = verify_rlvr_response(bad, 42)
            self.assertEqual(res['reward'], 0.0, msg=f'Should reject adversarial input: {bad!r}')
            self.assertFalse(res['parse_valid'], msg=f'Should mark parse_valid=False: {bad!r}')
            self.assertEqual(res['reason'], expected_reason)

    def test_phase2_pool_disjoint_balanced_and_manifest_bound(self):
        pool = build_phase2_pool(train_per_family=6, val_per_family=4)
        forbidden, _ = load_phase1_forbidden_questions()
        train_qs = [x['question'] for x in pool['train']]
        val_qs = [x['question'] for x in pool['val']]
        self.assertEqual(len(train_qs), 18)
        self.assertEqual(len(val_qs), 12)
        self.assertEqual(len(set(train_qs + val_qs)), 30)
        self.assertTrue(set(train_qs + val_qs).isdisjoint(forbidden))
        # Interleaved prefixes are family-balanced
        self.assertEqual(len({x['family'] for x in pool['train'][:3]}), 3)
        # Verify committed manifest matches local frozen artifacts if present
        data_dir = ROOT / 'artifacts/phase2'
        if (data_dir / 'train.jsonl').is_file():
            tr, va, man = verify_phase2_pool(data_dir)
            self.assertEqual(len(tr), 3000)
            self.assertEqual(len(va), 60)
            self.assertEqual(man['schema'], 'phase2-math-pool-v1')

    def test_flop_ledger_analytical_formulas_and_serialization(self):
        cfg = load_pretrain_arch_config()
        lin = linear_fwd_flops_per_token(cfg)
        self.assertEqual(lin, 1_959_002_112)
        self.assertGreater(causal_attn_fwd_flops(cfg, 128), 0)
        self.assertEqual(train_pass_flops(cfg, 64, grad_checkpointing=True), 4 * forward_pass_flops(cfg, 64))
        self.assertEqual(train_pass_flops(cfg, 64, grad_checkpointing=False), 3 * forward_pass_flops(cfg, 64))
        self.assertGreater(kv_decode_flops(cfg, 100, 50), 50 * lin)

        led = FlopLedger(arm='M2', seed=1, grad_checkpointing=True)
        led.add_batched_rollout(cfg, 100, 61, [50, 60], elapsed_s=1.0)
        self.assertEqual(led.rollout_prefill_flops, 2 * forward_pass_flops(cfg, 100, logits_positions=1))
        self.assertEqual(led.rollout_decode_flops, 2 * kv_decode_flops(cfg, 100, 60))
        self.assertEqual(led.rollout_decode_inactive_positions, 10)
        self.assertEqual(led.generated_tokens, 110)
        led.add_ref_forward(cfg, [150, 160], elapsed_s=0.5)
        led.add_train_step(cfg, [150, 160], 110, elapsed_s=2.0)
        d = led.to_dict()
        reloaded = FlopLedger.from_dict(d)
        self.assertEqual(reloaded.total_model_flops, led.total_model_flops)
        self.assertAlmostEqual(relative_flop_spread([led, reloaded]), 0.0)
        self.assertTrue(realized_compute({'M1': d, 'M2': d})['flop_parity_le_5pct'])
        self.assertFalse(realized_compute({'M1': d, 'M2': {
            'total_model_flops': 2 * led.total_model_flops,
        }})['flop_parity_le_5pct'])

        one_round = FlopLedger(arm='M2', seed=1)
        one_round.add_batched_rollout(cfg, 100, 1, [0, 0])
        self.assertEqual(one_round.rollout_decode_flops, 0)
        self.assertEqual(one_round.rollout_prefill_flops, led.rollout_prefill_flops)

    def test_grpo_smoke_counts_actual_updates_and_all_rollouts(self):
        torch.manual_seed(7)
        policy = TinyCausalLM()
        ref = TinyCausalLM()
        ref.load_state_dict(policy.state_dict())
        items = [{'id': 'probe', 'question': 'What is the result?', 'expected': 42}]
        success = {'response': 'FINAL: 42', 'generated_tokens': 9, 'generation_rounds': 10}
        failure = {**success, 'response': 'FINAL: 41'}
        with patch('scripts.phase2_trainer.generate_one', side_effect=[
            [failure, failure], [success, failure], [failure, failure], [success, failure],
        ]) as generate:
            ledger, _, _, logs, stats = run_grpo_arm(
                'M2', policy, ref, ByteTestTokenizer(), items, target_flops=1e18, seed=7, device='cpu',
                group_size=2, max_steps=8, max_optimizer_steps=2,
            )
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(stats['mixed_groups'], 2)
        self.assertEqual(ledger.optimizer_steps, 2)
        self.assertEqual([entry['mixed'] for entry in logs], [False, True, False, True])

    def test_grpo_advantages_and_token_loss_math(self):
        adv_zero, mixed_zero = compute_grpo_advantages([0.0, 0.0, 0.0, 0.0])
        self.assertFalse(mixed_zero)
        self.assertEqual(adv_zero, [0.0, 0.0, 0.0, 0.0])
        adv_all, mixed_all = compute_grpo_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(mixed_all)
        adv_mix, mixed = compute_grpo_advantages([1.0, 0.0, 1.0, 0.0])
        self.assertTrue(mixed)
        self.assertAlmostEqual(sum(adv_mix), 0.0, places=6)
        self.assertAlmostEqual(adv_mix[0], 1.0, places=6)
        self.assertAlmostEqual(adv_mix[1], -1.0, places=6)

        torch.manual_seed(0)
        policy = TinyCausalLM()
        ref = TinyCausalLM()
        ref.load_state_dict(policy.state_dict())
        seq1 = torch.tensor([[5, 10, 11, 12, 13]])
        seq2 = torch.tensor([[5, 10, 20, 21, 22]])
        lp1 = sequence_token_logprobs(policy, seq1, 2, use_autocast=False, device_type='cpu')
        lp2 = sequence_token_logprobs(policy, seq2, 2, use_autocast=False, device_type='cpu')
        rlp1 = sequence_token_logprobs(ref, seq1, 2, use_autocast=False, device_type='cpu').detach()
        rlp2 = sequence_token_logprobs(ref, seq2, 2, use_autocast=False, device_type='cpu').detach()
        loss, mean_kl = grpo_token_loss([lp1, lp2], [rlp1, rlp2], [1.0, -1.0], kl_beta=0.04)
        self.assertAlmostEqual(mean_kl, 0.0, places=6)
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in policy.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_supervised_m1_m4_and_exact_cpu_resume_parity(self):
        pool = build_phase2_pool(train_per_family=4, val_per_family=2)['train']
        tok = ByteTestTokenizer()
        arch_cfg = load_pretrain_arch_config()

        # M1 and M4 run cleanly on CPU and stop at FLOP target
        torch.manual_seed(7)
        m1 = TinyCausalLM()
        led1, _, _, logs1 = run_supervised_arm(
            'M1', m1, tok, pool, target_flops=1e18, seed=7, lr=1e-3, grad_accum=2,
            arch_cfg=arch_cfg, device='cpu', max_steps=2,
        )
        self.assertEqual(led1.optimizer_steps, 2)
        self.assertEqual(led1.padding_tokens, 0)
        self.assertGreater(led1.gold_answer_bytes, 0)

        torch.manual_seed(7)
        m4 = TinyCausalLM()
        led4, _, _, _ = run_supervised_arm(
            'M4', m4, tok, pool, target_flops=1e18, seed=7, lr=1e-3, grad_accum=2,
            arch_cfg=arch_cfg, device='cpu', max_steps=2,
        )
        self.assertEqual(led4.optimizer_steps, 2)
        self.assertLess(led4.train_tokens_supervised, led4.train_tokens_total)

        # Exact CPU checkpoint save -> reload -> step 2 parity
        with TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / 'ckpt'
            torch.manual_seed(7)
            mb = TinyCausalLM()
            led_b, opt_b, cur_b, _ = run_supervised_arm(
                'M1', mb, tok, pool, target_flops=1e18, seed=7, lr=1e-3, grad_accum=2,
                arch_cfg=arch_cfg, device='cpu', max_steps=1,
            )
            save_training_checkpoint(ckpt_dir, mb, opt_b, led_b, cur_b, capture_rng_state())

            mc = TinyCausalLM()
            opt_c = torch.optim.AdamW(mc.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
            led_c, cur_c, rng_c, _ = load_training_checkpoint(ckpt_dir, mc, opt_c, device='cpu')
            restore_rng_state(rng_c)
            _, _, _, logs_c = run_supervised_arm(
                'M1', mc, tok, pool, target_flops=1e18, seed=7, lr=1e-3, grad_accum=2,
                arch_cfg=arch_cfg, device='cpu', ledger=led_c, optimizer=opt_c,
                start_cursor=cur_c, max_steps=1,
            )
            self.assertAlmostEqual(logs1[1]['loss'], logs_c[0]['loss'], places=6)
            for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), mc.state_dict().items()):
                self.assertEqual(k1, k2)
                self.assertTrue(torch.allclose(v1, v2, atol=1e-6))

    def test_holm_bonferroni_bootstrap_pvalue_and_optimizer_helper(self):
        adj = holm_adjust({'H1': 0.01, 'H2': 0.04})
        self.assertAlmostEqual(adj['H1'], 0.02)
        self.assertAlmostEqual(adj['H2'], 0.04)
        adj3 = holm_adjust({'a': 0.01, 'b': 0.02, 'c': 0.03})
        self.assertAlmostEqual(adj3['a'], 0.03)
        self.assertAlmostEqual(adj3['b'], 0.04)
        self.assertAlmostEqual(adj3['c'], 0.04)

        base = {'domain': 'wikipedia_english', 'text_sha256': 'h', 'status': 'scored',
                'scored_tokens': 10, 'scored_bytes': 20, 'manifest_sha256': 'm',
                'tokenizer_sha256': 't', 'context': 1024, 'stride': 512, 'precision': 'bfloat16'}
        before = [{**base, 'id': f'd{i}', 'source_cluster': f'c{i}', 'checkpoint': 'M0', 'revision': 'r', 'nll_sum': 20.0} for i in range(10)]
        after_same = [{**r, 'checkpoint': 'M2', 'nll_sum': 20.0} for r in before]
        after_better = [{**r, 'checkpoint': 'M2', 'nll_sum': 18.0} for r in before]
        self.assertAlmostEqual(paired_bootstrap_pvalue(before, after_same, draws=200, seed=42), 1.0)
        self.assertLess(paired_bootstrap_pvalue(before, after_better, draws=200, seed=42), 0.02)

        opt = make_optimizer(TinyCausalLM(), lr=5e-6, device='cpu')
        self.assertIsInstance(opt, torch.optim.AdamW)


if __name__ == '__main__':
    unittest.main()
