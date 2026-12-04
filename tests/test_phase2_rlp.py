import random
from types import SimpleNamespace
import unittest

import torch

from scripts.build_phase2_data import build_phase2_pool
from scripts.phase2_flop_ledger import FlopLedger, load_pretrain_arch_config
from scripts.phase2_rlp import (
    build_rlp_reasoned_context_ids,
    build_rlp_thought_prompt,
    compute_rlp_advantages,
    rlp_thought_policy_loss,
    run_rlp_arm,
    select_rlp_split,
    sync_ema_model_from_fp32,
    truncate_rlp_thought,
    update_ema_fp32_state,
)
from test_phase2 import ByteTestTokenizer, TinyCausalLM


class ByteDecodeTokenizer(ByteTestTokenizer):
    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(max(32, min(126, i))) for i in ids)


class TinyContextCausalLM(TinyCausalLM):
    """Causal model whose last-token logits depend on all preceding tokens (causal mean pooling)."""

    def forward(self, input_ids, use_cache=False):
        emb = self.embed(input_ids)
        steps = torch.arange(1, input_ids.shape[1] + 1, device=input_ids.device, dtype=emb.dtype).view(1, -1, 1)
        h = torch.tanh(emb.cumsum(dim=1) / steps)
        return SimpleNamespace(logits=self.proj(h))


class PhaseTwoRLPTests(unittest.TestCase):
    def test_rlp_split_prompt_and_thought_truncation(self):
        tok = ByteDecodeTokenizer()
        doc = 'Question: Compute 12 * 3.\nSolution: Multiply 12 by 3 to get 36.\nFINAL: 36\n'
        rng = random.Random(42)
        p_ids, t_id, p_txt, t_txt = select_rlp_split(doc, tok, rng)
        self.assertIn('Solution:', p_txt)
        self.assertEqual(len(t_txt), 1)
        self.assertTrue(t_txt.strip())  # never picks pure whitespace when content boundaries exist
        self.assertGreater(len(p_ids), 10)
        prompt = build_rlp_thought_prompt(p_txt)
        self.assertTrue(prompt.endswith('<think>'))

        # Verify exact BPE boundary suffix alignment for word-start (" both") vs number-start ("24")
        p_prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        b_ids = tok.encode('ok', add_special_tokens=False).ids
        ctx_word = tok.decode(build_rlp_reasoned_context_ids(p_prompt_ids, b_ids, ' both', tok))
        ctx_num = tok.decode(build_rlp_reasoned_context_ids(p_prompt_ids, b_ids, '24', tok))
        self.assertTrue(ctx_word.endswith('</think>'))
        self.assertTrue(ctx_num.endswith('</think> '))

        self.assertEqual(truncate_rlp_thought('Think step.</think> Extra'), ('Think step.', True))
        self.assertEqual(truncate_rlp_thought('Think step.\nQuestion: next'), ('Think step.', False))
        self.assertEqual(truncate_rlp_thought('Think step.\nPrefix: next'), ('Think step.', False))
        self.assertEqual(truncate_rlp_thought('Unclosed thought'), ('Unclosed thought', False))

    def test_eq7_unbiased_advantages_and_fp32_ema_update(self):
        adv_zero, has_var, std = compute_rlp_advantages([-0.5, -0.5, -0.5, -0.5])
        self.assertFalse(has_var)
        self.assertEqual(std, 0.0)
        self.assertEqual(adv_zero, [0.0, 0.0, 0.0, 0.0])

        # Exact Eq. 7: G=4, r=[-0.8, -0.6, -0.35, -0.10] from Appendix 10 of arXiv:2510.01265
        adv, has_var, std = compute_rlp_advantages([-0.80, -0.60, -0.35, -0.10])
        self.assertTrue(has_var)
        self.assertGreater(std, 0.0)
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        for got, exp in zip(adv, [-0.4500, -0.18333333, 0.1500, 0.48333333]):
            self.assertAlmostEqual(got, exp, places=5)

        # Exact FP32 EMA update even when delta is tiny (where BF16 would stall)
        torch.manual_seed(0)
        model = TinyCausalLM()
        ema_fp32 = {k: v.detach().clone().float() for k, v in model.named_parameters()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        update_ema_fp32_state(ema_fp32, model, tau=0.999)
        for k, p in model.named_parameters():
            diff = (p.detach() - ema_fp32[k]).abs().mean().item()
            self.assertAlmostEqual(diff, 0.999, places=4)

        ema_copy = TinyCausalLM()
        sync_ema_model_from_fp32(ema_copy, ema_fp32, dtype=torch.float32)
        for k, p in ema_copy.named_parameters():
            self.assertTrue(torch.allclose(p, ema_fp32[k]))

    def test_rlp_flop_ledger_and_m5_vs_m6_cpu_isolation(self):
        cfg = load_pretrain_arch_config()
        led = FlopLedger(arm='M5', seed=42)
        led.add_batched_rollout(cfg, 100, 32, [20, 32], elapsed_s=1.0)
        led.add_ema_forward(cfg, [80], logits_positions=1, elapsed_s=0.1)
        led.add_reasoned_pred_forward(cfg, [110, 122], logits_positions=1, elapsed_s=0.2)
        led.add_train_step(cfg, [120, 132], 52, elapsed_s=0.5)
        self.assertGreater(led.ema_forward_flops, 0)
        self.assertGreater(led.reasoned_pred_flops, 0)
        self.assertEqual(FlopLedger.from_dict(led.to_dict()).total_model_flops, led.total_model_flops)

        pool = build_phase2_pool(train_per_family=2, val_per_family=1)['train']
        tok = ByteDecodeTokenizer()

        def fake_thoughts(model, tokenizer, prompt, g, seed):
            p_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            thoughts = []
            for i in range(g):
                body = f'thought option {i} step {seed % 7}'
                b_ids = tokenizer.encode(body, add_special_tokens=False).ids
                thoughts.append({
                    'thought_body': body,
                    'body_ids': b_ids,
                    'pg_ids': b_ids + tokenizer.encode('</think>', add_special_tokens=False).ids,
                    'closed_think': True,
                    'generated_tokens': len(b_ids) + 8,
                    'generation_rounds': len(b_ids) + 8,
                })
            return p_ids, thoughts

        # Guard: M5 forbids include_ntp_loss=True, M6 requires include_ntp_loss=True
        with self.assertRaises(ValueError):
            run_rlp_arm(TinyCausalLM(), tok, pool, target_flops=1e18, seed=1, arm='M5', include_ntp_loss=True, device='cpu')
        with self.assertRaises(ValueError):
            run_rlp_arm(TinyCausalLM(), tok, pool, target_flops=1e18, seed=1, arm='M6', include_ntp_loss=False, device='cpu')

        # M5 pure-RL run on CPU (causal context model, 2-prompt batch accumulation -> 2 updates)
        torch.manual_seed(42)
        m5 = TinyContextCausalLM()
        led5, _, _, logs5, stats5 = run_rlp_arm(
            m5, tok, pool, target_flops=1e18, seed=42, lr=1e-3,
            arm='M5', include_ntp_loss=False, group_size=4, prompts_per_step=2,
            arch_cfg=cfg, device='cpu', offload_ema=False, max_prompts=4,
            thought_generator=fake_thoughts,
        )
        self.assertEqual(led5.gold_answer_bytes, 0)
        self.assertGreater(led5.ema_forward_flops, 0)
        self.assertGreater(led5.reasoned_pred_flops, 0)
        self.assertEqual(stats5['updates_done'], 2)
        self.assertIn('mean_s_pred', stats5)
        self.assertIn('last3_mean_thought_tokens', stats5)
        self.assertTrue(all(r['ntp_loss'] == 0.0 for r in logs5))

        # M6 RLP + supervised NTP run on CPU
        torch.manual_seed(42)
        m6 = TinyContextCausalLM()
        led6, _, _, logs6, stats6 = run_rlp_arm(
            m6, tok, pool, target_flops=1e18, seed=42, lr=1e-3,
            arm='M6', include_ntp_loss=True, group_size=4, prompts_per_step=2,
            arch_cfg=cfg, device='cpu', offload_ema=False, max_prompts=4,
            thought_generator=fake_thoughts,
        )
        self.assertGreater(led6.gold_answer_bytes, 0)
        self.assertEqual(stats6['updates_done'], 2)
        self.assertTrue(all(r['ntp_loss'] > 0.0 for r in logs6))
        self.assertGreater(led6.train_tokens_supervised, led5.train_tokens_supervised)

        # Pure-RL loss helper sanity
        lp = torch.tensor([-1.0, -2.0], requires_grad=True)
        loss = rlp_thought_policy_loss([lp], [0.5])
        loss.backward()
        self.assertTrue(torch.allclose(lp.grad, torch.tensor([-0.25, -0.25])))


if __name__ == '__main__':
    unittest.main()
