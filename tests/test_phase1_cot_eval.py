from types import SimpleNamespace
import unittest

import torch

from scripts.phase2_flop_ledger import load_pretrain_arch_config
from scripts.run_phase1_cot_eval import (
    CLOSE_THINK_TAG,
    DEFAULT_CHECKPOINTS,
    OPEN_THINK_TAG,
    build_cot_prompt_text,
    build_reasoned_context_ids,
    compare_checkpoints_paired,
    evaluate_checkpoint_positions,
    parse_generated_thought,
    select_stratified_positions,
    summarize_checkpoint_eval,
    verify_checkpoint_provenance,
    verify_left_padding_parity,
)
from test_phase2 import ByteTestTokenizer, TinyCausalLM


class ByteDecodeSpecialTokenizer(ByteTestTokenizer):
    """Byte-level test tokenizer with single-ID native <ifm|think_faster> / </ifm|think_faster> tokens."""

    OPEN_ID = 128
    CLOSE_ID = 129

    def token_to_id(self, tok):
        if tok == OPEN_THINK_TAG:
            return self.OPEN_ID
        if tok == CLOSE_THINK_TAG:
            return self.CLOSE_ID
        if tok == '<|endoftext|>':
            return 0
        return None

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            if text.startswith(OPEN_THINK_TAG, i):
                ids.append(self.OPEN_ID)
                i += len(OPEN_THINK_TAG)
            elif text.startswith(CLOSE_THINK_TAG, i):
                ids.append(self.CLOSE_ID)
                i += len(CLOSE_THINK_TAG)
            else:
                ids.append(min(127, ord(text[i])))
                i += 1
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for idx in ids:
            if idx == self.OPEN_ID:
                if not skip_special_tokens:
                    out.append(OPEN_THINK_TAG)
            elif idx == self.CLOSE_ID:
                if not skip_special_tokens:
                    out.append(CLOSE_THINK_TAG)
            else:
                out.append(chr(max(10, min(126, idx))))
        return ''.join(out)


class MaskedCausalTestLM(torch.nn.Module):
    """Causal model honoring left-padding attention_mask & position_ids exactly."""

    def __init__(self, vocab_size=132, dim=16):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, dim)
        self.pos_emb = torch.nn.Embedding(512, dim)
        self.proj = torch.nn.Linear(dim, vocab_size)
        self.config = SimpleNamespace(eos_token_id=0, use_cache=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        bsz, seqlen = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seqlen), dtype=torch.long, device=input_ids.device)
        if position_ids is None:
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        emb = self.embed(input_ids) + self.pos_emb(position_ids.clamp_max(511))
        mask_f = attention_mask.to(emb.dtype).unsqueeze(-1)
        masked_emb = emb * mask_f
        denom = mask_f.cumsum(dim=1).clamp_min(1.0)
        h = torch.tanh(masked_emb.cumsum(dim=1) / denom)
        return SimpleNamespace(logits=self.proj(h))


class PhaseOneCoTEvalTests(unittest.TestCase):
    def test_provenance_and_fixed_yarn_verification(self):
        meta, tok_sha = verify_checkpoint_provenance(DEFAULT_CHECKPOINTS)
        self.assertEqual(len(meta), 4)
        self.assertEqual(meta['mid_2_47684']['native_rope_type'], 'default')
        self.assertEqual(meta['mid_2_47684']['eval_rope_from'], 'rl_math1')
        self.assertEqual(meta['rl_math1']['eval_rope_type'], 'yarn')
        self.assertEqual(meta['rl-mopd_249']['tokenizer_sha256'], tok_sha)
        # Reject checkpoint with mismatched tokenizer SHA
        with self.assertRaises(ValueError):
            verify_checkpoint_provenance(('pretrain_600000', 'rl_math1'))

    def test_stratified_selection_no_leakage_and_bpe_boundary(self):
        tok = ByteDecodeSpecialTokenizer()
        sentinel = 'FUTURE_SECRET_TOKEN_XYZ'
        docs = []
        for dom in ('wikipedia_english', 'arxiv_math'):
            for idx in range(3):
                body = f'Document {idx} in {dom} has clear space separated words and numbers like 42 and 128 here. ' * 2
                text = body + sentinel
                docs.append({
                    'id': f'{dom}_{idx}',
                    'domain': dom,
                    'source_cluster': f'cluster_{dom}_{idx}',
                    'text': text,
                    'text_sha256': f'sha_{dom}_{idx}',
                })
        quotas = {'wikipedia_english': 4, 'arxiv_math': 4}
        positions, sha1 = select_stratified_positions(
            docs, tok, quotas, seed=123, min_prefix_tokens=20, max_prefix_tokens=80,
        )
        positions2, sha2 = select_stratified_positions(
            docs, tok, quotas, seed=123, min_prefix_tokens=20, max_prefix_tokens=80,
        )
        self.assertEqual(sha1, sha2)
        self.assertEqual(len(positions), 8)
        self.assertEqual(len(positions2), 8)
        for p in positions:
            self.assertTrue(p['target_text'].strip())
            self.assertTrue(p['target_text'].startswith(' ') or p['prefix_text'].endswith(' '))
            prompt = build_cot_prompt_text(p['prefix_text'])
            self.assertTrue(prompt.endswith(OPEN_THINK_TAG))
            # Never expose future sentinel beyond target position
            if p['token_index'] < len(docs[0]['text']) - len(sentinel):
                self.assertNotIn(sentinel, prompt)

        # BPE suffix alignment for leading-space word vs space-preceded number
        p_ids = tok.encode(build_cot_prompt_text('value = '), add_special_tokens=False).ids
        b_ids = tok.encode('think', add_special_tokens=False).ids
        ctx_word = tok.decode(build_reasoned_context_ids(p_ids, b_ids, ' Moon', tok))
        ctx_num = tok.decode(build_reasoned_context_ids(p_ids, b_ids, '14', tok))
        self.assertTrue(ctx_word.endswith(CLOSE_THINK_TAG))
        self.assertTrue(ctx_num.endswith(f'{CLOSE_THINK_TAG} '))

        # Causal budget truncation (64 vs 128)
        long_gen = tok.encode('a' * 80 + CLOSE_THINK_TAG + 'extra', add_special_tokens=False).ids
        p64 = parse_generated_thought(long_gen, 64, tok, [0], tok.CLOSE_ID)
        p128 = parse_generated_thought(long_gen, 128, tok, [0], tok.CLOSE_ID)
        self.assertFalse(p64['closed_think'])
        self.assertEqual(p64['thought_tokens'], 64)
        self.assertTrue(p128['closed_think'])
        self.assertEqual(p128['thought_tokens'], 80)

    def test_left_padding_parity_and_end_to_end_cpu_eval(self):
        tok = ByteDecodeSpecialTokenizer()
        cfg = load_pretrain_arch_config()
        torch.manual_seed(7)
        m_before = MaskedCausalTestLM()
        torch.manual_seed(8)
        m_after = MaskedCausalTestLM()

        docs = []
        for dom in ('wikipedia_english', 'arxiv_math'):
            for idx in range(3):
                text = f'Sample text {idx} in {dom} discussing equations 12 + 34 = 46 and science topics cleanly. ' * 2
                docs.append({
                    'id': f'{dom}_{idx}',
                    'domain': dom,
                    'source_cluster': f'cl_{dom}_{idx}',
                    'text': text,
                    'text_sha256': f'h_{dom}_{idx}',
                })
        positions, _ = select_stratified_positions(
            docs, tok, {'wikipedia_english': 3, 'arxiv_math': 3},
            seed=77, min_prefix_tokens=20, max_prefix_tokens=60,
        )
        prompt_lists = [tok.encode(build_cot_prompt_text(p['prefix_text']), add_special_tokens=False).ids for p in positions]
        parity = verify_left_padding_parity(
            m_before, prompt_lists[:4], [p['target_id'] for p in positions[:4]], 0, device='cpu', use_autocast=False,
        )
        self.assertTrue(parity['passed'])
        self.assertLess(parity['max_abs_logprob_diff'], 1e-5)

        def fake_gen(model, tokenizer, p_lists, max_new, inf_seed):
            gens = []
            for i in range(len(p_lists)):
                # Alternate short closed thought (<=64) and longer thought (>64)
                txt = (f'step {inf_seed} ' * 3 if i % 2 == 0 else f'reason {inf_seed} ' * 10) + CLOSE_THINK_TAG
                gens.append(tokenizer.encode(txt, add_special_tokens=False).ids[:max_new])
            return gens, [0], tokenizer.CLOSE_ID

        seeds = (101, 102, 103)
        res_b = evaluate_checkpoint_positions(
            m_before, tok, positions, cfg, inference_seeds=seeds, device='cpu', thought_generator=fake_gen,
        )
        res_a = evaluate_checkpoint_positions(
            m_after, tok, positions, cfg, inference_seeds=seeds, device='cpu', thought_generator=fake_gen,
        )
        sum_b = summarize_checkpoint_eval(res_b['rows'], seeds, draws=200)
        self.assertEqual(sum_b['overall']['n_positions'], 6)
        self.assertGreater(sum_b['overall']['cot_64']['flop_multiplier_vs_no_cot'], 1.0)
        self.assertGreater(sum_b['overall']['cot_128']['mean_flops'], sum_b['overall']['cot_64']['mean_flops'])
        self.assertIn('sd_across_inference_seeds', sum_b['overall']['cot_64']['nll'])
        self.assertIn('arxiv_math', sum_b['per_domain'])

        contrasts = compare_checkpoints_paired(res_b['rows'], res_a['rows'], seeds, draws=200)
        self.assertIn('did_cot_128', contrasts['overall'])
        self.assertIn('arxiv_math', contrasts['per_domain'])


if __name__ == '__main__':
    unittest.main()
