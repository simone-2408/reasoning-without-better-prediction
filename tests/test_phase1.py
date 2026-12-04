import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch.nn.functional import cross_entropy

from scripts.adjudicate_phase1_corpus import (
    EFF_SKIP_TITLE, GV_REPUB_RE, clean_gv_paragraphs, extract_eff_prose, extract_gv_prose, to_utc_z,
)
from scripts.analyze_phase1_primary import bootstrap_interaction
from scripts.bind_wikipedia_revisions import align_passages, summarize_candidates
from scripts.build_phase1_reasoning_suite import FEW_SHOT_EXAMPLES, build_suite
from scripts.build_phase1_secondary_corpus import code_shingles, deduplicate_secondary
from scripts.check_wikipedia_creation_log import matching_events
from scripts.freeze_phase1_corpus import admit
from scripts.prepare_phase1_corpus import CUTOFF, NewsProse, readiness, resume_wikipedia
from scripts.profile_benchmarks import date_utc
from scripts.run_phase1_benchmark import load_score, require_corpus
from scripts.run_phase1_l4_session import final_integer, load_optional_corpus, pilot_problems
from scripts.run_phase1_reasoning import (
    build_prompt, evaluate_retention_mcq, extract_relaxed, extract_strict, pass_at_k,
    summarize_greedy, summarize_passk, truncate_completion, validate_suite,
)
from scripts.run_phase1_secondary import require_secondary_corpus
from scripts.score_raw_nll import (
    ROOT, crossed_rope_parameters, expected_rope_parameters, load_frozen_documents, scored_bytes, token_nll, windows,
)
from scripts.summarize_phase1 import summarize


class ToyCausalModel:
    def __init__(self):
        self.transition = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 5
        self.transition[0] = torch.tensor([2., 1., 0., -1.])

    def __call__(self, *, input_ids, use_cache):
        return SimpleNamespace(logits=self.transition[input_ids])


class CharacterTokenizer:
    def decode(self, ids, *, skip_special_tokens):
        return ''.join(chr(token) for token in ids)


def reviewed(doc_id, text, **overrides):
    row = {
        'id': doc_id, 'domain': 'wikipedia_english', 'source_cluster': doc_id,
        'source_url': f'https://example.org/{doc_id}', 'source_revision': 'rev-1',
        'publication_date': '2026-10-01T00:00:00Z',
        'publication_evidence': 'https://example.org/revision', 'license': 'CC-BY-SA-4.0',
        'license_evidence': 'https://example.org/license', 'attribution': 'Example contributor',
        'text': text, 'provenance_status': 'verified',
    }
    return {**row, **overrides}


class PhaseOneTests(unittest.TestCase):
    def test_cpu_intake_stops_on_source_error_and_resumes(self):
        candidates = [{'url': f'https://en.wikipedia.org/wiki/Page_{i}', 'date': '2026-10-13T00:00:00Z'} for i in range(3)]
        prior = {'cutoff': CUTOFF, 'sample': []}
        calls = []

        def lookup(row):
            calls.append(row['url'])
            record = {'dataset_url': row['url'], 'dataset_reported_date': row['date']}
            if len(calls) == 2:
                return {**record, 'status': 'lookup_error', 'http_status': 429}
            return {**record, 'status': 'revision_unavailable'}

        with TemporaryDirectory() as directory:
            work = Path(directory)
            first = resume_wikipedia(work, {'candidates': candidates}, prior, [], 3, lookup=lookup, pause=lambda _: None)
            self.assertEqual(first['requests_this_session'], 2)
            self.assertEqual(first['stop'], 'source_error')
            self.assertEqual(first['sample'][-1]['status'], 'not_queried')
            second = resume_wikipedia(work, {'candidates': candidates}, prior, [], 3, lookup=lookup, pause=lambda _: None)
            self.assertEqual(second['stop'], 'sample_screened')
            self.assertEqual(calls, [candidates[i]['url'] for i in (0, 1, 1, 2)])
            self.assertFalse(readiness(work / 'reviewed.jsonl', work / 'frozen_primary', set())['ready_for_04'])

    def test_news_prose_classifier_separates_media_cues(self):
        parser = NewsProse()
        parser.feed('<div class="wp-caption"><div>Used with permission</div></div>'
                    '<p>Originally published in the journal.</p><blockquote>Translation of a quote</blockquote>')
        parser.close()
        self.assertEqual(''.join(parser.pieces), 'Originally published in the journal.')

    def test_benchmark_preflight_and_resume_validate_inputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(FileNotFoundError):
                require_corpus(path)
            score = path / 'scores.jsonl'
            doc = {'id': 'w-1', 'domain': 'wikipedia_english', 'source_cluster': 'w-1', 'text_sha256': 'abc'}
            metadata = {'manifest_sha256': 'manifest-v1'}
            row = {**doc, **metadata, 'nll_sum': 1.0}
            score.write_text(json.dumps(row) + '\n')
            self.assertEqual(load_score(score, metadata, [doc]), [row])
            with self.assertRaisesRegex(ValueError, 'match the current corpus'):
                load_score(score, {'manifest_sha256': 'manifest-v2'}, [doc])

    def test_crossed_rope_copies_the_pinned_donor_configuration(self):
        sources = json.loads((ROOT / 'configs/sources.json').read_text())
        audit = json.loads((ROOT / 'evidence/source_audit.json').read_text())
        parameters = crossed_rope_parameters('mid_2_47684', 'rl_math1', sources, audit)
        expected = audit['checkpoints']['rl_math1']['config']['rope_parameters']
        self.assertEqual(parameters, expected)
        self.assertIsNot(parameters, expected)
        self.assertEqual(parameters['rope_type'], 'yarn')
        with self.assertRaisesRegex(ValueError, 'focal pair'):
            crossed_rope_parameters('mid_2_47684', 'pretrain_600000', sources, audit)
        mopd_expected = expected_rope_parameters(audit['checkpoints']['rl-mopd_249'], {'rope_theta': 1000000.0})
        self.assertEqual(mopd_expected['rope_theta'], 1000000.0)
        self.assertEqual(mopd_expected['rope_type'], 'yarn')

    def test_session_skips_only_a_completely_absent_frozen_corpus(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertIsNone(load_optional_corpus(path))
            (path / 'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                load_optional_corpus(path)

    def test_reasoning_pilot_is_fixed_and_requires_the_final_answer_format(self):
        problems = pilot_problems()
        self.assertEqual(problems, pilot_problems())
        self.assertEqual(len({problem['question'] for problem in problems}), 16)
        self.assertEqual(final_integer('FINAL: -47', 'direct'), -47)
        self.assertEqual(final_integer('Calculate first.\nFINAL: 47\n', 'brief_reasoning'), 47)
        self.assertIsNone(final_integer('Calculate first.\nFINAL: 47', 'direct'))
        self.assertIsNone(final_integer('FINAL: 47\nLater text', 'brief_reasoning'))
        self.assertIsNone(final_integer('FINAL: 47 or 48', 'direct'))

    def test_windows_cover_targets_once_and_keep_a_predecessor(self):
        for tokens in (0, 1, 2, 8, 9, 15, 16, 29):
            plan = list(windows(tokens, context=8, stride=4))
            self.assertEqual([i for w in plan for i in range(w.first_target, w.end)], list(range(1, tokens)))
            for window in plan:
                self.assertLess(window.start, window.first_target)
                self.assertLessEqual(window.end - window.start, 8)
        with self.assertRaises(ValueError):
            list(windows(10, context=4, stride=4))

    def test_sliding_nll_matches_independent_shift(self):
        ids = [0, 3, 1, 0, 2, 1, 3, 0, 1, 2, 3, 1, 0]
        model = ToyCausalModel()
        tokens = torch.tensor(ids)
        expected = cross_entropy(model.transition[tokens[:-1]], tokens[1:], reduction='sum').item()
        for context, stride in ((5, 2), (4, 1), (12, 8), (20, 10)):
            loss, count = token_nll(model, ids, context, stride, 'cpu')
            self.assertEqual(count, len(ids) - 1)
            self.assertAlmostEqual(loss, expected, places=5)

    def test_byte_coverage_requires_exact_prefix_suffix(self):
        tokenizer = CharacterTokenizer()
        self.assertEqual(scored_bytes(tokenizer, 'Aé🦋', list(map(ord, 'Aé🦋'))), 6)
        self.assertIsNone(scored_bytes(tokenizer, 'é', [ord('e'), ord('\u0301')]))
        self.assertIsNone(scored_bytes(tokenizer, 'A', [ord('A')]))

    def test_admission_checks_dates_provenance_and_duplicates(self):
        text = ' '.join(f'word{index}' for index in range(40))
        rows = [
            reviewed('a', text), reviewed('b', f'{text} Added ending.'),
            reviewed('c', f'  {text}  '),
            reviewed('d', 'Different', publication_date='2026-09-19T00:00:00Z'),
            {'id': 'e', 'domain': 'open_news', 'provenance_status': 'pending'},
            reviewed('f', 'Reserved validation text'),
        ]
        kept, counts, exclusions = admit(reversed(rows), date_utc('2026-09-19T00:00:00Z'), {'example.org/f?'})
        self.assertEqual([row['id'] for row in kept], ['a'])
        self.assertEqual(counts, {'wikipedia_english': 1})
        self.assertEqual(exclusions, {'near_duplicate': 1, 'same_source_or_text': 1,
                                      'not_after_cutoff': 1, 'provenance_pending': 1, 'validation_source': 1})

    def test_manifest_binds_exact_input_bytes(self):
        docs, _, _ = admit([reviewed('a', 'Verified example.')], date_utc('2026-09-19T00:00:00Z'))
        with TemporaryDirectory() as directory:
            corpus = Path(directory) / 'documents.jsonl'
            manifest = Path(directory) / 'manifest.json'
            raw = (json.dumps(docs[0]) + '\n').encode()
            corpus.write_bytes(raw)
            manifest.write_text(json.dumps({'schema': 'phase1-corpus-v1', 'n_documents': 1,
                                            'documents_sha256': hashlib.sha256(raw).hexdigest()}))
            self.assertEqual(load_frozen_documents(corpus, manifest)[0], docs)
            corpus.write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'Corpus bytes'):
                load_frozen_documents(corpus, manifest)

    def test_paired_domain_macro_and_token_weighted_effects(self):
        prose = {'id': 'doc-w', 'domain': 'wikipedia_english', 'source_cluster': 'w',
                 'text_sha256': 'shared-w', 'status': 'scored', 'scored_tokens': 10, 'scored_bytes': 25,
                 'nll_sum': 2.0, 'checkpoint': 'before', 'revision': 'before-revision',
                 'manifest_sha256': 'same', 'tokenizer_sha256': 'same', 'context': 1024,
                 'stride': 512, 'precision': 'bfloat16'}
        news = {**prose, 'id': 'doc-n', 'domain': 'open_news', 'source_cluster': 'n',
                'text_sha256': 'shared-n', 'scored_tokens': 1, 'scored_bytes': None}
        post = [{**row, 'checkpoint': 'after', 'revision': 'after-revision', 'nll_sum': value}
                for row, value in ((prose, 1.0), (news, 3.0))]
        result = summarize([prose, news], post, draws=20, seed=7)
        self.assertAlmostEqual(result['domain_balanced']['delta_log_ppl'], 0.45)
        self.assertAlmostEqual(result['domain_balanced']['delta_log_ppl_ci95'][0], 0.45)
        self.assertEqual(result['token_weighted']['delta_log_ppl'], 0.0)
        self.assertEqual(result['token_weighted']['aligned_documents'], 1)
        self.assertIsNone(result['domains']['open_news']['bpb_after_aligned'])
        with self.assertRaisesRegex(ValueError, 'different document IDs'):
            summarize([prose, news], post[:1], draws=20, seed=7)

    def test_wikipedia_creation_log_matching_and_strict_binding_screen(self):
        titles = {('Sample Page', '2026-10-14T00:00:00Z'): 'https://en.wikipedia.org/wiki/Sample_Page'}
        events = matching_events([{
            'title': 'Sample Page', 'timestamp': '2026-10-14T00:00:00Z', 'type': 'create', 'action': 'create',
            'pageid': 42, 'revid': 900, 'logid': 7,
            'comment': "Created page with 'He copied the notes into his diary.'",
        }], titles)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]['possible_reuse'])

        by_url = {
            'https://en.wikipedia.org/wiki/Clean_Page': {
                'dataset_url': 'https://en.wikipedia.org/wiki/Clean_Page',
                'timestamp': '2026-10-14T00:00:00Z', 'page_id': 1, 'revision_id': 101,
            },
            'https://en.wikipedia.org/wiki/Translated_Page': {
                'dataset_url': 'https://en.wikipedia.org/wiki/Translated_Page',
                'timestamp': '2026-10-14T00:00:00Z', 'page_id': 2, 'revision_id': 102,
            },
            'https://en.wikipedia.org/wiki/Attributed_Page': {
                'dataset_url': 'https://en.wikipedia.org/wiki/Attributed_Page',
                'timestamp': '2026-10-14T00:00:00Z', 'page_id': 3, 'revision_id': 103,
            },
        }
        files = [{'query': {'pages': [
            {'pageid': 1, 'ns': 0, 'title': 'Clean Page', 'revisions': [{
                'revid': 101, 'parentid': 0, 'timestamp': '2026-10-14T00:00:00Z', 'comment': 'New article',
                'slots': {'main': {'content': '{{Short description|Test subject}}\nClean Page is an original article written strictly after cutoff with several distinct words.'}},
            }]},
            {'pageid': 2, 'ns': 0, 'title': 'Translated Page', 'revisions': [{
                'revid': 102, 'parentid': 0, 'timestamp': '2026-10-14T00:00:00Z',
                'comment': 'Created by translating the page "[[:fr:Test]]"',
                'slots': {'main': {'content': 'Translated body text.'}},
            }]},
            {'pageid': 3, 'ns': 0, 'title': 'Attributed Page', 'revisions': [{
                'revid': 103, 'parentid': 0, 'timestamp': '2026-10-14T00:00:00Z', 'comment': '[[WP:AES|←]]',
                'slots': {'main': {'content': '{{Free-content attribution|title=Entry}} Body text.'}},
            }]},
        ]}}]
        corpus = {
            'https://en.wikipedia.org/wiki/Clean_Page': (
                'Clean Page\nTest subject\nClean Page is an original article written strictly after cutoff with several distinct words.'
            ),
            'https://en.wikipedia.org/wiki/Translated_Page': 'Translated Page\nTranslated body text.',
            'https://en.wikipedia.org/wiki/Attributed_Page': 'Attributed Page\nBody text.',
        }
        summary = {row['dataset_url']: row for row in summarize_candidates(by_url, files, corpus, set())}
        self.assertEqual(summary['https://en.wikipedia.org/wiki/Clean_Page']['status'], 'revision_bound')
        self.assertEqual(summary['https://en.wikipedia.org/wiki/Clean_Page']['five_gram_containment'], 1.0)
        self.assertEqual(summary['https://en.wikipedia.org/wiki/Translated_Page']['status'], 'reuse_or_redirect_cue')
        self.assertEqual(summary['https://en.wikipedia.org/wiki/Attributed_Page']['status'], 'reuse_or_redirect_cue')

    def test_adjudication_cleans_gv_and_screens_eff_rules(self):
        self.assertEqual(to_utc_z('2026-10-23T12:11:30+0200'), '2026-10-23T10:11:30Z')
        gv_html = (
            '<div class="wp-caption"><p>Photo caption. Used with permission.</p></div>'
            '<p>This post is part of Global Voices’ November 2026 Spotlight series.</p>'
            '<p>Shop photo. Photograph by Jane Doe. Used with permission.Actual body paragraph.</p>'
            '<p>Read more: Other story</p>'
        )
        cleaned = clean_gv_paragraphs(extract_gv_prose(gv_html))
        self.assertEqual(cleaned, ['Actual body paragraph.'])
        self.assertTrue(GV_REPUB_RE.search('Published as part of a content-sharing agreement.'))
        self.assertTrue(EFF_SKIP_TITLE.search('Fighting Data Grab | EFFector 38.19'))
        eff_html = '<div><aside>Donate now</aside><p>First paragraph.</p><p>Second paragraph.</p></div>'
        self.assertEqual(extract_eff_prose(eff_html), ['First paragraph.', 'Second paragraph.'])

    def test_crossed_rope_interaction_bootstrap(self):
        base = {'id': 'd1', 'domain': 'wikipedia_english', 'scored_tokens': 10}
        m_def = [{**base, 'nll_sum': 20.0}, {**base, 'id': 'd2', 'domain': 'open_news', 'nll_sum': 30.0}]
        m_yarn = [{**base, 'nll_sum': 18.0}, {**base, 'id': 'd2', 'domain': 'open_news', 'nll_sum': 28.0}]
        r_def = [{**base, 'nll_sum': 21.0}, {**base, 'id': 'd2', 'domain': 'open_news', 'nll_sum': 31.0}]
        r_yarn = [{**base, 'nll_sum': 18.0}, {**base, 'id': 'd2', 'domain': 'open_news', 'nll_sum': 28.0}]
        # (r_yarn - m_yarn) = 0; (r_def - m_def) = +1.0 per doc (+0.10/tok) -> interaction = -0.10
        res = bootstrap_interaction(m_def, m_yarn, r_def, r_yarn, draws=20, seed=7)
        self.assertAlmostEqual(res['domain_balanced']['interaction_delta_log_ppl'], -0.10)
        self.assertAlmostEqual(res['token_weighted']['interaction_delta_log_ppl'], -0.10)
        with self.assertRaisesRegex(ValueError, 'Mismatched document'):
            bootstrap_interaction(m_def, m_yarn, r_def[::-1], r_yarn, draws=5, seed=1)

    def test_secondary_dedup_and_manifest_validation(self):
        code_a = 'def compute(x, y):\n    total = x + y\n    for i in range(10):\n        total += i * x\n    return total\n'
        code_b = code_a + '# tiny trailing comment\n'
        self.assertGreater(len(code_shingles(code_a)), 20)
        docs = [
            reviewed('c1', code_a, domain='github_python', source_cluster='github:owner/r1', source_url='https://github.com/owner/r1/blob/a/x.py'),
            reviewed('c2', code_b, domain='github_python', source_cluster='github:owner/r2', source_url='https://github.com/owner/r2/blob/a/y.py'),
            reviewed('c3', 'Exact primary overlap text.', domain='arxiv_math', source_cluster='arxiv:2610.00001', source_url='https://arxiv.org/abs/2610.00001v1'),
        ]
        primary = [reviewed('p1', 'Exact primary overlap text.')]
        kept, counts, excl = deduplicate_secondary(docs, primary)
        self.assertEqual([d['id'] for d in kept], ['c1'])
        self.assertEqual(counts, {'github_python': 1})
        self.assertEqual(excl, {'near_duplicate': 1, 'exact_or_cluster_duplicate': 1})

        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = (json.dumps(kept[0]) + '\n').encode('utf-8')
            (root / 'documents.jsonl').write_bytes(payload)
            manifest = {
                'schema': 'phase1-corpus-v1', 'corpus_tier': 'secondary', 'cutoff': CUTOFF,
                'n_documents': 1, 'documents_sha256': hashlib.sha256(payload).hexdigest(),
                'eligible_clusters': {'github_python': 1},
            }
            (root / 'manifest.json').write_text(json.dumps(manifest))
            loaded, _, m = require_secondary_corpus(root)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(m['corpus_tier'], 'secondary')

            (root / 'manifest.json').write_text(json.dumps({**manifest, 'corpus_tier': 'primary'}))
            with self.assertRaisesRegex(ValueError, 'Unexpected secondary'):
                require_secondary_corpus(root)

    def test_reasoning_suite_determinism_and_evaluators(self):
        s1 = build_suite()
        s2 = build_suite()
        self.assertEqual(s1, s2)
        self.assertEqual(s1['counts'], {
            'calibration_val': 24, 'test_id': 60, 'test_ood': 60, 'passk_subset': 48, 'retention_mcq': 40,
        })
        self.assertTrue(set(s1['family_counts']['test_id']).isdisjoint(set(s1['family_counts']['test_ood'])))
        with TemporaryDirectory() as directory:
            suite_path = Path(directory) / 'suite.json'
            suite_path.write_text(json.dumps(s1))
            loaded, digest = validate_suite(suite_path)
            self.assertEqual(len(digest), 64)
            self.assertEqual(loaded['schema'], 'phase1-reasoning-suite-v1')

        # Prompt modes & stop truncation
        self.assertTrue(build_prompt('Compute 2+2.', 'raw_direct', FEW_SHOT_EXAMPLES).endswith('FINAL:'))
        self.assertTrue(build_prompt('Compute 2+2.', 'raw_cot', FEW_SHOT_EXAMPLES).endswith('Solution:'))
        self.assertIn('<ifm|think_faster>', build_prompt('Compute 2+2.', 'chat_think', FEW_SHOT_EXAMPLES))
        self.assertEqual(truncate_completion('\n 42\nQuestion: next', 'raw_direct'), (' 42', True))
        self.assertEqual(truncate_completion('Step 1.\nFINAL: -19\nQuestion: next', 'raw_cot'), ('Step 1.\nFINAL: -19', True))

        # Strict vs relaxed extraction across all modes
        self.assertEqual(extract_strict(' 42', 'raw_direct'), 42)
        self.assertEqual(extract_strict('FINAL: -1,250', 'raw_direct'), -1250)
        self.assertIsNone(extract_strict('The answer is 42.', 'raw_direct'))
        self.assertEqual(extract_strict('Compute 3*4=12.\nFINAL: 12', 'raw_cot'), 12)
        self.assertIsNone(extract_strict('Compute 3*4=12. Answer: 12', 'raw_cot'))
        self.assertEqual(extract_strict('scratch 99</ifm|think_faster>\nFINAL: 42', 'chat_think'), 42)
        self.assertEqual(extract_strict('scratch 99</ifm|think_faster>\n\\boxed{-7}', 'chat_think'), -7)
        self.assertEqual(extract_relaxed('scratch 99</ifm|think_faster>\nSo the final answer is **42**.'), 42)
        self.assertEqual(extract_relaxed('x = -15\nQuestion: fake 999'), -15)

        # Unbiased Pass@k exact values
        self.assertAlmostEqual(pass_at_k(16, 0, 1), 0.0)
        self.assertAlmostEqual(pass_at_k(16, 16, 1), 1.0)
        self.assertAlmostEqual(pass_at_k(16, 4, 1), 0.25)
        self.assertAlmostEqual(pass_at_k(16, 1, 16), 1.0)
        self.assertAlmostEqual(pass_at_k(10, 2, 2), 1.0 - (8 * 7) / (10 * 9))

        # Greedy and Pass@k summary aggregations
        greedy_summary = summarize_greedy([
            {'split': 'test_id', 'mode': 'raw_cot', 'difficulty': 'easy', 'family': 'linear_equation',
             'strict_parsed': 5, 'strict_correct': True, 'relaxed_correct': True, 'generated_tokens': 20, 'truncated': False},
            {'split': 'test_id', 'mode': 'raw_cot', 'difficulty': 'medium', 'family': 'linear_equation',
             'strict_parsed': None, 'strict_correct': False, 'relaxed_correct': True, 'generated_tokens': 384, 'truncated': True},
        ])
        g = greedy_summary['test_id__raw_cot']
        self.assertAlmostEqual(g['strict_accuracy'], 0.5)
        self.assertAlmostEqual(g['relaxed_accuracy'], 1.0)
        self.assertAlmostEqual(g['truncation_rate'], 0.5)

        passk_summary = summarize_passk([
            {'split': 'test_ood', 'mode': 'raw_cot', 'samples': [
                {'strict_correct': False, 'relaxed_correct': False, 'generated_tokens': 100, 'truncated': False},
                {'strict_correct': True, 'relaxed_correct': True, 'generated_tokens': 120, 'truncated': False},
                {'strict_correct': False, 'relaxed_correct': True, 'generated_tokens': 100, 'truncated': False},
                {'strict_correct': False, 'relaxed_correct': False, 'generated_tokens': 100, 'truncated': False},
            ]}
        ], ks=(1, 4, 16), budgets=(128, 256))
        pk = passk_summary['test_ood__raw_cot']
        self.assertAlmostEqual(pk['strict']['pass@1'], 0.25)
        self.assertAlmostEqual(pk['strict']['pass@4'], 1.0)
        self.assertNotIn('pass@16', pk['strict'])
        self.assertAlmostEqual(pk['strict']['fixed_token_budget_accuracy']['128'], 0.0)
        self.assertAlmostEqual(pk['strict']['fixed_token_budget_accuracy']['256'], 1.0)

        # Retention MCQ CPU smoke test with deterministic byte-level model preferring 'B'
        class ByteTok:
            def encode(self, text, add_special_tokens=False):
                return SimpleNamespace(ids=[ord(c) % 128 for c in text])

        class PreferBModel:
            def __call__(self, *, input_ids, use_cache):
                logits = torch.zeros((1, input_ids.shape[1], 128), dtype=torch.float32)
                logits[:, :, ord('B')] = 5.0
                return SimpleNamespace(logits=logits)

        mcq_res = evaluate_retention_mcq(
            PreferBModel(), ByteTok(),
            [{'id': 'ret_01', 'topic': 'science', 'question': 'Q?',
              'choices': {'A': 'aaa', 'B': 'BBB', 'C': 'ccc', 'D': 'ddd'}, 'answer': 'B'}],
            device='cpu',
        )
        self.assertEqual(mcq_res['accuracy_letter'], 1.0)
        self.assertEqual(mcq_res['accuracy_full_choice'], 1.0)


if __name__ == '__main__':
    unittest.main()
