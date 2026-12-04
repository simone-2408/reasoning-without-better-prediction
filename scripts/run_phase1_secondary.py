"""Score the audited Phase I secondary corpus (arXiv CC0 + GitHub OSS code) and summarize paired results."""

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path

import torch

from scripts.profile_benchmarks import date_utc, normalized_hash
from scripts.run_phase1_benchmark import load_score, score_configuration
from scripts.run_phase1_l4_session import CONTEXT, STRIDE, write_json
from scripts.score_raw_nll import FOCAL_CHECKPOINTS, ROOT, TOKENIZER_CHECKPOINT, load_frozen_documents
from scripts.summarize_phase1 import summarize

KEY_CONFIGURATIONS = (
    ('pretrain_600000', 'pretrain_600000'),
    ('mid_2_47684', 'mid_2_47684'),
    ('mid_2_47684', 'rl_math1'),
    ('rl_math1', 'rl_math1'),
    ('rl_code1', 'rl_code1'),
    ('rl_code2', 'rl_code2'),
    ('rl_stem', 'rl_stem'),
    ('rl-mopd_249', 'rl-mopd_249'),
)


def require_secondary_corpus(directory):
    corpus_path, manifest_path = directory / 'documents.jsonl', directory / 'manifest.json'
    if not corpus_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f'Frozen secondary corpus missing in {directory}')
    documents, manifest_sha = load_frozen_documents(corpus_path, manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'phase1-corpus-v1' or manifest.get('corpus_tier') != 'secondary':
        raise ValueError(f"Unexpected secondary corpus manifest: {manifest.get('schema')} / {manifest.get('corpus_tier')}")
    cutoff = date_utc(manifest['cutoff'])
    counts = Counter()
    seen_clusters, seen_hashes = set(), set()
    for doc in documents:
        if doc.get('provenance_status') != 'verified':
            raise ValueError(f"Unverified document in frozen secondary corpus: {doc.get('id')}")
        if date_utc(doc['publication_date']) <= cutoff:
            raise ValueError(f"Secondary document not after cutoff: {doc['id']}")
        h = normalized_hash(doc['text'])
        if doc['source_cluster'] in seen_clusters or h in seen_hashes:
            raise ValueError(f"Duplicate cluster or text in secondary corpus: {doc['id']}")
        seen_clusters.add(doc['source_cluster'])
        seen_hashes.add(h)
        counts[doc['domain']] += 1
    if dict(counts) != manifest.get('eligible_clusters'):
        raise ValueError('Secondary corpus domain counts do not match manifest')
    return documents, manifest_sha, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--scope', choices=('key', 'progression'), default='key')
    args = parser.parse_args()

    documents, manifest_sha, manifest = require_secondary_corpus(args.frozen_dir)
    print(
        f"Secondary corpus verified: {len(documents)} documents across {manifest['eligible_clusters']}, "
        f'manifest {manifest_sha}',
        flush=True,
    )
    if args.out_dir is None:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Secondary scoring requires a native-BF16 CUDA runtime such as NVIDIA L4')

    sources = json.loads((ROOT / 'configs/sources.json').read_text())
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text())['checkpoints']
    if args.scope == 'key':
        configurations = list(KEY_CONFIGURATIONS)
    else:
        first, second = FOCAL_CHECKPOINTS
        configurations = [(first, first), (second, second), (first, second), (second, first)]
        configurations.extend((name, name) for name in sources['checkpoint_order'] if name not in FOCAL_CHECKPOINTS)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for checkpoint, donor in configurations:
        metadata = dict(
            checkpoint=checkpoint, revision=sources['checkpoints'][checkpoint], rope_from=donor,
            tokenizer_sha256=audit[TOKENIZER_CHECKPOINT]['file_sha256']['tokenizer.json'],
            manifest_sha256=manifest_sha, context=CONTEXT, stride=STRIDE, precision='bfloat16',
        )
        scores[checkpoint, donor] = score_configuration(checkpoint, donor, args.out_dir, documents, metadata)
        gc.collect()
        torch.cuda.empty_cache()

    def compare(left, right):
        res = summarize(scores[left], scores[right], draws=10_000, seed=42)
        res['rope_from'] = {'before': left[1], 'after': right[1]}
        return res

    contrasts = {
        'focal_native_rl_math1_vs_mid2': compare(('mid_2_47684', 'mid_2_47684'), ('rl_math1', 'rl_math1')),
        'focal_fixed_yarn_rl_math1_vs_mid2': compare(('mid_2_47684', 'rl_math1'), ('rl_math1', 'rl_math1')),
        'rl_code1_vs_rl_math1': compare(('rl_math1', 'rl_math1'), ('rl_code1', 'rl_code1')),
        'rl_code2_vs_mid2_yarn': compare(('mid_2_47684', 'rl_math1'), ('rl_code2', 'rl_code2')),
        'rl_stem_vs_mid2_yarn': compare(('mid_2_47684', 'rl_math1'), ('rl_stem', 'rl_stem')),
        'mopd_vs_mid2_yarn': compare(('mid_2_47684', 'rl_math1'), ('rl-mopd_249', 'rl-mopd_249')),
    }
    trajectory = [
        compare(('pretrain_600000', 'pretrain_600000'), (ckpt, donor))
        for ckpt, donor in configurations
    ]
    result = {
        'scope': args.scope,
        'documents': len(documents),
        'manifest_sha256': manifest_sha,
        'eligible_clusters': manifest['eligible_clusters'],
        'contrasts': contrasts,
        'trajectory_vs_pretrain': trajectory,
    }
    summary_path = args.out_dir / f'summary_secondary_{args.scope}.json'
    tmp = summary_path.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    write_json(tmp, result)
    tmp.replace(summary_path)
    print(f'Secondary results saved to {summary_path}', flush=True)


if __name__ == '__main__':
    main()
