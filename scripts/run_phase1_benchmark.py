"""Score the admitted Phase I primary corpus and summarize matched checkpoint results."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts.freeze_phase1_corpus import admit
from scripts.profile_benchmarks import date_utc, url_identity
from scripts.run_phase1_l4_session import CONTEXT, STRIDE, load_optional_corpus, write_json
from scripts.score_raw_nll import FOCAL_CHECKPOINTS, ROOT, TOKENIZER_CHECKPOINT, load_k2, score_documents
from scripts.summarize_phase1 import load_rows, summarize


def require_corpus(directory):
    corpus = load_optional_corpus(directory)
    if corpus is None:
        raise FileNotFoundError('The admitted primary corpus is still missing. Complete the source audit before scoring.')
    documents, manifest_sha = corpus
    manifest_bytes = (directory / 'manifest.json').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha:
        raise ValueError('Frozen corpus manifest changed during verification')
    manifest = json.loads(manifest_bytes)
    validation = (ROOT / 'evidence/wikipedia_origin_sample.json').read_bytes()
    if manifest.get('validation_sources_sha256') != hashlib.sha256(validation).hexdigest():
        raise ValueError('Frozen corpus was built with a different validation-source registry')
    reserved = {url_identity(row['dataset_url']) for row in json.loads(validation)['sample']
                if row['status'] == 'first_revision_timestamp_matches'}
    admitted, counts, _ = admit(documents, date_utc(manifest['cutoff']), reserved)
    if documents != admitted or counts != manifest['eligible_clusters']:
        raise ValueError('Frozen documents failed the publication, provenance or duplicate checks')
    return corpus


def load_score(path, metadata, documents):
    rows = load_rows(path)
    if len(rows) != len(documents):
        raise ValueError(f'Unexpected document count in {path}')
    for row, doc in zip(rows, documents):
        keys = ('id', 'domain', 'source_cluster', 'text_sha256')
        if any(row[key] != doc[key] for key in keys) or any(row[key] != value for key, value in metadata.items()):
            raise ValueError(f'Score file does not match the current corpus or procedure: {path}')
    return rows


def score_configuration(checkpoint, donor, directory, documents, metadata):
    path = directory / f'{checkpoint}__rope_{donor}.jsonl'
    if path.exists():
        print(f'Revalidating completed scores for {checkpoint} / {donor}', flush=True)
    else:
        partial = path.with_suffix('.jsonl.partial')
        if partial.exists():
            index = 1
            while partial.with_name(f'{partial.name}.{index}').exists():
                index += 1
            partial.rename(partial.with_name(f'{partial.name}.{index}'))
        print(f'Scoring {checkpoint} with RoPE from {donor}', flush=True)
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, revision, tokenizer_sha = load_k2(
            checkpoint, CONTEXT, rope_from=None if donor == checkpoint else donor,
        )
        if revision != metadata['revision'] or tokenizer_sha != metadata['tokenizer_sha256']:
            raise ValueError('Model or tokenizer failed the scoring contract')
        score_documents(model, tokenizer, documents, path, metadata=metadata)
        print(f'{checkpoint} / {donor} completed in {perf_counter() - started:.1f} s, '
              f'peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.3f} GiB', flush=True)
    return load_score(path, metadata, documents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--scope', choices=('focal', 'progression'), default='progression')
    args = parser.parse_args()
    documents, manifest_sha = require_corpus(args.frozen_dir)
    print(f'Admitted corpus verified: {len(documents)} documents, manifest {manifest_sha}', flush=True)
    if args.out_dir is None:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Scoring needs a native-BF16 CUDA runtime such as NVIDIA L4')

    sources = json.loads((ROOT / 'configs/sources.json').read_text())
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text())['checkpoints']
    first, second = FOCAL_CHECKPOINTS
    stages = sources['checkpoint_order'] if args.scope == 'progression' else FOCAL_CHECKPOINTS
    configurations = [(first, first), (second, second), (first, second), (second, first)]
    configurations.extend((name, name) for name in stages if name not in FOCAL_CHECKPOINTS)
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
        result = summarize(scores[left], scores[right], draws=10_000, seed=42)
        result['rope_from'] = {'before': left[1], 'after': right[1]}
        return result

    result = {
        'scope': args.scope, 'documents': len(documents), 'manifest_sha256': manifest_sha,
        'focal': {
            'native': compare((first, first), (second, second)),
            'fixed_mid_rope': compare((first, first), (second, first)),
            'fixed_rl_rope': compare((first, second), (second, second)),
        },
        'native_trajectory': [
            compare((stages[0], stages[0]), (stage, stage)) for stage in stages
        ],
    }
    summary = args.out_dir / f'summary_{args.scope}.json'
    if summary.exists():
        if json.loads(summary.read_text()) != result:
            raise ValueError(f'Existing summary does not match the validated scores: {summary}')
    else:
        temporary = summary.with_suffix('.tmp')
        temporary.unlink(missing_ok=True)
        write_json(temporary, result)
        temporary.replace(summary)
    print(f'Paired results saved to {summary}', flush=True)


if __name__ == '__main__':
    main()
