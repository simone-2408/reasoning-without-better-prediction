"""Summarize paired K2 likelihood results with a stratified cluster bootstrap."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

PROTOCOL_FIELDS = ('manifest_sha256', 'tokenizer_sha256', 'context', 'stride', 'precision')
PAIR_FIELDS = ('domain', 'source_cluster', 'text_sha256', 'status', 'scored_tokens', 'scored_bytes')


def load_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(rows):
    by_id = {row['id']: row for row in rows}
    if not by_id or len(by_id) != len(rows):
        raise ValueError('Scored results must contain unique document IDs')
    return by_id


def paired_clusters(before, after):
    before_ids, after_ids = indexed(before), indexed(after)
    if before_ids.keys() != after_ids.keys():
        raise ValueError('Result files score different document IDs')
    protocol = {tuple(row[key] for key in PROTOCOL_FIELDS) for row in before + after}
    if len(protocol) != 1:
        raise ValueError('Result files mix manifests, tokenizers or scoring protocols')
    for results in (before, after):
        if len({(row['checkpoint'], row['revision']) for row in results}) != 1:
            raise ValueError('Each result file must contain one checkpoint revision')
    clusters = defaultdict(dict)
    for doc_id in sorted(before_ids):
        left, right = before_ids[doc_id], after_ids[doc_id]
        if any(left[key] != right[key] for key in PAIR_FIELDS):
            raise ValueError(f'Paired scoring metadata differ for {doc_id}')
        if left['status'] == 'too_short' and left['scored_tokens'] == 0:
            continue
        tokens, byte_count = left['scored_tokens'], left['scored_bytes']
        if left['status'] != 'scored' or not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f'Invalid scoring status or token count for {doc_id}')
        if byte_count is not None and (not isinstance(byte_count, int) or byte_count < 1):
            raise ValueError(f'Invalid aligned byte count for {doc_id}')
        a, b = left['nll_sum'], right['nll_sum']
        if not (math.isfinite(a) and math.isfinite(b) and a >= 0 and b >= 0):
            raise ValueError(f'Invalid NLL for {doc_id}')
        cluster = clusters[left['domain']].setdefault(left['source_cluster'], [0, 0, 0, 0, 0, 0, 0, 0])
        increment = (a, b, tokens, a if byte_count else 0, b if byte_count else 0, byte_count or 0, 1, int(byte_count is not None))
        for index, value in enumerate(increment):
            cluster[index] += value
    if not clusters:
        raise ValueError('No paired scores to summarize')
    return {domain: list(items.values()) for domain, items in sorted(clusters.items())}


def totals(clusters):
    return [math.fsum(values) for values in zip(*clusters)]


def estimates(cluster_totals):
    before, after, tokens, aligned_before, aligned_after, aligned_bytes, documents, aligned_documents = cluster_totals
    return {
        'documents': int(documents), 'tokens': int(tokens), 'aligned_bytes': int(aligned_bytes),
        'aligned_documents': int(aligned_documents),
        'log_ppl_before': before / tokens, 'log_ppl_after': after / tokens,
        'ppl_before': math.exp(before / tokens), 'ppl_after': math.exp(after / tokens),
        'delta_log_ppl': (after - before) / tokens,
        'ppl_ratio_after_before': math.exp((after - before) / tokens),
        'bpb_before_aligned': aligned_before / (math.log(2) * aligned_bytes) if aligned_bytes else None,
        'bpb_after_aligned': aligned_after / (math.log(2) * aligned_bytes) if aligned_bytes else None,
    }


def ci(values):
    values = sorted(values)
    return [values[int((len(values) - 1) * fraction)] for fraction in (0.025, 0.975)]


def summarize(before, after, draws, seed):
    clusters = paired_clusters(before, after)
    domain_stats = {domain: estimates(totals(group)) for domain, group in clusters.items()}
    rng = random.Random(seed)
    samples = {domain: [] for domain in clusters}
    macro_samples, micro_samples = [], []
    for _ in range(draws):
        deltas, token_counts = [], []
        for domain, group in clusters.items():
            sample = rng.choices(group, k=len(group))
            a, b, count = [math.fsum(values) for values in zip(*(row[:3] for row in sample))]
            samples[domain].append((b - a) / count)
            deltas.append(b - a)
            token_counts.append(count)
        macro_samples.append(math.fsum(delta / weight for delta, weight in zip(deltas, token_counts)) / len(clusters))
        micro_samples.append(math.fsum(deltas) / math.fsum(token_counts))
    for domain, result in domain_stats.items():
        result.update(clusters=len(clusters[domain]), delta_log_ppl_ci95=ci(samples[domain]))
    macro = math.fsum(value['delta_log_ppl'] for value in domain_stats.values()) / len(domain_stats)
    micro = estimates(totals([row for group in clusters.values() for row in group]))
    micro['delta_log_ppl_ci95'] = ci(micro_samples)
    return {
        'before': before[0]['checkpoint'], 'after': after[0]['checkpoint'],
        'protocol': {name: before[0][name] for name in PROTOCOL_FIELDS},
        'bootstrap': {'draws': draws, 'seed': seed, 'resampling_unit': 'source_cluster_within_domain'},
        'domains': domain_stats, 'token_weighted': micro,
        'domain_balanced': {'delta_log_ppl': macro, 'delta_log_ppl_ci95': ci(macro_samples)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10_000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error('Draws must be at least two')
    result = summarize(load_rows(args.before), load_rows(args.after), args.draws, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(f'Paired summary saved to {args.out}')


if __name__ == '__main__':
    main()
