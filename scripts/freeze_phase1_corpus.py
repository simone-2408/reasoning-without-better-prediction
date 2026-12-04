"""Freeze independently reviewed Phase I primary-domain text and its provenance."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from scripts.profile_benchmarks import date_utc, normalized_hash, url_identity
from scripts.screen_benchmark_overlap import shingles

DOMAINS = ('wikipedia_english', 'open_news')
ROOT = Path(__file__).resolve().parents[1]
MIN_CLUSTERS = 100
MIN_SHARED = 20
MIN_JACCARD = 0.80
MIN_CONTAINMENT = 0.85
FIELDS = (
    'id', 'domain', 'source_cluster', 'source_url', 'source_revision', 'publication_date',
    'publication_evidence', 'license', 'license_evidence', 'attribution', 'text', 'provenance_status',
)


def admit(rows, cutoff, validation_sources=()):
    rows = list(rows)
    accepted = []
    exclusions = Counter()
    domains = Counter()
    seen_ids, source_clusters, fingerprints = set(), set(), set()
    shingle_index = defaultdict(list)
    shingle_counts = []
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field].strip()
               for field in ('id', 'domain', 'provenance_status')):
            raise ValueError(f'Incomplete review record: {row.get("id")}')
        if row['domain'] not in DOMAINS:
            raise ValueError(f'Unexpected primary domain: {row["domain"]}')
    for row in sorted(rows, key=lambda doc: (DOMAINS.index(doc['domain']), doc['id'])):
        if row['id'] in seen_ids:
            raise ValueError(f'Duplicate review record: {row["id"]}')
        seen_ids.add(row['id'])
        if row['provenance_status'] != 'verified':
            exclusions['provenance_pending'] += 1
            continue
        if any(not isinstance(row.get(field), str) or not row[field].strip() for field in FIELDS):
            raise ValueError(f'Incomplete verified review record: {row["id"]}')
        if any(urlsplit(row[key]).scheme != 'https' or not urlsplit(row[key]).hostname
               for key in ('source_url', 'publication_evidence', 'license_evidence')):
            raise ValueError(f'Expected public HTTPS provenance evidence for {row["id"]}')
        if url_identity(row['source_url']) in validation_sources:
            exclusions['validation_source'] += 1
            continue
        if date_utc(row['publication_date']) <= cutoff:
            exclusions['not_after_cutoff'] += 1
            continue
        text = row['text']
        fingerprint = normalized_hash(text)
        cluster = row['source_cluster']
        if cluster in source_clusters or fingerprint in fingerprints:
            exclusions['same_source_or_text'] += 1
            continue
        terms = shingles(text)
        overlaps = Counter(index for term in terms for index in shingle_index.get(term, ()))
        if any(
            total >= MIN_SHARED and (
                total / (len(terms) + shingle_counts[index] - total) >= MIN_JACCARD
                or total / min(len(terms), shingle_counts[index]) >= MIN_CONTAINMENT
            ) for index, total in overlaps.items()
        ):
            exclusions['near_duplicate'] += 1
            continue
        for term in terms:
            shingle_index[term].append(len(accepted))
        shingle_counts.append(len(terms))
        source_clusters.add(cluster)
        fingerprints.add(fingerprint)
        domains[row['domain']] += 1
        accepted.append({**{field: row[field] for field in FIELDS}, 'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()})
    return accepted, domains, exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewed', type=Path, required=True)
    parser.add_argument('--cutoff', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    cutoff = date_utc(args.cutoff)
    reviewed_bytes = args.reviewed.read_bytes()
    rows = [json.loads(line) for line in reviewed_bytes.split(b'\n') if line.strip()]
    validation = (ROOT / 'evidence/wikipedia_origin_sample.json').read_bytes()
    validation_sources = {url_identity(row['dataset_url']) for row in json.loads(validation)['sample']
                          if row['status'] == 'first_revision_timestamp_matches'}
    accepted, domains, exclusions = admit(rows, cutoff, validation_sources)
    print(json.dumps({'eligible_clusters': dict(domains), 'exclusions': dict(exclusions)}, sort_keys=True))
    if any(domains[domain] < MIN_CLUSTERS for domain in DOMAINS):
        parser.error(f'Study freeze requires {MIN_CLUSTERS} verified clusters per primary domain')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in accepted).encode('utf-8')
    (args.out_dir / 'documents.jsonl').write_bytes(payload)
    manifest = {
        'schema': 'phase1-corpus-v1', 'cutoff': cutoff.isoformat(), 'n_documents': len(accepted),
        'documents_sha256': hashlib.sha256(payload).hexdigest(),
        'reviewed_sha256': hashlib.sha256(reviewed_bytes).hexdigest(),
        'validation_sources_sha256': hashlib.sha256(validation).hexdigest(),
        'eligible_clusters': dict(domains), 'exclusions': dict(exclusions),
        'duplicate_thresholds': {'word_shingles': 5, 'min_shared': MIN_SHARED,
                                 'jaccard': MIN_JACCARD, 'shorter_containment': MIN_CONTAINMENT},
    }
    (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
