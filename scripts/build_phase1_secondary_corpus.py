"""Audit and freeze verified Phase I secondary-domain documents (arXiv CC0 + open-source GitHub code)."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import pyarrow.parquet as pq

from scripts.prepare_phase1_corpus import CUTOFF, EVIDENCE, read_json, save_json
from scripts.profile_benchmarks import date_utc, normalized_hash, url_identity
from scripts.screen_benchmark_overlap import shingles
from scripts.screen_phase1_sources import sha256

ARXIV_API = 'https://export.arxiv.org/api/query'
PHYSICS_PREFIXES = {'physics', 'astro-ph', 'cond-mat', 'quant-ph', 'hep-ph', 'hep-th', 'hep-ex', 'hep-lat', 'gr-qc', 'nucl-th', 'nucl-ex'}
TARGET_PER_ARXIV = 100
TARGET_PER_CODE = 40
MIN_CODE_BYTES = 250
MAX_CODE_BYTES = 32_768
VENDOR_PATH_RE = re.compile(
    r'(?:^|/)(?:vendor|third[_-]?party|node_modules|dist|build|external|extern|deps|submodules|min|generated)(?:/|$)', re.I
)
OSS_LICENSES = {
    'mit': ('MIT', 'https://opensource.org/license/mit'),
    'apache-2.0': ('Apache-2.0', 'https://www.apache.org/licenses/LICENSE-2.0'),
    'bsd-3-clause': ('BSD-3-Clause', 'https://opensource.org/license/bsd-3-clause'),
    'bsd-2-clause': ('BSD-2-Clause', 'https://opensource.org/license/bsd-2-clause'),
    'gpl-3.0': ('GPL-3.0', 'https://www.gnu.org/licenses/gpl-3.0.en.html'),
    'gpl-2.0': ('GPL-2.0', 'https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html'),
    'agpl-3.0': ('AGPL-3.0', 'https://www.gnu.org/licenses/agpl-3.0.en.html'),
    'lgpl-3.0': ('LGPL-3.0', 'https://www.gnu.org/licenses/lgpl-3.0.en.html'),
    'lgpl-2.1': ('LGPL-2.1', 'https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html'),
    'isc': ('ISC', 'https://opensource.org/license/isc-license-txt'),
    'mpl-2.0': ('MPL-2.0', 'https://www.mozilla.org/en-US/MPL/2.0/'),
    'unlicense': ('Unlicense', 'https://unlicense.org/'),
}
LICENSE_RE = re.compile(
    r'\b(MIT|Apache-2\.0|BSD-3-Clause|BSD-2-Clause|GPL-3\.0|GPL-2\.0|AGPL-3\.0|LGPL-3\.0|LGPL-2\.1|ISC|MPL-2\.0|Unlicense)\s+license\b',
    re.I,
)
COMMIT_COPY_RE = re.compile(r'\b(?:vendored|copied\s+from|imported\s+from|forked\s+from|mirror\s+of|upstream\s+sync)\b', re.I)


def code_shingles(text, size=5):
    tokens = re.findall(r'[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]', text)
    if len(tokens) < size:
        return set()
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def verify_arxiv_v1_batch(ids):
    """Return {base_id: published_utc_str} for v1 entries from official arXiv Atom API."""
    id_list = ','.join(f'{aid}v1' for aid in ids)
    req = Request(
        f'{ARXIV_API}?id_list={id_list}&max_results={len(ids)}',
        headers={'User-Agent': 'RLVRResearch/0.1 (public secondary corpus provenance audit)'},
    )
    with urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    found = {}
    for entry in root.findall('a:entry', ns):
        eid = (entry.findtext('a:id', default='', namespaces=ns) or '').strip()
        pub = (entry.findtext('a:published', default='', namespaces=ns) or '').strip()
        m = re.search(r'/abs/([0-9]{4}\.[0-9]{4,5})v(\d+)$', eid)
        if m and m.group(2) == '1' and pub:
            found[m.group(1)] = pub
    return found


def audit_fresh_arxiv(fresh_parquet, cutoff, target_per_domain=TARGET_PER_ARXIV):
    profile = read_json(EVIDENCE / 'benchmark_profile.json')['fresh']
    digest = hashlib.sha256(fresh_parquet.read_bytes()).hexdigest()
    if digest != profile['parquet_sha256']:
        raise ValueError('Fresh Text Parquet SHA-256 differs from pinned benchmark profile')

    rows = pq.ParquetFile(fresh_parquet).read().to_pylist()
    buckets = {'arxiv_math': [], 'arxiv_cs': [], 'arxiv_physics': []}
    for row in rows:
        if row.get('source') != 'arxiv' or row.get('licence') != 'CC0-1.0':
            continue
        if date_utc(row['created']) <= cutoff:
            continue
        prefix = (row.get('arxiv_category') or '').split('.')[0]
        if prefix == 'math':
            dom = 'arxiv_math'
        elif prefix == 'cs':
            dom = 'arxiv_cs'
        elif prefix in PHYSICS_PREFIXES:
            dom = 'arxiv_physics'
        else:
            continue
        buckets[dom].append(row)

    selected_candidates = []
    for dom in ('arxiv_math', 'arxiv_cs', 'arxiv_physics'):
        ordered = sorted(
            buckets[dom],
            key=lambda r: hashlib.sha256(f'phase1-secondary-arxiv:{r["id"]}'.encode()).digest(),
        )
        # Take modest buffer above target so API verification & dedup reach target_per_domain cleanly
        for r in ordered[:target_per_domain + 25]:
            aid = r['id'].removeprefix('arxiv:')
            selected_candidates.append((dom, aid, r))

    # Batch verify v1 publication timestamps via official arXiv API
    all_ids = [aid for _, aid, _ in selected_candidates]
    api_dates = {}
    for offset in range(0, len(all_ids), 75):
        if offset:
            sleep(3.1)
        batch = all_ids[offset:offset + 75]
        api_dates.update(verify_arxiv_v1_batch(batch))
        print(f'arXiv API verified {min(offset + len(batch), len(all_ids))}/{len(all_ids)} IDs', flush=True)

    admitted = []
    counts = Counter()
    evidence = []
    per_dom = Counter()
    for dom, aid, row in selected_candidates:
        if per_dom[dom] >= target_per_domain:
            continue
        api_pub = api_dates.get(aid)
        if not api_pub:
            counts['excluded:arxiv_api_v1_missing'] += 1
            continue
        if date_utc(api_pub) <= cutoff:
            counts['excluded:arxiv_v1_at_or_before_cutoff'] += 1
            continue
        text = row['text']
        if len(text.split()) < 40:
            counts['excluded:short_abstract'] += 1
            continue
        per_dom[dom] += 1
        counts[f'verified:{dom}'] += 1
        doc_id = f'{dom}-{aid}'
        doc = {
            'id': doc_id,
            'domain': dom,
            'source_cluster': f'arxiv:{aid}',
            'source_url': f'https://arxiv.org/abs/{aid}',
            'source_revision': f'arxiv-{aid}v1',
            'publication_date': date_utc(api_pub).isoformat().replace('+00:00', 'Z'),
            'publication_evidence': f'https://arxiv.org/abs/{aid}v1',
            'license': 'CC0-1.0',
            'license_evidence': 'https://creativecommons.org/publicdomain/zero/1.0/',
            'attribution': row['attribution'],
            'text': text,
            'provenance_status': 'verified',
        }
        admitted.append(doc)
        evidence.append({
            'id': doc_id, 'domain': dom, 'arxiv_id': aid, 'arxiv_category': row['arxiv_category'],
            'api_v1_published_utc': doc['publication_date'], 'dataset_created': row['created'],
            'text_sha256': sha256(text.encode('utf-8')), 'words': len(text.split()),
            'license': 'CC0-1.0', 'status': 'verified',
        })
    return admitted, evidence, dict(counts)


def check_github_candidate(item, cutoff):
    dom, row = item
    url = row['url']
    parts = urlsplit(url).path.strip('/').split('/')
    if len(parts) < 5 or parts[2] != 'blob':
        return {'status': 'excluded', 'reason': 'invalid_github_blob_url', 'url': url, 'domain': dom}
    owner, repo, sha = parts[0], parts[1], parts[3]
    fpath = '/'.join(parts[4:])
    if VENDOR_PATH_RE.search(fpath):
        return {'status': 'excluded', 'reason': 'vendored_or_generated_path', 'url': url, 'domain': dom}
    content = row['content']
    n_bytes = len(content.encode('utf-8'))
    if n_bytes < MIN_CODE_BYTES or n_bytes > MAX_CODE_BYTES:
        return {'status': 'excluded', 'reason': 'outside_byte_bounds', 'url': url, 'domain': dom}

    repo_url = f'https://github.com/{owner}/{repo}'
    atom_url = f'https://github.com/{owner}/{repo}/commits/{sha}/{fpath}.atom'
    try:
        req1 = Request(repo_url, headers={'User-Agent': 'RLVRResearch/0.1 (public code provenance audit)'})
        with urlopen(req1, timeout=12) as resp:
            repo_html = resp.read(2_000_000).decode('utf-8', errors='replace')
    except Exception as exc:
        return {'status': 'excluded', 'reason': f'repo_fetch_failed:{type(exc).__name__}', 'url': url, 'domain': dom}

    low_html = repo_html.lower()
    if 'forked from' in low_html:
        return {'status': 'excluded', 'reason': 'forked_repository', 'url': url, 'domain': dom}
    if 'generated from' in low_html:
        return {'status': 'excluded', 'reason': 'template_repository', 'url': url, 'domain': dom}

    lic_matches = LICENSE_RE.findall(repo_html)
    if not lic_matches:
        return {'status': 'excluded', 'reason': 'no_explicit_oss_license', 'url': url, 'domain': dom}
    lic_key = lic_matches[0].lower()
    if lic_key not in OSS_LICENSES:
        return {'status': 'excluded', 'reason': 'unlisted_license', 'url': url, 'domain': dom}
    lic_spdx, lic_url = OSS_LICENSES[lic_key]

    try:
        req2 = Request(atom_url, headers={'User-Agent': 'RLVRResearch/0.1 (public code provenance audit)'})
        with urlopen(req2, timeout=12) as resp:
            atom_xml = resp.read(2_000_000).decode('utf-8', errors='replace')
    except Exception as exc:
        return {'status': 'excluded', 'reason': f'commit_atom_failed:{type(exc).__name__}', 'url': url, 'domain': dom}

    try:
        root = ET.fromstring(atom_xml)
    except ET.ParseError:
        return {'status': 'excluded', 'reason': 'commit_atom_parse_error', 'url': url, 'domain': dom}
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    entries = root.findall('a:entry', ns)
    if not entries:
        return {'status': 'excluded', 'reason': 'no_commit_entries', 'url': url, 'domain': dom}
    if len(entries) >= 20:
        return {'status': 'excluded', 'reason': 'commit_history_truncated_at_atom_limit', 'url': url, 'domain': dom}
    dates = []
    for entry in entries:
        upd = (entry.findtext('a:updated', default='', namespaces=ns) or '').strip()
        title = (entry.findtext('a:title', default='', namespaces=ns) or '').strip()
        if COMMIT_COPY_RE.search(title):
            return {'status': 'excluded', 'reason': 'commit_copy_or_vendor_cue', 'url': url, 'domain': dom}
        if upd:
            dates.append(date_utc(upd))
    if not dates:
        return {'status': 'excluded', 'reason': 'missing_commit_dates', 'url': url, 'domain': dom}
    earliest = min(dates)
    if earliest <= cutoff:
        return {'status': 'excluded', 'reason': 'earliest_file_commit_at_or_before_cutoff', 'url': url, 'domain': dom}

    slug = hashlib.sha256(url.encode()).hexdigest()[:12]
    doc_id = f'{dom}-{slug}'
    return {
        'status': 'verified',
        'domain': dom,
        'doc': {
            'id': doc_id,
            'domain': dom,
            'source_cluster': f'github:{owner.lower()}/{repo.lower()}',
            'source_url': url,
            'source_revision': f'github-commit-{sha[:12]}',
            'publication_date': earliest.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z'),
            'publication_evidence': atom_url,
            'license': lic_spdx,
            'license_evidence': lic_url,
            'attribution': f'{owner}/{repo} contributors (GitHub)',
            'text': content,
            'provenance_status': 'verified',
        },
        'evidence': {
            'id': doc_id, 'domain': dom, 'repo': f'{owner}/{repo}', 'path': fpath, 'commit_sha': sha,
            'earliest_file_commit_utc': earliest.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z'),
            'commit_count': len(entries), 'license': lic_spdx, 'license_evidence': lic_url,
            'text_sha256': sha256(content.encode('utf-8')), 'n_bytes': n_bytes, 'status': 'verified',
        },
    }


def audit_github_code(uncheatable_parquet, cutoff, target_per_lang=TARGET_PER_CODE):
    profile = read_json(EVIDENCE / 'benchmark_profile.json')['uncheatable']
    digest = hashlib.sha256()
    with uncheatable_parquet.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    if digest.hexdigest() != profile['parquet_sha256']:
        raise ValueError('UncheatableEval Parquet SHA-256 differs from pinned benchmark profile')

    pf = pq.ParquetFile(uncheatable_parquet)
    by_lang = {'github_python': [], 'github_cpp': [], 'github_javascript': []}
    seen_repos = set()
    for batch in pf.iter_batches(columns=['category', 'date', 'url', 'content']):
        for r in batch.to_pylist():
            cat = r['category']
            if cat not in by_lang or date_utc(r['date']) <= cutoff:
                continue
            parts = urlsplit(r['url']).path.strip('/').split('/')
            if len(parts) < 5 or parts[2] != 'blob':
                continue
            repo_key = f'{parts[0].lower()}/{parts[1].lower()}'
            if repo_key in seen_repos:
                continue
            seen_repos.add(repo_key)
            by_lang[cat].append(r)

    admitted = []
    evidence = []
    counts = Counter()

    for lang in ('github_python', 'github_cpp', 'github_javascript'):
        ordered = sorted(
            by_lang[lang],
            key=lambda r: hashlib.sha256(f'phase1-secondary-code:{r["url"]}'.encode()).digest(),
        )
        verified_lang = []
        cursor = 0
        # Process in polite small batches until we reach target_per_lang or exhaust candidates
        while len(verified_lang) < target_per_lang and cursor < min(len(ordered), 220):
            batch = [(lang, r) for r in ordered[cursor:cursor + 24]]
            cursor += len(batch)
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(check_github_candidate, item, cutoff) for item in batch]
                results = [f.result() for f in futures]
            for res in results:
                if res['status'] == 'verified':
                    if len(verified_lang) < target_per_lang:
                        verified_lang.append(res)
                        counts[f'verified:{lang}'] += 1
                else:
                    counts[f"excluded:{res['reason']}"] += 1
            print(f'{lang}: checked {cursor} unique repos -> {len(verified_lang)}/{target_per_lang} verified', flush=True)
            if len(verified_lang) < target_per_lang:
                sleep(0.5)
        for res in verified_lang:
            admitted.append(res['doc'])
            evidence.append(res['evidence'])

    return admitted, evidence, dict(counts)


def deduplicate_secondary(docs, primary_docs):
    primary_hashes = {normalized_hash(d['text']) for d in primary_docs}
    primary_urls = {url_identity(d['source_url']) for d in primary_docs}
    seen_ids, seen_clusters, seen_hashes = set(), set(), set(primary_hashes)
    prose_index, prose_counts = defaultdict(list), []
    code_index, code_counts = defaultdict(list), []
    kept = []
    exclusions = Counter()

    for doc in sorted(docs, key=lambda d: (d['domain'], d['id'])):
        if doc['id'] in seen_ids:
            exclusions['duplicate_id'] += 1
            continue
        if url_identity(doc['source_url']) in primary_urls:
            exclusions['primary_url_overlap'] += 1
            continue
        h = normalized_hash(doc['text'])
        if doc['source_cluster'] in seen_clusters or h in seen_hashes:
            exclusions['exact_or_cluster_duplicate'] += 1
            continue
        is_code = doc['domain'].startswith('github_')
        terms = code_shingles(doc['text']) if is_code else shingles(doc['text'])
        idx_map = code_index if is_code else prose_index
        cnt_list = code_counts if is_code else prose_counts
        overlaps = Counter(i for term in terms for i in idx_map.get(term, ()))
        if any(
            tot >= 20 and (
                tot / (len(terms) + cnt_list[i] - tot) >= 0.80
                or tot / min(len(terms), cnt_list[i]) >= 0.85
            ) for i, tot in overlaps.items()
        ):
            exclusions['near_duplicate'] += 1
            continue
        slot = len(cnt_list)
        for term in terms:
            idx_map[term].append(slot)
        cnt_list.append(len(terms))
        seen_ids.add(doc['id'])
        seen_clusters.add(doc['source_cluster'])
        seen_hashes.add(h)
        kept.append({**doc, 'text_sha256': sha256(doc['text'].encode('utf-8'))})
    return kept, dict(Counter(d['domain'] for d in kept)), dict(exclusions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh-parquet', type=Path, required=True)
    parser.add_argument('--uncheatable-parquet', type=Path, required=True)
    parser.add_argument('--primary-corpus', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--out-evidence', type=Path, default=EVIDENCE / 'phase1_secondary_adjudication.json')
    parser.add_argument('--out-manifest-copy', type=Path, default=EVIDENCE / 'phase1_secondary_manifest.json')
    args = parser.parse_args()

    cutoff = date_utc(CUTOFF)
    primary_docs = [json.loads(line) for line in args.primary_corpus.read_text(encoding='utf-8').splitlines() if line.strip()]

    arxiv_docs, arxiv_ev, arxiv_counts = audit_fresh_arxiv(args.fresh_parquet, cutoff)
    code_docs, code_ev, code_counts = audit_github_code(args.uncheatable_parquet, cutoff)

    kept, domain_counts, dedup_excl = deduplicate_secondary(arxiv_docs + code_docs, primary_docs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in kept).encode('utf-8')
    (args.out_dir / 'documents.jsonl').write_bytes(payload)
    manifest = {
        'schema': 'phase1-corpus-v1',
        'corpus_tier': 'secondary',
        'cutoff': cutoff.isoformat(),
        'n_documents': len(kept),
        'documents_sha256': sha256(payload),
        'eligible_clusters': domain_counts,
        'dedup_exclusions': dedup_excl,
        'duplicate_thresholds': {'word_or_lexical_shingles': 5, 'min_shared': 20, 'jaccard': 0.80, 'shorter_containment': 0.85},
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    (args.out_dir / 'manifest.json').write_bytes(manifest_bytes)
    args.out_manifest_copy.write_bytes(manifest_bytes)

    save_json(args.out_evidence, {
        'kind': 'phase1_secondary_adjudication',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'cutoff': CUTOFF,
        'manifest_sha256': sha256(manifest_bytes),
        'documents_sha256': manifest['documents_sha256'],
        'domain_counts': domain_counts,
        'dedup_exclusions': dedup_excl,
        'arxiv_audit_counts': arxiv_counts,
        'github_code_audit_counts': code_counts,
        'records': arxiv_ev + code_ev,
    })
    print(json.dumps({'manifest_sha256': sha256(manifest_bytes), 'domain_counts': domain_counts, 'dedup_exclusions': dedup_excl}, indent=2))


if __name__ == '__main__':
    main()
