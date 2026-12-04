"""Resume primary-source intake and check whether the Phase I corpus can be frozen."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts.check_wikipedia_origins import check_origin, first_revision, ordered_candidates
from scripts.freeze_phase1_corpus import DOMAINS, MIN_CLUSTERS, ROOT, admit
from scripts.profile_benchmarks import date_utc, url_identity
from scripts.screen_phase1_sources import NEWS_CUES, VisibleText, screen_news, screen_wikipedia, sha256

EVIDENCE = ROOT / 'evidence'
CUTOFF = '2026-09-19T00:00:00+00:00'
SAMPLE_SIZE = 220
NEWS_API = 'https://globalvoices.org/wp-json/wp/v2/posts'


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def build_index(parquet, out):
    profile = read_json(EVIDENCE / 'benchmark_profile.json')['uncheatable']
    digest = hashlib.sha256()
    with parquet.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != profile['parquet_sha256']:
        raise ValueError('The source Parquet does not match the pinned benchmark digest')
    sources = read_json(ROOT / 'configs/sources.json')
    repository = 'Jellyfish042/UncheatableEval-2026-10'
    candidates = ordered_candidates(parquet, date_utc(CUTOFF), include_content=True)
    save_json(out, {
        'dataset': repository, 'revision': sources['datasets'][repository], 'parquet_sha256': digest.hexdigest(),
        'cutoff': CUTOFF, 'eligible_reported_unique_urls': len(candidates),
        'candidates': [
            {'url': row['url'], 'date': row['date'], 'benchmark_text_sha256': sha256(row['content'].encode()),
             'benchmark_crawled_at': json.loads(row['metadata'])['crawled_at']}
            for row in candidates[:SAMPLE_SIZE]
        ],
    })


def capture_candidate(candidate):
    page = None

    def lookup(title):
        nonlocal page
        page = first_revision(title, include_content=True)
        return page

    result = check_origin(candidate, date_utc(CUTOFF), lookup=lookup)
    if result['status'] == 'first_revision_timestamp_matches':
        capture = screen_wikipedia({'sample': [result]}, {'query': {'pages': [page]}})
        result['capture'] = capture['records'][0]
    return result


def resume_wikipedia(work, index, prior, captures, max_checks, *, lookup=capture_candidate, pause=sleep):
    output = work / 'wikipedia_progress.json'
    previous = read_json(output) if output.is_file() else prior
    records = previous['sample']
    candidates = index['candidates']
    if (previous['cutoff'] != CUTOFF or len(records) > len(candidates)
            or any((row['dataset_url'], row['dataset_reported_date']) != (candidate['url'], candidate['date'])
                   for row, candidate in zip(records, candidates))):
        raise ValueError('Saved progress differs from the fixed Wikipedia sample')
    seeded = {row['revision_id']: row for row in captures}
    for row in records:
        if row.get('earliest_revision_id') in seeded and 'capture' not in row:
            row['capture'] = seeded[row['earliest_revision_id']]
    records.extend({'dataset_url': row['url'], 'dataset_reported_date': row['date'], 'status': 'not_queried'}
                   for row in candidates[len(records):])

    def persist(stop, checks):
        result = {
            'cutoff': CUTOFF, 'sample_size': len(candidates),
            'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'counts': dict(Counter(row['status'] for row in records)),
            'stop': stop, 'requests_this_session': checks, 'sample': records,
        }
        save_json(output, result)
        return result

    pending = [i for i, row in enumerate(records)
               if row['status'] in {'lookup_error', 'not_queried'}
               or (row['status'] == 'first_revision_timestamp_matches' and 'capture' not in row)]
    checks = 0
    for i in pending[:max_checks]:
        if checks:
            pause(1.5)
        record = lookup(candidates[i])
        records[i] = record
        checks += 1
        if record['status'] == 'lookup_error':
            print(f"Wikipedia paused after a source error: {record.get('http_status') or record.get('api_error') or record.get('error')}.",
                  flush=True)
            return persist('source_error', checks)
        persist('in_progress', checks)
        if checks % 10 == 0:
            print(f'Wikipedia: {checks} new checks completed.', flush=True)
    stop = 'sample_screened' if checks == len(pending) else 'batch_limit'
    return persist(stop, checks)


class NewsProse(VisibleText):
    def __init__(self):
        super().__init__()
        self.excluded = []

    def handle_starttag(self, tag, attrs):
        if self.excluded:
            if self.excluded[-1] == tag:
                self.excluded.append(tag)
            return
        classes = set((dict(attrs).get('class') or '').split())
        caption_classes = {'wp-caption', 'wp-caption-text', 'gallery-caption', 'wp-block-image', 'wp-block-embed'}
        if tag in {'figure', 'figcaption', 'blockquote', 'script', 'style', 'iframe'} or classes & caption_classes:
            self.excluded.append(tag)

    def handle_endtag(self, tag):
        if self.excluded and self.excluded[-1] == tag:
            self.excluded.pop()

    def handle_data(self, data):
        if not self.excluded:
            super().handle_data(data)


def fetch_news(inventory):
    rows = []
    for page in range(1, (len(inventory['records']) - 1) // 100 + 2):
        params = dict(inventory['query'], page=page, _fields='id,date_gmt,modified_gmt,link,author,content')
        request = Request(f'{NEWS_API}?{urlencode(params)}', headers={'User-Agent': 'RLVRResearch/0.1'})
        with urlopen(request, timeout=30) as response:
            payload = response.read(5_000_001)
        if len(payload) > 5_000_000:
            raise ValueError('Global Voices response exceeded the expected size')
        rows.extend(json.loads(payload))
    return rows


def review_news(inventory, pages, baseline):
    result = screen_news(inventory, pages, date_utc(CUTOFF))
    original = {row['id']: row['source_html_sha256'] for row in baseline['records']}
    source = {row['id']: row for row in pages}
    for row in result['records']:
        parser = NewsProse()
        parser.feed(source[row['id']]['content']['rendered'])
        parser.close()
        prose = ' '.join(parser.pieces)
        row['prose_reuse_cues'] = sorted({match[0].lower() for match in NEWS_CUES.finditer(prose)})
        row['content_changed_since_capture'] = row['source_html_sha256'] != original[row['id']]
        row['provenance_status'] = 'pending'
    return result


def readiness(reviewed, frozen, reserved):
    if not frozen.exists():
        if not reviewed.is_file():
            return {'ready_for_04': False, 'reason': 'awaiting_article_review', 'eligible_clusters': {}}
        rows = [json.loads(line) for line in reviewed.read_text(encoding='utf-8').splitlines() if line.strip()]
        _, counts, _ = admit(rows, date_utc(CUTOFF), reserved)
        if any(counts[domain] < MIN_CLUSTERS for domain in DOMAINS):
            return {'ready_for_04': False, 'reason': 'below_admission_floor', 'eligible_clusters': dict(counts)}
        subprocess.run([sys.executable, '-m', 'scripts.freeze_phase1_corpus', '--reviewed', str(reviewed),
                        '--cutoff', CUTOFF, '--out-dir', str(frozen)], cwd=ROOT, check=True)
    from scripts.run_phase1_benchmark import require_corpus

    documents, digest = require_corpus(frozen)
    return {'ready_for_04': True, 'documents': len(documents), 'manifest_sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--build-index', type=Path, metavar='PARQUET')
    parser.add_argument('--max-wikipedia-checks', type=int, default=110)
    parser.add_argument('--news-pages', type=Path, nargs='+', help='Use locally captured API responses.')
    args = parser.parse_args()
    registry = EVIDENCE / 'phase1_wikipedia_candidates.json'
    if args.build_index:
        build_index(args.build_index, registry)
        return
    if args.out_dir is None or not 0 <= args.max_wikipedia_checks <= 110:
        parser.error('Supply --out-dir and a request count from 0 to 110')

    work = args.out_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    index = read_json(registry)
    reference = read_json(EVIDENCE / 'phase1_source_screen.json')
    reserved = {url_identity(row['dataset_url']) for row in read_json(EVIDENCE / 'wikipedia_origin_sample.json')['sample']
                if row['status'] == 'first_revision_timestamp_matches'}
    wiki = resume_wikipedia(work, index, read_json(EVIDENCE / 'phase1_wikipedia_intake.json'),
                            reference['wikipedia']['records'], args.max_wikipedia_checks)
    wiki_queue = [{**row, 'benchmark_text_sha256': candidate['benchmark_text_sha256'],
                   'benchmark_crawled_at': candidate['benchmark_crawled_at'], 'provenance_status': 'pending'}
                  for row, candidate in zip(wiki['sample'], index['candidates'])
                  if url_identity(row['dataset_url']) not in reserved
                  and row['status'] == 'first_revision_timestamp_matches']
    save_json(work / 'wikipedia_review_queue.json', wiki_queue)
    print(f'Wikipedia: {len(wiki_queue)} candidate pages outside validation, still under review.', flush=True)
    news_baseline = reference['news']
    print('Global Voices: checking the fixed inventory and triaging reuse cues.', flush=True)
    try:
        inventory = read_json(EVIDENCE / 'phase1_news_inventory.json')
        pages = [row for path in args.news_pages for row in read_json(path)] if args.news_pages else fetch_news(inventory)
        news = review_news(inventory, pages, news_baseline)
        news['source'] = 'screened_source_snapshot'
    except (OSError, ValueError, KeyError) as error:
        print(f'Using the previously captured news evidence: {error}', flush=True)
        news = {**news_baseline, 'source': 'previous_evidence',
                'records': [{**row, 'provenance_status': 'pending'} for row in news_baseline['records']]}
    save_json(work / 'news_review_queue.json', news)

    gate = readiness(work / 'reviewed.jsonl', work.parent / 'frozen_primary', reserved)
    report = {
        **gate, 'minimum_clusters_per_domain': MIN_CLUSTERS, 'wikipedia': wiki['counts'],
        'wikipedia_stop': wiki['stop'], 'wikipedia_candidates_for_review': len(wiki_queue),
        'news': news['counts'], 'news_source': news['source'],
    }
    save_json(work / 'status.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
