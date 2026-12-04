"""Check earliest visible revisions for a deterministic sample of benchmark pages."""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode, unquote, urlsplit
from urllib.request import Request, urlopen

from scripts.profile_benchmarks import date_utc

API = 'https://en.wikipedia.org/w/api.php'
IMPORT_HINT = re.compile(r'\b(import(?:ed)?|copied|translated|split|merged|restored|moved from)\b', re.I)


class WikiAPIError(ValueError):
    pass


def first_revision(title, *, include_content=False):
    parameters = {
        'action': 'query', 'prop': 'info|revisions', 'rvdir': 'newer', 'rvlimit': 1,
        'rvprop': 'ids|timestamp|comment', 'format': 'json', 'formatversion': 2, 'titles': title, 'maxlag': 5,
    }
    if include_content:
        parameters.update(rvprop='ids|timestamp|comment|content', rvslots='main')
    query = urlencode(parameters)
    request = Request(f'{API}?{query}', headers={'User-Agent': 'RLVRResearch/0.1 (public benchmark provenance audit)'})
    with urlopen(request, timeout=15) as response:
        data = json.load(response)
    if 'error' in data:
        raise WikiAPIError(data['error']['code'])
    page, = data['query']['pages']
    return page


def check_origin(row, cutoff, lookup=first_revision):
    parts = urlsplit(row['url'])
    if parts.hostname != 'en.wikipedia.org' or not parts.path.startswith('/wiki/'):
        return {'dataset_url': row['url'], 'status': 'invalid_source_url'}
    title = unquote(parts.path[len('/wiki/'):]).replace('_', ' ')
    result = {'dataset_url': row['url'], 'dataset_reported_date': row['date']}
    try:
        page = lookup(title)
    except HTTPError as error:
        return {**result, 'status': 'lookup_error', 'http_status': error.code,
                'retry_after': error.headers.get('Retry-After') if error.headers else None}
    except WikiAPIError as error:
        return {**result, 'status': 'lookup_error', 'api_error': str(error)}
    except (OSError, ValueError, KeyError) as error:
        return {**result, 'status': 'lookup_error', 'error': type(error).__name__}
    revisions = page.get('revisions') or []
    if page.get('missing') or not revisions:
        return {**result, 'status': 'revision_unavailable'}
    earliest = revisions[0]
    published = date_utc(earliest['timestamp'])
    result.update(
        verified_earliest_visible_revision=earliest['timestamp'],
        evidence_url=f"https://en.wikipedia.org/w/index.php?oldid={earliest['revid']}",
        page_id=page['pageid'], earliest_revision_id=earliest['revid'],
    )
    if page['ns'] != 0 or page.get('redirect') or earliest['parentid'] != 0:
        status = 'not_a_verified_mainspace_creation'
    elif published <= cutoff:
        status = 'before_or_at_cutoff'
    elif IMPORT_HINT.search(earliest.get('comment', '')):
        status = 'possible_reused_content'
    elif published != date_utc(row['date']):
        status = 'date_disagreement'
    else:
        status = 'first_revision_timestamp_matches'
    return {**result, 'status': status}


def ordered_candidates(path, cutoff, *, include_content=False):
    import pyarrow.parquet as pq

    columns = ['category', 'date', 'url']
    if include_content:
        columns.extend(('content', 'metadata'))
    candidates = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            if row['category'] == 'wikipedia_english' and date_utc(row['date']) > cutoff:
                candidates.setdefault(row['url'], row)
    ordered = sorted(candidates, key=lambda url: hashlib.sha256(f'phase0-origin-sample:{url}'.encode()).digest())
    return [candidates[url] for url in ordered]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uncheatable', type=Path, required=True)
    parser.add_argument('--cutoff', required=True)
    parser.add_argument('--sample-size', type=int, default=20)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--retry-errors', action='store_true', help='Reuse completed checks from the same output report.')
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error('--sample-size must be positive')
    cutoff = date_utc(args.cutoff)
    ordered = ordered_candidates(args.uncheatable, cutoff)
    candidates = {row['url']: row for row in ordered}
    sample_urls = [row['url'] for row in ordered[:args.sample_size]]
    cached = {}
    if args.retry_errors:
        previous = json.loads(args.out.read_text())
        previous_urls = [row['dataset_url'] for row in previous['sample']]
        if previous['cutoff'] != cutoff.isoformat() or previous_urls != sample_urls[:len(previous_urls)]:
            parser.error('Previous report differs from the requested cohort')
        cached = {row['dataset_url']: row for row in previous['sample']
                  if row['status'] not in {'lookup_error', 'not_queried'}}
    pending = [url for url in sample_urls if url not in cached]
    for url in pending:
        record = check_origin(candidates[url], cutoff)
        cached[url] = record
        if record.get('http_status') in {429, 503} or record.get('api_error') in {'ratelimited', 'maxlag'}:
            break
        sleep(1)
    for url in sample_urls:
        cached.setdefault(url, {'dataset_url': url, 'dataset_reported_date': candidates[url]['date'], 'status': 'not_queried'})
    records = [cached[url] for url in sample_urls]
    output = {
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'cutoff': cutoff.isoformat(), 'eligible_reported_unique_urls': len(ordered),
        'screen': 'Earliest visible mainspace revision and creation-comment screen. Text originality needs separate checks.',
        'sample_size': len(records), 'counts': dict(Counter(record['status'] for record in records)), 'sample': records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(output['counts']))


if __name__ == '__main__':
    main()
