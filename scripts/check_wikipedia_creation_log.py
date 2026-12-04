"""Use the public creation log to obtain revision IDs for the pinned Wikipedia cohort."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import gzip
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from scripts.check_wikipedia_origins import API, IMPORT_HINT
from scripts.prepare_phase1_corpus import EVIDENCE, read_json, save_json


def titles_by_day(index):
    days = defaultdict(dict)
    for candidate in index['candidates']:
        title = unquote(urlsplit(candidate['url']).path.removeprefix('/wiki/')).replace('_', ' ')
        day = candidate['date'][:10]
        days[day][title, candidate['date']] = candidate['url']
    return sorted(days.items(), key=lambda item: (-len(item[1]), item[0]))


def fetch_day(day, cursor):
    import json

    next_day = (datetime.fromisoformat(day) + timedelta(days=1)).date()
    params = {
        'action': 'query', 'list': 'logevents', 'letype': 'create', 'lenamespace': 0, 'lelimit': 500,
        'lestart': f'{next_day}T00:00:00Z', 'leend': f'{day}T00:00:00Z',
        'leprop': 'ids|title|type|timestamp|comment|details', 'maxlag': 5, 'format': 'json', 'formatversion': 2,
    }
    request = Request(f'{API}?{urlencode({**params, **cursor})}',
                      headers={'User-Agent': 'RLVRResearch/0.1 (public benchmark provenance audit)',
                               'Accept-Encoding': 'gzip'})
    with urlopen(request, timeout=30) as response:
        body = response.read()
        if response.headers.get('Content-Encoding') == 'gzip':
            body = gzip.decompress(body)
    return json.loads(body)


def matching_events(batch, titles):
    records = []
    for event in batch:
        key = event.get('title'), event.get('timestamp')
        if key not in titles or event.get('type') != 'create' or event.get('action') != 'create':
            continue
        # MediaWiki's generated summaries may contain prose from the newly created page.
        comment = event.get('comment', '').split("Created page with '", 1)[0]
        records.append({
            'dataset_url': titles[key], 'timestamp': key[1],
            'page_id': event.get('pageid'), 'revision_id': event.get('revid'), 'log_id': event['logid'],
            'possible_reuse': bool(IMPORT_HINT.search(comment)),
            'redirect_creation': 'redirected page' in comment.casefold(),
        })
    return records


def collect(index, output, max_requests, *, fetch=fetch_day, pause=sleep):
    result = read_json(output) if output.is_file() else {'days': {}, 'source': API, 'dataset_revision': index['revision']}
    if result['dataset_revision'] != index['revision']:
        raise ValueError('Saved creation-log checkpoint belongs to a different benchmark revision')
    requests = 0
    result['last_error'] = None
    result['observed_at_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    for day, titles in titles_by_day(index):
        state = result['days'].setdefault(day, {'batches': 0, 'cursor': {}, 'matched': {}})
        while state['cursor'] is not None and requests < max_requests:
            if requests:
                pause(5)
            requests += 1
            try:
                data = fetch(day, state['cursor'])
            except HTTPError as exc:
                result['last_error'] = {'http_status': exc.code,
                                        'retry_after': exc.headers.get('Retry-After') if exc.headers else None}
                save_json(output, result)
                return result
            except (URLError, TimeoutError) as exc:
                result['last_error'] = {'error': type(exc).__name__}
                save_json(output, result)
                return result
            if 'error' in data:
                result['last_error'] = {'api_error': data['error']['code']}
                save_json(output, result)
                return result
            events = matching_events(data['query']['logevents'], titles)
            for record in events:
                state['matched'][str(record['log_id'])] = record
            state['batches'] += 1
            state['cursor'] = data.get('continue')
            save_json(output, result)
            print(f"{day} | batches: {state['batches']} | matching records: {len(state['matched'])}", flush=True)
    save_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-requests', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.max_requests <= 30:
        parser.error('Choose a limit from 1 to 30 requests')
    index = read_json(EVIDENCE / 'phase1_wikipedia_candidates.json')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = collect(index, args.out, args.max_requests)
    matches = {r['dataset_url'] for state in result['days'].values() for r in state['matched'].values()}
    print(f'{len(matches)} titles matched creation metadata. Source status: {result["last_error"]}', flush=True)


if __name__ == '__main__':
    main()
