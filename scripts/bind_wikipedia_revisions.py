"""Capture creation revisions in batches and check exact benchmark passage coverage."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from time import sleep
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts.check_wikipedia_origins import API, IMPORT_HINT, ordered_candidates
from scripts.prepare_phase1_corpus import CUTOFF, EVIDENCE, read_json, save_json
from scripts.profile_benchmarks import date_utc, url_identity
from scripts.screen_phase1_sources import WIKIPEDIA_REUSE, sha256

COMMENT_REUSE = re.compile(
    r'\b(?:import(?:ed|ing)?|copi(?:ed|es)|copy(?:ing)?|translat(?:ed|ing|ion)'
    r'|split(?:ting)?|merg(?:ed|ing)|restor(?:ed|ing)|moved\s+from|draft|sandbox'
    r'|recreat(?:ed|ing)|from\s+(?:[a-z]{2}:|[a-z]{2}wiki))\b', re.I
)
WIKITEXT_REUSE = re.compile(
    r'\{\{\s*(?:translated\s+page|copied(?:\s+multi)?|interwiki\s+copy'
    r'|free-content\s+attribution|source-attribution|eb1911|1911|dnb|pd-[a-z0-9-]+'
    r'|incorporates|split\s+from|merged\s+from|wikisource|public\s+domain|danfs)\b', re.I
)


def sources_from_log(creation_log):
    grouped = defaultdict(list)
    for day in creation_log['days'].values():
        for event in day['matched'].values():
            grouped[event['dataset_url']].append(event)
    return {
        url: event
        for url, events in grouped.items() if len(events) == 1
        for event in events
        if event['page_id'] and event['revision_id'] and not event['possible_reuse'] and not event['redirect_creation']
    }


def fetch_revisions(ids):
    params = {
        'action': 'query', 'prop': 'revisions', 'revids': '|'.join(map(str, ids)),
        'rvprop': 'ids|timestamp|comment|content', 'rvslots': 'main', 'maxlag': 5, 'format': 'json',
        'formatversion': 2,
    }
    request = Request(f'{API}?{urlencode(params)}',
                      headers={'User-Agent': 'RLVRResearch/0.1 (public benchmark provenance audit)',
                               'Accept-Encoding': 'gzip'})
    with urlopen(request, timeout=30) as response:
        body = response.read()
        if response.headers.get('Content-Encoding') == 'gzip':
            body = gzip.decompress(body)
    payload = json.loads(body)
    if 'error' in payload:
        raise ValueError(f"Wikipedia API: {payload['error']['code']}")
    return payload


def download_batches(events, existing, destination):
    seen = {rev['revid'] for blob in existing for page in blob['query']['pages'] for rev in page['revisions']}
    ids = sorted({entry['revision_id'] for entry in events.values()} - seen)
    for offset in range(0, len(ids), 45):
        if offset:
            sleep(5)
        batch = ids[offset:offset + 45]
        try:
            payload = fetch_revisions(batch)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            print(f'Wikipedia revision collection stopped: {exc}', flush=True)
            break
        output = destination / f'wikipedia_revisions_{batch[0]}_{batch[-1]}.json'
        save_json(output, payload)
        existing.append(payload)
        print(f'Saved revision response for {len(batch)} requested IDs', flush=True)


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def align_passages(wikitext, benchmark):
    import mwparserfromhell

    tree = mwparserfromhell.parse(wikitext)
    short_desc = ''
    for template in tree.filter_templates(recursive=False):
        if str(template.name).strip().casefold() == 'short description' and template.has(1):
            short_desc = str(template.get(1).value).strip()
            break
    for node in tree.filter_tags(recursive=True):
        if str(node.tag).casefold() in {'ref', 'references', 'gallery', 'table', 'math', 'blockquote'} and tree.contains(node):
            tree.remove(node)
    for link in tree.filter_wikilinks(recursive=True):
        if str(link.title).casefold().startswith(('file:', 'image:', 'category:')) and tree.contains(link):
            tree.remove(link)
    revision_prose = normalize(f'{short_desc} {tree.strip_code(normalize=True, collapse=False)}')
    lines = benchmark.splitlines()
    benchmark_body = normalize('\n'.join(lines[1:]))
    matches = [
        line for raw in lines[1:] if len((line := normalize(raw)).split()) >= 20
        and f' {line} ' in f' {revision_prose} '
    ]
    bench_words = re.findall(r'\w+', benchmark_body.casefold())
    rev_words = re.findall(r'\w+', revision_prose.casefold())
    if len(bench_words) >= 5:
        bench_5 = {tuple(bench_words[i:i + 5]) for i in range(len(bench_words) - 4)}
        rev_5 = {tuple(rev_words[i:i + 5]) for i in range(len(rev_words) - 4)}
        five_gram_containment = round(len(bench_5 & rev_5) / len(bench_5), 6)
    else:
        five_gram_containment = 0.0
    return {
        'full_benchmark_body_exact': bool(benchmark_body and benchmark_body == revision_prose),
        'benchmark_words': len(benchmark_body.split()),
        'matching_words': sum(len(line.split()) for line in matches),
        'five_gram_containment': five_gram_containment,
        'matched_passage_sha256': [sha256(line.encode()) for line in matches],
    }


def summarize_candidates(events, files, corpus, reserved):
    snapshots = {}
    for response in files:
        for page in response['query']['pages']:
            for entry in page['revisions']:
                snapshots[entry['revid']] = (page, entry)
    results = []
    for url, event in sorted(events.items()):
        record = {**event, 'status': 'uncaptured', 'reserved_validation': url_identity(url) in reserved}
        results.append(record)
        if event['revision_id'] not in snapshots:
            continue
        page, rev = snapshots[event['revision_id']]
        if (page['pageid'], page['ns'], rev['timestamp'], rev['parentid']) != (
            event['page_id'], 0, event['timestamp'], 0
        ):
            record['status'] = 'identity_or_parent_mismatch'
            continue
        text = rev.get('slots', {}).get('main', {}).get('content')
        if not text:
            record['status'] = 'revision_text_unavailable'
            continue
        comment = rev.get('comment', '').split("Created page with '", 1)[0]
        if (WIKIPEDIA_REUSE.search(text) or WIKITEXT_REUSE.search(text)
                or IMPORT_HINT.search(comment) or COMMENT_REUSE.search(comment)
                or text.lstrip().casefold().startswith('#redirect')):
            record['status'] = 'reuse_or_redirect_cue'
            continue
        benchmark = corpus[url]
        record.update(status='revision_bound', page_title=page.get('title', ''),
                      revision_sha256=sha256(text.encode()), benchmark_text_sha256=sha256(benchmark.encode()),
                      **align_passages(text, benchmark))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--creation-log', type=Path, required=True)
    parser.add_argument('--capture-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    events = sources_from_log(read_json(args.creation_log))
    paths = sorted(args.capture_dir.glob('wikipedia_revisions_*.json'))
    legacy = args.capture_dir / 'rlvr-wiki-first-revids-20261201.json'
    if legacy.is_file():
        paths.insert(0, legacy)
    captures = [read_json(path) for path in paths]
    if args.download:
        download_batches(events, captures, args.capture_dir)
    registry = read_json(EVIDENCE / 'phase1_wikipedia_candidates.json')
    hashes = {entry['url']: entry['benchmark_text_sha256'] for entry in registry['candidates']}
    corpus = {
        row['url']: row['content'] for row in ordered_candidates(args.parquet, date_utc(CUTOFF), include_content=True)
        if row['url'] in events
    }
    if corpus.keys() != events.keys() or any(sha256(text.encode()) != hashes[url] for url, text in corpus.items()):
        raise ValueError('Benchmark bytes differ from the pinned candidate registry')
    reserved = {url_identity(row['dataset_url']) for row in read_json(EVIDENCE / 'wikipedia_origin_sample.json')['sample']
                if row['status'] == 'first_revision_timestamp_matches'}
    records = summarize_candidates(events, captures, corpus, reserved)
    final = [record for record in records if not record['reserved_validation']]
    save_json(args.out, {
        'source': 'MediaWiki creation log and first revision content',
        'policy': 'Revision-bound exact matching is evidence for provenance review.',
        'records': records, 'counts_outside_validation': dict(Counter(record['status'] for record in final)),
        'full_exact_outside_validation': sum(record.get('full_benchmark_body_exact', False) for record in final),
        'at_least_80_matching_words_outside_validation': sum(record.get('matching_words', 0) >= 80 for record in final),
        'at_least_85pct_5gram_outside_validation': sum(
            record.get('five_gram_containment', 0.0) >= 0.85 for record in final
        ),
    })
    print(read_json(args.out)['counts_outside_validation'])


if __name__ == '__main__':
    main()
