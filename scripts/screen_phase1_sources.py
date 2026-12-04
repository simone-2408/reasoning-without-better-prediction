"""Screen bound source snapshots for provenance cues requiring review."""

import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re

from scripts.check_wikipedia_origins import IMPORT_HINT
from scripts.profile_benchmarks import date_utc

WIKIPEDIA_REUSE = re.compile(r'\{\{\s*(?:translated page|copied(?: multi)?|interwiki copy)\b', re.I)
NEWS_CUES = re.compile(
    r'\b(?:first published|originally (?:published|appeared)|republished|edited version|'
    r'with (?:the )?permission|translated (?:by|from)|translation of|in partnership with)\b', re.I,
)


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.pieces = []

    def handle_data(self, data):
        self.pieces.append(data)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def screen_wikipedia(intake, revisions):
    matched = {row['earliest_revision_id']: row for row in intake['sample']
               if row['status'] == 'first_revision_timestamp_matches'}
    records = []
    seen = set()
    for page in revisions['query']['pages']:
        for revision in page['revisions']:
            revision_id = revision['revid']
            record = matched[revision_id]
            if (page['pageid'] != record['page_id'] or revision['parentid'] != 0
                    or revision['timestamp'] != record['verified_earliest_visible_revision']
                    or revision_id in seen):
                raise ValueError(f'Source provenance mismatch at first revision {revision_id}')
            seen.add(revision_id)
            content = revision.get('slots', {}).get('main', {}).get('content')
            status, digest = 'revision_text_unavailable', None
            if content:
                status = 'reuse_cue' if (WIKIPEDIA_REUSE.search(content) or
                                         IMPORT_HINT.search(revision.get('comment', ''))) else 'first_revision_captured'
                digest = sha256(content.encode('utf-8'))
            records.append({'revision_id': revision_id, 'page_id': page['pageid'],
                            'source_url': record['dataset_url'], 'source_wikitext_sha256': digest, 'status': status})
    missing = matched.keys() - seen
    counts = dict(Counter(record['status'] for record in records))
    return {'counts': counts, 'uncaptured_revision_ids': sorted(missing),
            'records': sorted(records, key=lambda record: record['revision_id'])}


def screen_news(inventory, pages, cutoff):
    expected = {record['id']: record for record in inventory['records']}
    if len(pages) != len(expected) or {row['id'] for row in pages} != expected.keys():
        raise ValueError('News snapshot IDs do not match the fixed intake inventory')
    records = []
    for row in pages:
        original = expected[row['id']]
        if any(original[key] != row[key] for key in ('date_gmt', 'link', 'author')):
            raise ValueError(f'News publication metadata changed for {row["id"]}')
        parser = VisibleText()
        content = row['content']['rendered']
        parser.feed(content)
        parser.close()
        cues = sorted({match[0].lower() for match in NEWS_CUES.finditer(' '.join(parser.pieces))})
        pre_cutoff = any(date_utc(row[key] + 'Z') <= cutoff for key in ('date_gmt', 'modified_gmt'))
        status = 'at_or_before_cutoff' if pre_cutoff else 'review_reuse_cues' if cues else 'review_origin_and_rights'
        records.append({
            'id': row['id'], 'source_url': row['link'], 'date_gmt': row['date_gmt'],
            'modified_gmt': row['modified_gmt'], 'source_html_sha256': sha256(content.encode('utf-8')),
            'reuse_cues': cues, 'status': status,
        })
    return {'counts': dict(Counter(record['status'] for record in records)),
            'records': sorted(records, key=lambda record: record['id'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wiki-intake', type=Path, required=True)
    parser.add_argument('--wiki-revisions', type=Path, required=True, nargs='+')
    parser.add_argument('--news-intake', type=Path, required=True)
    parser.add_argument('--news-pages', type=Path, required=True, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    inputs = {}

    def read(path):
        payload = path.read_bytes()
        inputs[path.name] = sha256(payload)
        return json.loads(payload)

    intake = read(args.wiki_intake)
    result = {
        'policy': 'Source capture and reuse cue screen. All candidates still require a provenance and rights review.',
        'cutoff': intake['cutoff'],
        'wikipedia': screen_wikipedia(intake, {'query': {'pages': [
            page for path in args.wiki_revisions for page in read(path)['query']['pages']
        ]}}),
        'news': screen_news(read(args.news_intake), [row for path in args.news_pages for row in read(path)],
                            date_utc(intake['cutoff'])),
        'input_sha256': inputs,
    }
    with args.out.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({domain: result[domain]['counts'] for domain in ('wikipedia', 'news')}))


if __name__ == '__main__':
    main()
