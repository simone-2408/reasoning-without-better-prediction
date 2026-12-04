"""Adjudicate archived Phase I primary-domain captures into reviewed JSONL and digest-only evidence."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html as htmllib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from lxml import html as lhtml

from scripts.check_wikipedia_origins import ordered_candidates
from scripts.prepare_phase1_corpus import CUTOFF, EVIDENCE, read_json, save_json
from scripts.profile_benchmarks import date_utc, url_identity
from scripts.screen_phase1_sources import sha256

UPPER_BOUND = '2026-12-01T00:00:00+00:00'
WIKI_MIN_5GRAM = 0.85
EFF_MIN_WORDS = 250

WIKI_LICENSE = 'CC-BY-SA-4.0'
WIKI_LICENSE_URL = (
    'https://en.wikipedia.org/wiki/'
    'Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License'
)
GV_LICENSE = 'CC-BY-3.0'
GV_LICENSE_URL = 'https://globalvoices.org/about/global-voices-attribution-policy/'
EFF_LICENSE = 'CC-BY-4.0'
EFF_LICENSE_URL = 'https://www.eff.org/copyright'

GV_EXCLUDED_AUTHORS = {
    'Aos Fatos', 'Connectas', 'Cool Earth', 'Dialogue Earth', 'EngageMedia',
    'Exile Hub', 'Forus', 'Global Voices Announcements', 'Hong Kong Free Press',
    'Incubator for Media Education and Development (iMEdD)', 'Istinomer',
    'Peace News', 'Prachatai', 'ProBox', 'Ranking Digital Rights',
    'The Hague Institute for Innovation of Law (HiiL)', 'The New Arab',
    'Uncloseted Media',
}
# Verified external prior publication / partner republications under individual or guest accounts.
GV_EXPLICIT_EXCL_IDS = {
    858429: 'prior_publication_future_forward_australia',
    859117: 'prior_publication_eff_2026_04_30',
    859567: 'prior_publication_runrunes',
    859855: 'adapts_prior_german_ejo_article',
    861243: 'dialogue_earth_partner_piece',
}
# Named authors for Global Voices commissioned Spotlight essays published under Guest Contributor.
GV_GUEST_AUTHORS = {
    858991: 'Matei Vrabie and Calin Georgia',
    859114: 'Alli Armijo',
    859530: 'Nikola Pisarev',
    859633: 'Jalal Abukhater',
    859639: 'Grace Kobare',
    860908: 'Fatima Zahra Yahaya',
}

GV_REPUB_RE = re.compile(
    r'content[\s-]+sharing\s+agreement|content\s+partnership\s+agreement|media\s+partnership\s+agreement'
    r'|originally\s+(?:published|appeared)|first\s+(?:published|appeared)'
    r'|republished\s+(?:here|on\s+global\s+voices|by\s+global\s+voices)'
    r'|edited\s+version\s+is\s+(?:being\s+)?republished|digital\s+spark\s+granting\s+scheme',
    re.I,
)
GV_BOILERPLATE_START = re.compile(
    r'^(?:This\s+(?:post|piece|story)\s+(?:by\s+.+?\s+)?is\s+(?:also\s+)?part\s+of\s+(?:Global\s+Voices|Undertones)'
    r'|This\s+post\s+is\s+by\s+.+?\.?\s+It\s+is\s+also\s+part\s+of\s+Global\s+Voices'
    r'|Read\s+our\s+special\s+coverage\b'
    r'|By\s+[A-Z][^\n]{1,80}$'
    r'|Editorial\s+note:\s+)',
    re.I,
)
GV_BOILERPLATE_END = re.compile(
    r'^(?:Read\s+more:|You\s+can\s+listen\s+to\s+an\s+audio\s+version|View\s+this\s+post\s+on\s+Instagram)',
    re.I,
)
GV_INLINE_CAPTION = re.compile(
    r'^[^.]{0,120}\.\s+Photograph\s+by\s+[^.]{1,80}\.\s+Used\s+with\s+permission\.\s*',
    re.I,
)

EFF_SKIP_TITLE = re.compile(
    r'podcast|merch\s+guide|donation|donate|free\s+match|giving\s+tuesday|fund\s+the\s+fight'
    r'|eff\s+live|webinar|livestream|awards\s+ceremony|join\s+us\s+at|shop\s+eff|effector\b|daf\s+day',
    re.I,
)
EFF_REPUB_RE = re.compile(
    r'originally\s+(?:published|appeared)|first\s+(?:published|appeared)|republished|cross-?posted'
    r'|reprinted|permission\s+of|translated\s+(?:by|from)|guest\s+post|not\s+original\s+to\s+eff',
    re.I,
)


def to_utc_z(value):
    normalized = re.sub(r'([+-]\d{2})(\d{2})$', r'\1:\2', value.strip())
    return date_utc(normalized).astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def extract_gv_prose(rendered_html):
    doc = lhtml.fromstring(f'<div>{rendered_html}</div>')
    for xpath in (
        './/figure', './/figcaption', './/script', './/style', './/iframe',
        './/*[contains(concat(" ", normalize-space(@class), " "), " wp-caption ")]',
        './/*[contains(concat(" ", normalize-space(@class), " "), " wp-block-image ")]',
        './/*[contains(concat(" ", normalize-space(@class), " "), " wp-block-embed ")]',
        './/*[contains(concat(" ", normalize-space(@class), " "), " gallery-caption ")]',
        './/*[contains(concat(" ", normalize-space(@class), " "), " gv-embed ")]',
        './/blockquote[contains(@class,"instagram-media") or contains(@class,"twitter-tweet")]',
    ):
        for element in doc.xpath(xpath):
            element.drop_tree()
    paragraphs = []
    for element in doc.xpath('.//p | .//h2 | .//h3 | .//h4 | .//blockquote | .//li'):
        if element.tag == 'p' and element.getparent() is not None and element.getparent().tag == 'blockquote':
            continue
        text = ' '.join(element.text_content().split())
        if text:
            paragraphs.append(text)
    return paragraphs


def clean_gv_paragraphs(paragraphs):
    cleaned = []
    for index, text in enumerate(paragraphs):
        if index < 2 and GV_BOILERPLATE_START.match(text):
            continue
        if GV_BOILERPLATE_END.match(text):
            continue
        if text.strip() in {'View this post on Instagram', 'A post shared by'}:
            continue
        text = GV_INLINE_CAPTION.sub('', text).strip()
        if text:
            cleaned.append(text)
    return cleaned


def extract_eff_prose(body_html):
    if not body_html:
        return []
    doc = lhtml.fromstring(body_html)
    for xpath in (
        './/figure', './/figcaption', './/script', './/style', './/iframe', './/aside',
        './/*[contains(@class,"caption")]', './/*[contains(@class,"donate")]',
        './/*[contains(@class,"callout")]', './/*[contains(@class,"podcast")]',
    ):
        for element in doc.xpath(xpath):
            element.drop_tree()
    paragraphs = []
    for element in doc.xpath('.//p | .//h2 | .//h3 | .//h4 | .//blockquote | .//li'):
        if element.tag == 'p' and element.getparent() is not None and element.getparent().tag in {'blockquote', 'li'}:
            continue
        text = ' '.join(element.text_content().split())
        if text:
            paragraphs.append(text)
    return paragraphs


def adjudicate_wikipedia(parquet_path, binding_path, cutoff):
    profile = read_json(EVIDENCE / 'benchmark_profile.json')['uncheatable']
    digest = hashlib.sha256()
    with parquet_path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    if digest.hexdigest() != profile['parquet_sha256']:
        raise ValueError('UncheatableEval Parquet SHA-256 differs from pinned benchmark profile')

    registry = read_json(EVIDENCE / 'phase1_wikipedia_candidates.json')
    expected_hashes = {entry['url']: entry['benchmark_text_sha256'] for entry in registry['candidates']}
    crawled_at = {entry['url']: entry['benchmark_crawled_at'] for entry in registry['candidates']}
    corpus = {
        row['url']: row['content']
        for row in ordered_candidates(parquet_path, cutoff, include_content=True)
        if row['url'] in expected_hashes
    }
    if corpus.keys() != expected_hashes.keys() or any(
        sha256(text.encode('utf-8')) != expected_hashes[url] for url, text in corpus.items()
    ):
        raise ValueError('Wikipedia benchmark text bytes differ from phase1_wikipedia_candidates.json')

    binding = read_json(binding_path)
    by_url = {record['dataset_url']: record for record in binding['records']}
    reserved = {
        url_identity(row['dataset_url'])
        for row in read_json(EVIDENCE / 'wikipedia_origin_sample.json')['sample']
        if row['status'] == 'first_revision_timestamp_matches'
    }

    reviewed_rows = []
    evidence_records = []
    counts = Counter()

    for index, candidate in enumerate(registry['candidates']):
        url = candidate['url']
        rec = by_url.get(url)
        doc_id = f"wiki-{rec['page_id']}" if rec and rec.get('page_id') else f'wiki-cand-{index:03d}'
        if url_identity(url) in reserved:
            reason = 'reserved_validation'
        elif rec is None:
            reason = 'unmatched_in_creation_log'
        elif rec['status'] != 'revision_bound':
            reason = rec['status']
        elif date_utc(rec['timestamp']) <= cutoff:
            reason = 'at_or_before_cutoff'
        elif rec.get('five_gram_containment', 0.0) < WIKI_MIN_5GRAM:
            reason = 'below_first_revision_containment_floor'
        else:
            reason = None

        if reason is not None:
            counts[f'excluded:{reason}'] += 1
            reviewed_rows.append({
                'id': doc_id, 'domain': 'wikipedia_english', 'provenance_status': 'excluded',
                'exclusion_reason': reason, 'source_url': url,
            })
            evidence_records.append({
                'id': doc_id, 'source_url': url, 'status': 'excluded', 'reason': reason,
                'revision_id': rec.get('revision_id') if rec else None,
                'five_gram_containment': rec.get('five_gram_containment') if rec else None,
            })
            continue

        text = corpus[url]
        title = rec.get('page_title') or text.splitlines()[0].strip()
        counts['verified'] += 1
        reviewed_rows.append({
            'id': doc_id,
            'domain': 'wikipedia_english',
            'source_cluster': f"enwiki:{rec['page_id']}",
            'source_url': url,
            'source_revision': f"enwiki-rev-{rec['revision_id']}",
            'publication_date': to_utc_z(rec['timestamp']),
            'publication_evidence': f"https://en.wikipedia.org/w/index.php?oldid={rec['revision_id']}",
            'license': WIKI_LICENSE,
            'license_evidence': WIKI_LICENSE_URL,
            'attribution': f'Wikipedia contributors, {title}',
            'text': text,
            'provenance_status': 'verified',
        })
        evidence_records.append({
            'id': doc_id, 'source_url': url, 'page_id': rec['page_id'], 'revision_id': rec['revision_id'],
            'publication_date': to_utc_z(rec['timestamp']), 'benchmark_crawled_at': crawled_at[url],
            'revision_sha256': rec['revision_sha256'], 'benchmark_text_sha256': rec['benchmark_text_sha256'],
            'five_gram_containment': rec['five_gram_containment'], 'benchmark_words': rec['benchmark_words'],
            'status': 'verified',
        })

    evidence = {
        'kind': 'phase1_wikipedia_adjudication',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'cutoff': CUTOFF,
        'dataset_revision': registry['revision'],
        'parquet_sha256': registry['parquet_sha256'],
        'candidate_count': len(registry['candidates']),
        'first_revision_5gram_floor': WIKI_MIN_5GRAM,
        'counts': dict(counts),
        'records': evidence_records,
    }
    return reviewed_rows, evidence


def adjudicate_global_voices(capture_dir, cutoff, upper):
    posts = (
        read_json(capture_dir / 'rlvr-gv-posts-20261201-1.json')
        + read_json(capture_dir / 'rlvr-gv-posts-20261201-2.json')
    )
    baseline = {row['id']: row['source_html_sha256'] for row in read_json(EVIDENCE / 'phase1_source_screen.json')['news']['records']}
    if {row['id'] for row in posts} != baseline.keys():
        raise ValueError('Global Voices capture IDs differ from phase1_source_screen.json')
    for row in posts:
        if sha256(row['content']['rendered'].encode('utf-8')) != baseline[row['id']]:
            raise ValueError(f"Global Voices content digest mismatch for {row['id']}")

    html_audit = read_json(capture_dir / 'gv_html_audit.json')
    translations = read_json(capture_dir / 'gv_translation_origins.json')

    reviewed_rows = []
    evidence_records = []
    counts = Counter()

    for post in sorted(posts, key=lambda item: item['id']):
        pid = post['id']
        doc_id = f'gv-{pid}'
        date_z = to_utc_z(post['date_gmt'] + 'Z')
        mod_z = to_utc_z(post['modified_gmt'] + 'Z')
        reason = None
        audit_row = html_audit.get(str(pid))
        trans_row = translations.get(str(pid))

        if date_utc(date_z) <= cutoff or date_utc(mod_z) <= cutoff or date_utc(date_z) >= upper:
            reason = 'outside_window_or_pre_cutoff'
        elif not audit_row or 'error' in audit_row:
            reason = 'missing_html_audit'
        elif not any('creativecommons.org/licenses/by/3.0' in link for link in audit_row.get('cc_links', [])):
            reason = 'missing_cc_by_3_0_notice'
        elif (audit_row.get('meta_author') or '') in GV_EXCLUDED_AUTHORS:
            reason = 'excluded_partner_or_org_author'
        elif pid in GV_EXPLICIT_EXCL_IDS:
            reason = GV_EXPLICIT_EXCL_IDS[pid]
        elif 222 in post.get('categories', []):
            reason = 'announcement_category'
        elif trans_row and not trans_row.get('original_after_cutoff'):
            reason = 'translated_from_pre_cutoff_gv_post'
        else:
            raw_paras = extract_gv_prose(post['content']['rendered'])
            if GV_REPUB_RE.search('\n'.join(raw_paras)):
                reason = 'content_sharing_or_republication_cue'

        if reason is not None:
            counts[f'excluded:{reason}'] += 1
            reviewed_rows.append({
                'id': doc_id, 'domain': 'open_news', 'provenance_status': 'excluded',
                'exclusion_reason': reason, 'source_url': post['link'],
            })
            evidence_records.append({
                'id': doc_id, 'outlet': 'Global Voices', 'source_url': post['link'],
                'date_gmt': date_z, 'modified_gmt': mod_z, 'status': 'excluded', 'reason': reason,
                'meta_author': audit_row.get('meta_author') if audit_row else None,
            })
            continue

        clean_paras = clean_gv_paragraphs(raw_paras)
        title = ' '.join(htmllib.unescape(post['title']['rendered']).split())
        text = title + '\n\n' + '\n\n'.join(clean_paras)
        meta_author = audit_row['meta_author'].strip()
        if meta_author == 'Guest Contributor':
            if pid not in GV_GUEST_AUTHORS:
                raise ValueError(f'Unresolved Guest Contributor byline for GV post {pid}')
            author_name = GV_GUEST_AUTHORS[pid]
        else:
            author_name = meta_author

        pub_date = date_z
        if trans_row and trans_row.get('original_published_utc'):
            orig_z = to_utc_z(trans_row['original_published_utc'])
            if date_utc(orig_z) < date_utc(pub_date):
                pub_date = orig_z
            if trans_row.get('translator'):
                author_name = f"{author_name} (translated by {trans_row['translator']})"

        counts['verified'] += 1
        reviewed_rows.append({
            'id': doc_id,
            'domain': 'open_news',
            'source_cluster': f'globalvoices:{pid}',
            'source_url': post['link'],
            'source_revision': f'gv-post-{pid}-mod-{mod_z}',
            'publication_date': pub_date,
            'publication_evidence': post['link'],
            'license': GV_LICENSE,
            'license_evidence': GV_LICENSE_URL,
            'attribution': f'{author_name}, Global Voices',
            'text': text,
            'provenance_status': 'verified',
        })
        evidence_records.append({
            'id': doc_id, 'outlet': 'Global Voices', 'source_url': post['link'],
            'publication_date': pub_date, 'en_date_gmt': date_z, 'modified_gmt': mod_z,
            'source_html_sha256': baseline[pid], 'text_sha256': sha256(text.encode('utf-8')),
            'words': len(text.split()), 'attribution': f'{author_name}, Global Voices',
            'original_gv_url': trans_row.get('original_url') if trans_row else None,
            'license': GV_LICENSE, 'status': 'verified',
        })

    return reviewed_rows, evidence_records, dict(counts)


def adjudicate_eff(capture_path, cutoff, upper):
    payload = read_json(capture_path)
    reviewed_rows = []
    evidence_records = []
    counts = Counter()

    for rec in sorted(payload['records'], key=lambda item: item['url']):
        slug = urlsplit(rec['url']).path.rstrip('/').split('/')[-1]
        doc_id = f'eff-{slug}'
        if 'error' in rec or not rec.get('published_time'):
            counts['excluded:capture_or_timestamp_missing'] += 1
            continue
        pub_z = to_utc_z(rec['published_time'])
        mod_z = to_utc_z(rec['modified_time']) if rec.get('modified_time') else pub_z
        if not (cutoff < date_utc(pub_z) < upper):
            counts['excluded:outside_window'] += 1
            continue

        title = ' '.join(rec.get('title', '').split())
        author = (rec.get('meta_author') or '').strip()
        byline = rec.get('byline') or ''
        paras = extract_eff_prose(rec.get('body_html', ''))
        text = title + '\n\n' + '\n\n'.join(paras)
        words = len(text.split())

        reason = None
        if date_utc(mod_z) <= cutoff:
            reason = 'modified_at_or_before_cutoff'
        elif not author or 'guest' in author.casefold() or 'guest author' in byline.casefold():
            reason = 'guest_or_missing_author'
        elif '/copyright' not in rec.get('cc_links', []):
            reason = 'missing_copyright_policy_link'
        elif EFF_SKIP_TITLE.search(title):
            reason = 'podcast_promo_or_digest'
        elif EFF_REPUB_RE.search(text):
            reason = 'republication_or_guest_cue'
        elif words < EFF_MIN_WORDS:
            reason = 'below_min_word_count'

        if reason is not None:
            counts[f'excluded:{reason}'] += 1
            reviewed_rows.append({
                'id': doc_id, 'domain': 'open_news', 'provenance_status': 'excluded',
                'exclusion_reason': reason, 'source_url': rec['url'],
            })
            evidence_records.append({
                'id': doc_id, 'outlet': 'EFF Deeplinks', 'source_url': rec['url'],
                'publication_date': pub_z, 'words': words, 'status': 'excluded', 'reason': reason,
            })
            continue

        counts['verified'] += 1
        reviewed_rows.append({
            'id': doc_id,
            'domain': 'open_news',
            'source_cluster': f'eff:{slug}',
            'source_url': rec['url'],
            'source_revision': f"eff-html-{rec['source_html_sha256'][:12]}-mod-{mod_z}",
            'publication_date': pub_z,
            'publication_evidence': rec['url'],
            'license': EFF_LICENSE,
            'license_evidence': EFF_LICENSE_URL,
            'attribution': f'{author}, Electronic Frontier Foundation',
            'text': text,
            'provenance_status': 'verified',
        })
        evidence_records.append({
            'id': doc_id, 'outlet': 'EFF Deeplinks', 'source_url': rec['url'],
            'publication_date': pub_z, 'modified_utc': mod_z,
            'source_html_sha256': rec['source_html_sha256'], 'text_sha256': sha256(text.encode('utf-8')),
            'words': words, 'attribution': f'{author}, Electronic Frontier Foundation',
            'license': EFF_LICENSE, 'status': 'verified',
        })

    return reviewed_rows, evidence_records, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--capture-dir', type=Path, required=True)
    parser.add_argument('--out-reviewed', type=Path, required=True)
    parser.add_argument('--out-wiki-evidence', type=Path, default=EVIDENCE / 'phase1_wikipedia_adjudication.json')
    parser.add_argument('--out-news-evidence', type=Path, default=EVIDENCE / 'phase1_open_news_adjudication.json')
    args = parser.parse_args()

    cutoff = date_utc(CUTOFF)
    upper = date_utc(UPPER_BOUND)

    wiki_rows, wiki_evidence = adjudicate_wikipedia(
        args.parquet, args.capture_dir / 'wikipedia_exact_binding.json', cutoff
    )
    gv_rows, gv_evidence, gv_counts = adjudicate_global_voices(args.capture_dir, cutoff, upper)
    eff_rows, eff_evidence, eff_counts = adjudicate_eff(
        args.capture_dir / 'eff_deeplinks_20261201.json', cutoff, upper
    )

    all_rows = wiki_rows + gv_rows + eff_rows
    args.out_reviewed.parent.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in all_rows).encode('utf-8')
    args.out_reviewed.write_bytes(payload)

    news_evidence = {
        'kind': 'phase1_open_news_adjudication',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'window': {'after': CUTOFF, 'before': UPPER_BOUND},
        'policy': (
            'Original post-cutoff CC-BY English reporting from Global Voices (CC-BY-3.0) '
            'supplemented by EFF Deeplinks (CC-BY-4.0) over the identical Sept 19–Nov 30 window.'
        ),
        'reviewed_jsonl_sha256': sha256(payload),
        'outlets': {
            'global_voices': {'license': GV_LICENSE, 'license_evidence': GV_LICENSE_URL, 'counts': gv_counts},
            'eff_deeplinks': {'license': EFF_LICENSE, 'license_evidence': EFF_LICENSE_URL, 'counts': eff_counts},
        },
        'total_verified_open_news': gv_counts.get('verified', 0) + eff_counts.get('verified', 0),
        'records': gv_evidence + eff_evidence,
    }
    wiki_evidence['reviewed_jsonl_sha256'] = sha256(payload)
    save_json(args.out_wiki_evidence, wiki_evidence)
    save_json(args.out_news_evidence, news_evidence)

    print(json.dumps({
        'wikipedia_verified': wiki_evidence['counts'].get('verified', 0),
        'global_voices_verified': gv_counts.get('verified', 0),
        'eff_deeplinks_verified': eff_counts.get('verified', 0),
        'open_news_verified': news_evidence['total_verified_open_news'],
        'reviewed_jsonl_sha256': sha256(payload),
    }, indent=2))


if __name__ == '__main__':
    main()
