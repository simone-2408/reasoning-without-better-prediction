"""Screen the shared arXiv and English Wikipedia sources for passage containment."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.profile_benchmarks import date_utc, url_identity

WORD = re.compile(r"[^\W_]+", re.UNICODE)
WIDTH = 5
MIN_SHARED = 20
MIN_CONTAINMENT = 0.50


def shingles(text):
    words = WORD.findall(unicodedata.normalize("NFC", text).casefold())
    return set(zip(*(words[i:] for i in range(WIDTH))))


def rows(path, cutoff, *, fresh):
    import pyarrow.parquet as pq

    columns = ["created", "source", "url", "text"] if fresh else ["date", "category", "url", "untruncated_content"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=64):
        for row in batch.to_pylist():
            timestamp, category, url, text = (row[name] for name in columns)
            if date_utc(timestamp) <= cutoff or not text:
                continue
            if category.startswith("arxiv"):
                yield "arxiv", url, text
            elif category in {"wikipedia", "wikipedia_english"}:
                yield "wikipedia", url, text


def screen_overlap(primary, secondary):
    index = defaultdict(list)
    secondary_docs = []
    scanned = defaultdict(Counter)
    for group, url, text in secondary:
        terms = shingles(text)
        scanned[group]["secondary_rows"] += 1
        doc_id = len(secondary_docs)
        secondary_docs.append((url, len(terms)))
        for term in terms:
            index[(group, term)].append(doc_id)
    matches = []
    for group, url, text in primary:
        scanned[group]["primary_rows"] += 1
        terms = shingles(text)
        counts = Counter(document for term in terms for document in index.get((group, term), ()))
        for secondary_id, common in counts.items():
            secondary_url, secondary_size = secondary_docs[secondary_id]
            containment = common / min(secondary_size, len(terms))
            if common >= MIN_SHARED and containment >= MIN_CONTAINMENT:
                matches.append({
                    "source": group, "primary_url_sha256": hashlib.sha256(url.encode()).hexdigest(),
                    "secondary_url_sha256": hashlib.sha256(secondary_url.encode()).hexdigest(),
                    "same_source_id": url_identity(url) == url_identity(secondary_url),
                    "shared_unique_shingles": common, "shorter_document_containment": containment,
                })
    matches.sort(key=lambda hit: (hit["source"], hit["primary_url_sha256"], hit["secondary_url_sha256"]))
    return scanned, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncheatable", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cutoff = date_utc(args.cutoff)
    scanned, matches = screen_overlap(rows(args.uncheatable, cutoff, fresh=False), rows(args.fresh, cutoff, fresh=True))
    report = {
        "cutoff": cutoff.isoformat(), "shingle_words": WIDTH, "min_shared": MIN_SHARED,
        "min_containment": MIN_CONTAINMENT, "rows_by_source": scanned,
        "flagged_pairs": len(matches), "pairs": matches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Flagged {len(matches)} cross-benchmark pairs at the predeclared screen threshold")


if __name__ == "__main__":
    main()
