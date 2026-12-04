"""Profile the pinned Parquet snapshots and screen cross-benchmark exact overlap."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ARXIV_ID = re.compile(r"/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$")


def normalized_hash(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode()).digest()


def url_identity(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    path = unquote(parts.path).rstrip("/")
    arxiv = ARXIV_ID.search(path)
    if host in {"arxiv.org", "www.arxiv.org"} and arxiv:
        return f"arxiv:{arxiv[1]}"
    if host.endswith(".wikipedia.org"):
        page = path.removeprefix("/wiki/") if path.startswith("/wiki/") else ""
        if path == "/w/index.php":
            page = parse_qs(parts.query).get("title", [""])[0]
        if page:
            title = unicodedata.normalize("NFC", " ".join(page.replace("_", " ").split()))
            return f"{host}:{title}"
    return f"{host}{path}?{parts.query}"


def date_utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError(f"Date lacks timezone: {value}")
    return parsed


def profile(path, cutoff, *, fresh):
    import pyarrow.parquet as pq

    group, date, content = ("source", "created", "text") if fresh else ("category", "date", "content")
    full = [] if fresh else ["untruncated_content"]
    parquet = pq.ParquetFile(path)
    groups = defaultdict(list)
    eligible_urls, eligible_hashes = set(), set()
    for batch in parquet.iter_batches(columns=[group, date, "url", content, *full], batch_size=128):
        for row in batch.to_pylist():
            timestamp = date_utc(row[date])
            text = row[content]
            groups[row[group]].append((timestamp, len(text.encode("utf-8"))))
            if timestamp > cutoff:
                eligible_urls.add(url_identity(row["url"]))
                eligible_hashes.add(normalized_hash(text))
                if full and row[full[0]]:
                    eligible_hashes.add(normalized_hash(row[full[0]]))
    summary = {}
    for name, rows in sorted(groups.items()):
        dates, byte_counts = zip(*rows)
        summary[name] = {
            "rows": len(rows),
            "min_reported_date": min(dates).isoformat(),
            "max_reported_date": max(dates).isoformat(),
            "rows_strictly_after_cutoff": sum(d > cutoff for d in dates),
            "content_bytes": sum(byte_counts),
        }
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return {
        "parquet_sha256": digest.hexdigest(), "schema": parquet.schema.names, "groups": summary,
    }, eligible_urls, eligible_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncheatable", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cutoff = date_utc(args.cutoff)
    primary, primary_urls, primary_hashes = profile(args.uncheatable, cutoff, fresh=False)
    secondary, secondary_urls, secondary_hashes = profile(args.fresh, cutoff, fresh=True)
    output = {
        "cutoff": cutoff.isoformat(),
        "date_basis": "Dataset-reported dates. Eligibility requires independent source verification.",
        "uncheatable": primary, "fresh": secondary,
        "cross_benchmark": {
            "shared_canonical_source_ids": len(primary_urls & secondary_urls),
            "shared_normalized_text_hashes": len(primary_hashes & secondary_hashes),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["cross_benchmark"]))


if __name__ == "__main__":
    main()
