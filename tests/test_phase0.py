import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.audit_sources import json_sha256
from scripts.check_wikipedia_origins import check_origin
from scripts.profile_benchmarks import date_utc, normalized_hash, profile, url_identity
from scripts.screen_benchmark_overlap import screen_overlap

ROOT = Path(__file__).resolve().parents[1]


class PhaseZeroTests(unittest.TestCase):
    def test_revision_and_weight_identity(self):
        pins = json.loads((ROOT / "configs/sources.json").read_text())
        audit = json.loads((ROOT / "evidence/source_audit.json").read_text())
        self.assertEqual(set(pins["checkpoint_order"]), set(pins["checkpoints"]))
        snapshots = audit["checkpoints"]
        for name, revision in pins["checkpoints"].items():
            snapshot = snapshots[name]
            self.assertEqual(snapshot["revision"], revision)
            self.assertEqual(snapshot["weights_bytes"], sum(x["size"] for x in snapshot["weight_objects"].values()))
        self.assertEqual(snapshots["main_snapshot"]["weight_objects"], snapshots["rl-mopd_249"]["weight_objects"])
        self.assertEqual(snapshots["mid_2_47684"]["file_sha256"]["tokenizer.json"],
                         snapshots["rl_math1"]["file_sha256"]["tokenizer.json"])
        self.assertNotEqual(snapshots["mid_2_47684"]["config"]["rope_parameters"],
                            snapshots["rl_math1"]["config"]["rope_parameters"])

    def test_normalization_and_identifiers(self):
        self.assertEqual(json_sha256({"a": 1, "b": 2}), json_sha256({"b": 2, "a": 1}))
        self.assertEqual(normalized_hash("\tCafe\u0301\n x"), normalized_hash("Caf\u00e9 x"))
        self.assertEqual(url_identity("https://arxiv.org/abs/2610.12345v1"),
                         url_identity("https://arxiv.org/pdf/2610.12345v2.pdf"))
        self.assertEqual(url_identity("https://en.wikipedia.org/wiki/Test_Page?oldid=18"),
                         url_identity("https://en.wikipedia.org/w/index.php?title=Test%20Page&oldid=19"))
        with self.assertRaises(ValueError):
            date_utc("2026-09-19T00:00:00")

    def test_profile_requires_strict_cutoff_and_checks_raw_content(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.parquet"
            pq.write_table(pa.Table.from_pydict({
                "category": ["test", "test"],
                "date": ["2026-09-19T00:00:00Z", "2026-09-19T00:00:01Z"],
                "url": ["https://example.org/older", "https://example.org/newer"],
                "content": ["alpha", "beta"],
                "untruncated_content": ["alpha full", "beta full"],
            }), path)
            stats, urls, hashes = profile(path, date_utc("2026-09-19T00:00:00Z"), fresh=False)
        self.assertEqual(stats["groups"]["test"]["rows_strictly_after_cutoff"], 1)
        self.assertEqual(urls, {url_identity("https://example.org/newer")})
        self.assertEqual(hashes, {normalized_hash("beta"), normalized_hash("beta full")})

    def test_passage_overlap_detects_contained_excerpt(self):
        excerpt = " ".join(f"term{i}" for i in range(32))
        primary = [("arxiv", "primary", f"Introduction and supporting text {excerpt} Further results follow")]
        secondary = [("arxiv", "secondary", excerpt), ("wikipedia", "unmatched group", excerpt)]
        counts, matches = screen_overlap(primary, secondary)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["shorter_document_containment"], 1.0)
        self.assertEqual(counts["wikipedia"]["secondary_rows"], 1)

    def test_wikipedia_origin_excludes_cutoff_and_flags_reuse(self):
        row = {"url": "https://en.wikipedia.org/wiki/Test_Page", "date": "2026-09-20T00:00:00Z"}
        revision = {"revid": 99, "parentid": 0, "timestamp": row["date"], "comment": "Created page"}
        page = {"pageid": 17, "ns": 0, "revisions": [revision]}
        cutoff = date_utc("2026-09-19T00:00:00Z")
        known = check_origin(row, cutoff, lookup=lambda title: page)
        self.assertEqual(known["status"], "first_revision_timestamp_matches")
        self.assertTrue(known["evidence_url"].endswith("oldid=99"))
        revision["comment"] = "Copied from another article"
        self.assertEqual(check_origin(row, cutoff, lookup=lambda title: page)["status"], "possible_reused_content")
        revision["timestamp"] = cutoff.isoformat()
        self.assertEqual(check_origin(row, cutoff, lookup=lambda title: page)["status"], "before_or_at_cutoff")


if __name__ == "__main__":
    unittest.main()
