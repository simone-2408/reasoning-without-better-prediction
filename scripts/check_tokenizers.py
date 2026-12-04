"""Check real K2 tokenizer artifacts with synthetic text only."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, __version__ as tokenizers_version

from scripts.audit_sources import fetch

ROOT = Path(__file__).resolve().parents[1]
PROBES = {
    "plain_prose": "A short English paragraph with punctuation. Does it round-trip?",
    "outer_spaces": "  Start and end with spaces.  ",
    "line_endings": "\nFirst line\r\n\tIndentation and trailing\n",
    "mixed_scripts": "Caf\u00e9; Cafe\u0301; Ελληνικά; 中文; العربية; 🧪𐍈",
    "zero_widths_and_null": "zero\u200dwidth\u200bcharacters\u0000",
    "code": "for idx in range(10):\n    print(idx)",
    "math": "1/3 + 2/3 = 1. LaTeX: \\sqrt{x^2}",
    "unicode_punctuation": "E\u2003M\u00a0dash—en–dash, curly ‘quotes’ and em-dots…",
    "url": "https://example.org/a?b=c#d",
}
SNAPSHOTS = ("pretrain_600000", "mid_1_75000", "mid_2_47684", "rl_math1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads((ROOT / "evidence/source_audit.json").read_text())
    model = evidence["model"]
    tokenizers = {}
    for name in SNAPSHOTS:
        entry = evidence["checkpoints"][name]
        content = fetch(f"https://huggingface.co/{model}/raw/{entry['revision']}/tokenizer.json")
        if hashlib.sha256(content).hexdigest() != entry["file_sha256"]["tokenizer.json"]:
            raise ValueError(f"Tokenizer digest mismatch for {name}")
        tokenizers[name] = Tokenizer.from_str(content.decode())
    canonical = tokenizers["mid_2_47684"]
    canonical_ids = [canonical.encode(text, add_special_tokens=False).ids for text in PROBES.values()]
    results = {}
    for name, tokenizer in tokenizers.items():
        probes = [tokenizer.encode(text, add_special_tokens=False).ids for text in PROBES.values()]
        roundtrip_failures = [
            label for (label, text), ids in zip(PROBES.items(), probes)
            if tokenizer.decode(ids, skip_special_tokens=False) != text
        ]
        results[name] = {
            "core_vocabulary_ids_match": tokenizer.get_vocab(with_added_tokens=False) == canonical.get_vocab(with_added_tokens=False),
            "full_vocabulary_ids_match": tokenizer.get_vocab() == canonical.get_vocab(),
            "ordinary_probe_id_matches": sum(a == b for a, b in zip(probes, canonical_ids)),
            "ordinary_probe_exact_roundtrips": len(PROBES) - len(roundtrip_failures),
            "roundtrip_failures": roundtrip_failures,
            "added_token_count": len(tokenizer.get_added_tokens_decoder()),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"tokenizers_version": tokenizers_version, "ordinary_probes": len(PROBES), "snapshots": results}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
