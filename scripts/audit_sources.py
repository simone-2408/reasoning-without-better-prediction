"""Verify pinned public source metadata without downloading weights or importing model code."""

import argparse
import concurrent.futures
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"
MAX_BYTES = 16 * 1024**2
STATIC_FILES = {
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "configuration_k2_horizon.py", "modeling_k2_horizon.py",
    "model.safetensors.index.json", "conversion_progress.json",
}
ARCH_KEYS = (
    "architectures", "model_type", "vocab_size", "tie_word_embeddings", "hidden_size",
    "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "num_experts", "bos_token_id", "eos_token_id", "pad_token_id",
    "max_position_embeddings", "rope_parameters", "transformers_version", "auto_map",
)


def fetch(url):
    request = Request(url, headers={"User-Agent": "rlvr-provenance-audit/1.0"})
    with urlopen(request, timeout=30) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"Metadata limit exceeded for {url}")
    return data


def get_json(url):
    return json.loads(fetch(url))


def json_sha256(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hub_record(repo_type, repo, revision=None):
    url = f"{HUB}/api/{repo_type}/{repo}"
    if revision:
        url += f"/revision/{revision}"
    result = get_json(url)
    if revision and result["sha"] != revision:
        raise ValueError(f"Unexpected revision returned by {url}")
    return result


def checkpoint(repo, revision):
    record = hub_record("models", repo, revision)
    available = {file["rfilename"] for file in record["siblings"]}
    files = {
        name: fetch(f"{HUB}/{repo}/raw/{revision}/{name}")
        for name in sorted(available & STATIC_FILES)
    }
    config = json.loads(files["config.json"])
    tokenizer_config = json.loads(files["tokenizer_config.json"])
    tokenizer = json.loads(files["tokenizer.json"])
    index = json.loads(files["model.safetensors.index.json"]) if "model.safetensors.index.json" in files else {}
    shards = sorted(name for name in available if name.endswith(".safetensors"))
    expected_shards = set(index.get("weight_map", {}).values())
    if not shards or expected_shards.difference(shards):
        raise ValueError(f"Incomplete Safetensors inventory for {revision}")
    tree = get_json(f"{HUB}/api/models/{repo}/tree/{revision}")
    weight_objects = {
        entry["path"]: {"sha256": entry["lfs"]["oid"], "size": entry["size"]}
        for entry in tree if entry["path"] in shards
    }
    if weight_objects.keys() != set(shards):
        raise ValueError(f"Incomplete Safetensors object inventory for {revision}")
    return {
        "revision": revision,
        "revision_last_modified": record["lastModified"],
        "repository_created_at": record.get("createdAt"),
        "parameter_counts": record.get("safetensors"),
        "weights_bytes": sum(item["size"] for item in weight_objects.values()),
        "weight_objects": weight_objects,
        "config": {key: config.get(key) for key in ARCH_KEYS},
        "tokenizer_component_sha256": {name: json_sha256(value) for name, value in tokenizer.items()},
        "tokenizer_special_tokens": {
            key: tokenizer_config.get(key) for key in ("bos_token", "eos_token", "pad_token", "tokenizer_class")
        },
        "file_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


def dataset(repo, revision=None):
    try:
        record = hub_record("datasets", repo, revision)
    except HTTPError as error:
        if revision is not None or error.code not in (401, 403, 404):
            raise
        return {"http_status": error.code, "public_metadata_verified": False}
    card = record.get("cardData", {})
    return {
        "revision": record["sha"],
        "repository_created_at": record.get("createdAt"),
        "revision_last_modified": record.get("lastModified"),
        "license": card.get("license"),
        "private": record.get("private"),
        "gated": record.get("gated"),
        "dataset_info": card.get("dataset_info"),
        "configs": card.get("configs"),
        "stored_bytes": record.get("usedStorage"),
        "file_count": len(record.get("siblings", ())),
    }


def audit(config):
    repo = config["model"]
    revisions = {name: config["checkpoints"][name] for name in config["checkpoint_order"]}
    revisions["main_snapshot"] = config["model_card"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        models = {name: pool.submit(checkpoint, repo, sha) for name, sha in revisions.items()}
        benchmarks = {name: pool.submit(dataset, name, sha) for name, sha in config["datasets"].items()}
        corpus_pins = config.get("k2_corpus_revisions", {})
        corpora = {name: pool.submit(dataset, name, corpus_pins.get(name)) for name in config["k2_corpus_inventory"]}
        return {
            "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": repo,
            "checkpoints": {name: future.result() for name, future in models.items()},
            "benchmarks": {name: future.result() for name, future in benchmarks.items()},
            "k2_corpus_inventory": {name: future.result() for name, future in corpora.items()},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sources.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.config.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.out)
    print(f"Verified {len(result['checkpoints'])} model snapshots and {len(result['benchmarks'])} benchmarks")
    print(args.out)


if __name__ == "__main__":
    main()
