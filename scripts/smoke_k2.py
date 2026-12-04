"""Run a bounded CUDA forward-pass compatibility check with no benchmark data."""

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import __version__ as hub_version, snapshot_download
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "A feasibility check uses a short sentence to verify the next-token loss."
PAIR = ("mid_2_47684", "rl_math1")


def verified_snapshot(repo, entry, maximum_bytes):
    if entry["weights_bytes"] > maximum_bytes:
        raise ValueError(f"Snapshot exceeds the preflight download limit: {entry['revision']}")
    assets = set(entry["file_sha256"]) | set(entry["weight_objects"])
    local = Path(snapshot_download(repo, revision=entry["revision"], allow_patterns=sorted(assets)))
    for name in assets:
        path = local / name
        expected = entry["file_sha256"].get(name)
        if expected is None:
            expected = entry["weight_objects"][name]["sha256"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected bytes for {name} at {entry['revision']}")
    return local


def run_checkpoint(repo, entry, maximum_bytes, dtype):
    local = verified_snapshot(repo, entry, maximum_bytes)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=dtype, device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    ids = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    with torch.inference_mode():
        torch.cuda.synchronize()
        started = perf_counter()
        output = model(input_ids=ids, labels=ids, use_cache=False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        explicit = cross_entropy(output.logits[0, :-1].float(), ids[0, 1:])
    if not torch.isfinite(explicit).item() or not torch.allclose(output.loss.float(), explicit, atol=1e-4, rtol=1e-4):
        raise ValueError("Shifted teacher-forced loss failed the parity check")
    return {
        "revision": entry["revision"], "input_ids": ids.cpu().tolist()[0],
        "parameters": sum(p.numel() for p in model.parameters()),
        "scored_positions": ids.shape[-1] - 1,
        "shifted_loss_matches": True,
        "forward_seconds_including_first_call_overhead": elapsed,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=("pretrain_600000", "pair"), default="pair")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Connect to a CUDA GPU runtime before running the preflight.")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if args.dtype == "bfloat16" and not native_bf16:
        raise SystemExit("Use native BF16 hardware (A100, L4 or G4), or --dtype float16 for a separate diagnostic.")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    evidence = json.loads((ROOT / "evidence/source_audit.json").read_text())
    names = PAIR if args.checkpoint == "pair" else (args.checkpoint,)
    results = {
        name: run_checkpoint(evidence["model"], evidence["checkpoints"][name], 2_300_000_000, dtype)
        for name in names
    }
    if args.checkpoint == "pair" and results[PAIR[0]]["input_ids"] != results[PAIR[1]]["input_ids"]:
        raise ValueError("Mismatched token IDs on the paired compatibility probe")
    summary = {
        "kind": "synthetic_compatibility_probe",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers_version,
        "huggingface_hub": hub_version,
        "dtype": args.dtype,
        "gpu_native_bfloat16": native_bf16,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capacity_bytes": torch.cuda.get_device_properties(0).total_memory,
        "checkpoints": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
