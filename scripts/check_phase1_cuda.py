"""Compare the Phase I evaluator to the native K2 loss on synthetic overlapping windows."""

import argparse
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from scripts.score_raw_nll import load_k2, scored_bytes, token_nll, windows

CHECKPOINTS = ('mid_2_47684', 'rl_math1')
TEXT = 'This synthetic document checks causal window boundaries. The test reuses prior context and evaluates every next token exactly once. Its content contains no benchmark examples.'


@torch.inference_mode()
def native_loss(model, ids, context, stride):
    loss = 0.0
    for window in windows(len(ids), context, stride):
        tokens = torch.tensor([ids[window.start:window.end]], device='cuda:0')
        labels = tokens.clone()
        labels[:, :window.first_target - window.start] = -100
        result = model(input_ids=tokens, labels=labels, use_cache=False)
        loss += result.loss.float().item() * (window.end - window.first_target)
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused path for the validation result')
    results = {}
    for checkpoint in CHECKPOINTS:
        print(f'Loading checksum-verified {checkpoint}', flush=True)
        model, tokenizer, revision, tokenizer_sha = load_k2(checkpoint, 1024)
        ids = tokenizer.encode(TEXT, add_special_tokens=False).ids
        checks = []
        for context, stride in ((1024, 512), (16, 8)):
            actual, count = token_nll(model, ids, context, stride, 'cuda:0')
            expected = native_loss(model, ids, context, stride)
            if count != len(ids) - 1 or not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-4):
                raise ValueError(f'Native K2 shifted-loss comparison failed for {checkpoint}, context {context}')
            checks.append({'context': context, 'stride': stride, 'scored_tokens': count,
                           'absolute_nll_sum_difference': abs(actual - expected)})
        results[checkpoint] = {'revision': revision, 'tokenizer_sha256': tokenizer_sha,
                               'scored_bytes': scored_bytes(tokenizer, TEXT, ids), 'checks': checks}
        print(f'Passed single-window and overlapping-window loss parity for {checkpoint}', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    result = {'kind': 'synthetic_phase1_evaluator_validation', 'gpu': torch.cuda.get_device_name(0),
              'torch': torch.__version__, 'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'checkpoints': results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(args.out)
    print(f'Validation saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
