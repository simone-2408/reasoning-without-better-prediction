"""Run the Phase I focal diagnostics and, when admitted, paired corpus scoring."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import random
import re
from pathlib import Path
from time import perf_counter

import torch

from scripts.check_phase1_cuda import native_loss
from scripts.freeze_phase1_corpus import DOMAINS, MIN_CLUSTERS
from scripts.score_raw_nll import FOCAL_CHECKPOINTS, load_frozen_documents, load_k2, score_documents, token_nll
from scripts.summarize_phase1 import load_rows, summarize

CONTEXT, STRIDE = 1024, 512
WINDOW_SETTINGS = ((512, 256), (CONTEXT, STRIDE))
REASONING_SEED = 681940
REASONING_TOKENS = 96
PROMPT_MODES = {
    'direct': 'Reply with a single line of the form FINAL: <integer>.',
    'brief_reasoning': 'Show brief reasoning. End with a line of the form FINAL: <integer>.',
}


def load_optional_corpus(directory):
    corpus, manifest = directory / 'documents.jsonl', directory / 'manifest.json'
    if not corpus.exists() and not manifest.exists():
        return None
    if not corpus.is_file() or not manifest.is_file():
        raise ValueError('Frozen corpus directory is incomplete')
    documents, digest = load_frozen_documents(corpus, manifest)
    clusters = {(doc['domain'], doc['source_cluster']) for doc in documents}
    counts = Counter(domain for domain, _ in clusters)
    record = json.loads(manifest.read_text())
    if (len(clusters) != len(documents) or set(counts) != set(DOMAINS)
            or any(counts[domain] < MIN_CLUSTERS for domain in DOMAINS)
            or counts != record.get('eligible_clusters') or record.get('cutoff') != '2026-09-19T00:00:00+00:00'):
        raise ValueError('Frozen corpus does not satisfy the focal admission policy')
    return documents, digest


def pilot_problems():
    rng = random.Random(REASONING_SEED)
    problems = []
    seen = set()
    for family, phrasing, calculate in (
        ('multiplication', 'What is {a} multiplied by {b}?', lambda a, b: a * b),
        ('gcd', 'What is the greatest common divisor of {a} and {b}?', math.gcd),
    ):
        for index in range(8):
            low, high = (8, 39) if index < 4 else (100, 599)
            a, b = sorted(rng.sample(range(low, high + 1), 2))
            if (family, a, b) in seen:
                raise ValueError('Duplicate reasoning pilot problem')
            seen.add((family, a, b))
            problems.append({'id': f'{family}-{index}', 'family': family,
                             'difficulty': 'small' if index < 4 else 'large',
                             'question': phrasing.format(a=a, b=b), 'expected': calculate(a, b)})
    return problems


def final_integer(response, mode):
    lines = response.strip().splitlines()
    if not lines or (mode == 'direct' and len(lines) != 1):
        return None
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,12})', lines[-1].strip())
    return int(match[1]) if match else None


@torch.inference_mode()
def reasoning_rows(model, tokenizer, problems):
    from transformers import GenerationConfig

    eos_id = model.config.eos_token_id
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=REASONING_TOKENS,
                              use_cache=True, eos_token_id=eos_id, pad_token_id=eos_id)
    for mode, instruction in PROMPT_MODES.items():
        for problem in problems:
            prompt = f'{instruction}\n\nQuestion: {problem["question"]}\nAnswer:\n'
            ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False).ids], device='cuda:0')
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
            completion = generated[0, ids.shape[1]:].tolist()
            response = tokenizer.decode(completion, skip_special_tokens=True)
            answer = final_integer(response, mode)
            yield {'id': problem['id'], 'mode': mode, 'prompt': prompt, 'response': response,
                   'parsed': answer, 'correct': answer == problem['expected'], 'generated_tokens': len(completion)}


def window_checks(model, tokenizer):
    text = ''.join(f'At marker {index}, the copper disk moved toward the northern wall.\n' for index in range(100))
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) <= CONTEXT:
        raise ValueError('Synthetic input must exercise sliding under both context settings')
    checks = []
    for context, stride in WINDOW_SETTINGS:
        loss, count = token_nll(model, ids, context, stride, 'cuda:0')
        expected = native_loss(model, ids, context, stride)
        if count != len(ids) - 1 or not math.isclose(loss, expected, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(f'Native K2 shifted-loss comparison failed at {context=}, {stride=}')
        checks.append({'context': context, 'stride': stride, 'scored_tokens': count,
                       'nll_sum': loss, 'native_nll_sum': expected, 'absolute_difference': abs(loss - expected)})
    return {'synthetic_text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'checks': checks}


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run_configuration(checkpoint, donor, directory, problems, corpus):
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f'Loading weights {checkpoint} with RoPE from {donor}', flush=True)
    model, tokenizer, revision, tokenizer_sha = load_k2(
        checkpoint, CONTEXT, rope_from=None if donor == checkpoint else donor,
    )
    rotary = model.model.rotary_emb
    rotary_hash = hashlib.sha256(rotary.inv_freq.detach().float().cpu().numpy().tobytes()).hexdigest()
    record = {
        'checkpoint': checkpoint, 'revision': revision, 'rope_from': donor,
        'rope_parameters': model.config.rope_parameters, 'rotary_frequencies_sha256': rotary_hash,
        'tokenizer_sha256': tokenizer_sha, **window_checks(model, tokenizer),
    }
    write_json(directory / 'window_validation.json', record)
    print(f'Validated overlapping windows for {checkpoint} / {donor}', flush=True)

    if donor == checkpoint:
        rows = list(reasoning_rows(model, tokenizer, problems))
        write_json(directory / 'reasoning_pilot.json', rows)
        for mode in PROMPT_MODES:
            subset = [row for row in rows if row['mode'] == mode]
            print(f'{checkpoint} / {mode}: {sum(row["correct"] for row in subset)}/{len(subset)} exact answers, '
                  f'{sum(row["parsed"] is not None for row in subset)}/{len(subset)} valid format', flush=True)

    if corpus is not None:
        documents, manifest_sha = corpus
        score_documents(model, tokenizer, documents, directory / 'scores.jsonl', metadata=dict(
            checkpoint=checkpoint, revision=revision, rope_from=donor, tokenizer_sha256=tokenizer_sha,
            manifest_sha256=manifest_sha, context=CONTEXT, stride=STRIDE, precision='bfloat16',
        ))
    write_json(directory / 'resources.json', {
        'elapsed_seconds_including_loading': perf_counter() - started,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
    })
    return rotary_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    corpus = load_optional_corpus(args.frozen_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Use a CUDA runtime with native BF16 such as NVIDIA L4')

    args.out_dir.mkdir(parents=True, exist_ok=False)
    problems = pilot_problems()
    write_json(args.out_dir / 'reasoning_problems.json', {
        'kind': 'synthetic_reasoning_engineering_pilot',
        'seed': REASONING_SEED, 'max_new_tokens': REASONING_TOKENS, 'problems': problems,
    })
    print('Primary corpus verified.' if corpus else 'No frozen primary corpus. Running synthetic diagnostics only.',
          flush=True)
    first, second = FOCAL_CHECKPOINTS
    configurations = {}
    frequencies = {}
    for checkpoint, donor in ((first, first), (second, second), (first, second), (second, first)):
        directory = args.out_dir / f'{checkpoint}__rope_{donor}'
        directory.mkdir()
        configurations[checkpoint, donor] = directory
        frequencies[checkpoint, donor] = run_configuration(checkpoint, donor, directory, problems, corpus)
        gc.collect()
        torch.cuda.empty_cache()
    for donor in FOCAL_CHECKPOINTS:
        if frequencies[first, donor] != frequencies[second, donor]:
            raise ValueError('Matched RoPE donors produced different rotary frequency tensors')
    if frequencies[first, first] == frequencies[first, second]:
        raise ValueError('Distinct RoPE donors produced identical rotary frequency tensors')
    if corpus is not None:
        for name, left, right in (
            ('native', (first, first), (second, second)),
            ('fixed_mid_rope', (first, first), (second, first)),
            ('fixed_rl_rope', (first, second), (second, second)),
        ):
            before, after = (load_rows(configurations[key] / 'scores.jsonl') for key in (left, right))
            result = summarize(before, after, draws=10_000, seed=42)
            result['rope_from'] = {'before': left[1], 'after': right[1]}
            write_json(args.out_dir / f'comparison_{name}.json', result)
    write_json(args.out_dir / 'complete.json', {
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'precision': 'bfloat16',
        'primary_status': 'scored' if corpus else 'awaiting_frozen_corpus', 'validated_configurations': 4,
        'reasoning_pilot_problems_per_checkpoint': len(problems), 'reasoning_pilot_prompt_modes': list(PROMPT_MODES),
    })
    print(f'Session complete. Results in {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
