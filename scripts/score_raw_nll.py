"""Score raw documents with exact per-window shifted targets and a frozen input manifest."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_CHECKPOINT = 'mid_2_47684'
FOCAL_CHECKPOINTS = ('mid_2_47684', 'rl_math1')


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    first_target: int


def windows(token_count, context, stride):
    if context < 2 or not 1 <= stride < context:
        raise ValueError('Require 1 <= stride < context and context >= 2')
    if token_count < 2:
        return
    end = min(token_count, context)
    yield Window(0, end, 1)
    while end < token_count:
        first_target = end
        end = min(token_count, end + stride)
        yield Window(max(0, end - context), end, first_target)


@torch.inference_mode()
def token_nll(model, token_ids, context, stride, device):
    losses, counts = [], []
    for window in windows(len(token_ids), context, stride):
        ids = torch.tensor([token_ids[window.start:window.end]], dtype=torch.long, device=device)
        offset = window.first_target - window.start
        logits = model(input_ids=ids, use_cache=False).logits[0, offset - 1:-1].float()
        labels = ids[0, offset:]
        loss = cross_entropy(logits, labels, reduction='sum').item()
        if not math.isfinite(loss):
            raise ValueError(f'Nonfinite negative log-likelihood in window {window}')
        losses.append(loss)
        counts.append(len(labels))
    return math.fsum(losses), sum(counts)


def scored_bytes(tokenizer, text, token_ids):
    if len(token_ids) < 2 or tokenizer.decode(token_ids, skip_special_tokens=False) != text:
        return None
    prefix = tokenizer.decode(token_ids[:1], skip_special_tokens=False)
    suffix = tokenizer.decode(token_ids[1:], skip_special_tokens=False)
    if not prefix or not suffix or prefix + suffix != text:
        return None
    return len(suffix.encode('utf-8'))


def load_frozen_documents(corpus, manifest_path):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    raw = corpus.read_bytes()
    if manifest.get('schema') != 'phase1-corpus-v1' or manifest.get('documents_sha256') != hashlib.sha256(raw).hexdigest():
        raise ValueError('Corpus bytes do not match the Phase I manifest')
    docs = [json.loads(line) for line in raw.split(b'\n') if line.strip()]
    if not docs or len(docs) != manifest.get('n_documents'):
        raise ValueError('Manifest document count does not match the corpus')
    seen = set()
    for doc in docs:
        for field in ('id', 'domain', 'source_cluster', 'source_revision', 'source_url',
                      'publication_date', 'license', 'text', 'text_sha256'):
            if not isinstance(doc.get(field), str) or not doc[field].strip():
                raise ValueError(f'Missing document field: {field}')
        if doc.get('provenance_status') != 'verified':
            raise ValueError(f'Unverified provenance: {doc["id"]}')
        if doc['id'] in seen or doc['text_sha256'] != hashlib.sha256(doc['text'].encode('utf-8')).hexdigest():
            raise ValueError(f'Duplicate ID or document digest mismatch: {doc["id"]}')
        seen.add(doc['id'])
    return docs, hashlib.sha256(manifest_bytes).hexdigest()


def crossed_rope_parameters(checkpoint, rope_from, sources, audit):
    if checkpoint not in FOCAL_CHECKPOINTS or rope_from not in FOCAL_CHECKPOINTS:
        raise ValueError('Crossed RoPE is supported only for the audited focal pair')
    original = audit['checkpoints'][checkpoint]
    donor = audit['checkpoints'][rope_from]
    if donor['revision'] != sources['checkpoints'][rope_from]:
        raise ValueError('RoPE donor revision mismatch')
    for filename in ('configuration_k2_horizon.py', 'modeling_k2_horizon.py'):
        if original['file_sha256'][filename] != donor['file_sha256'][filename]:
            raise ValueError(f'Focal checkpoint implementations differ in {filename}')
    for field in original['config'].keys() | donor['config'].keys():
        if field not in {'pad_token_id', 'rope_parameters'} and original['config'].get(field) != donor['config'].get(field):
            raise ValueError(f'Unexpected released config difference in {field}')
    return deepcopy(donor['config']['rope_parameters'])


def expected_rope_parameters(entry, raw_config, rope_parameters=None):
    expected = deepcopy(entry['config']['rope_parameters'] if rope_parameters is None else rope_parameters)
    if rope_parameters is None and 'rope_theta' not in expected and raw_config.get('rope_theta') is not None:
        expected['rope_theta'] = raw_config['rope_theta']
    return expected


def load_k2(checkpoint, context, *, rope_from=None):
    sources = json.loads((ROOT / 'configs/sources.json').read_text())
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text())
    if checkpoint not in sources['checkpoints']:
        raise ValueError('Choose a named Phase I checkpoint from configs/sources.json')
    entry = audit['checkpoints'][checkpoint]
    if entry['revision'] != sources['checkpoints'][checkpoint]:
        raise ValueError('Checkpoint inventory mismatch')
    if context > entry['config']['max_position_embeddings']:
        raise ValueError('Requested context exceeds the released checkpoint configuration')
    rope_parameters = None if rope_from is None else crossed_rope_parameters(checkpoint, rope_from, sources, audit)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Run K2 scoring on a CUDA device with native BF16')

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoModelForCausalLM
    from scripts.smoke_k2 import verified_snapshot

    tokenizer_entry = audit['checkpoints'][TOKENIZER_CHECKPOINT]
    tokenizer_file = Path(hf_hub_download(audit['model'], 'tokenizer.json', revision=tokenizer_entry['revision']))
    tokenizer_hash = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if tokenizer_hash != tokenizer_entry['file_sha256']['tokenizer.json']:
        raise ValueError('Canonical tokenizer digest mismatch')
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    local = verified_snapshot(audit['model'], entry, 2_300_000_000)
    options = {}
    if rope_parameters is not None:
        options['config'] = AutoConfig.from_pretrained(
            local, trust_remote_code=True, local_files_only=True, rope_parameters=rope_parameters,
        )
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa',
        **options,
    ).eval()
    raw_config = json.loads((local / 'config.json').read_text(encoding='utf-8'))
    expected_rope = expected_rope_parameters(entry, raw_config, rope_parameters)
    if model.config.rope_parameters != expected_rope or model.model.rotary_emb.rope_type != expected_rope['rope_type']:
        raise ValueError(
            f'Runtime rotary embedding does not match the audited RoPE configuration: '
            f'{model.config.rope_parameters} != {expected_rope}'
        )
    return model, tokenizer, entry['revision'], tokenizer_hash


def score_documents(model, tokenizer, documents, out, *, metadata):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + '.partial')
    with partial.open('x', encoding='utf-8') as stream:
        for index, doc in enumerate(documents, 1):
            token_ids = tokenizer.encode(doc['text'], add_special_tokens=False).ids
            loss, count = token_nll(model, token_ids, metadata['context'], metadata['stride'], 'cuda:0')
            row = {key: doc[key] for key in ('id', 'domain', 'source_cluster', 'text_sha256')}
            row.update(
                nll_sum=loss, scored_tokens=count, scored_bytes=scored_bytes(tokenizer, doc['text'], token_ids),
                status='scored' if count else 'too_short', **metadata,
            )
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            if index == 1 or index % 20 == 0:
                print(f'Scored {index}/{len(documents)} documents', flush=True)
    partial.replace(out)
    print(f'Completed {len(documents)} documents in {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--context', type=int, default=1024)
    parser.add_argument('--stride', type=int, default=512)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tuple(windows(2, args.context, args.stride))  # Validate the window policy before requesting weights.
    if args.out.exists():
        parser.error('Choose an output path that does not already exist')
    documents, manifest_hash = load_frozen_documents(args.corpus, args.manifest)
    model, tokenizer, revision, tokenizer_hash = load_k2(args.checkpoint, args.context)
    score_documents(model, tokenizer, documents, args.out, metadata=dict(
        manifest_sha256=manifest_hash, checkpoint=args.checkpoint, revision=revision, tokenizer_sha256=tokenizer_hash,
        context=args.context, stride=args.stride, precision='bfloat16',
    ))


if __name__ == '__main__':
    main()
