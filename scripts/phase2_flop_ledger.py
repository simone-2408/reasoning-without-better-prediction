"""Exact analytical FLOP and wall-clock telemetry ledger for Phase II M1-M4 compute matching."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from scripts.score_raw_nll import ROOT

ACCOUNTING_REVISION = 'batched-rollout-v2'


def load_pretrain_arch_config():
    audit = json.loads((ROOT / 'evidence/source_audit.json').read_text(encoding='utf-8'))
    return audit['checkpoints']['pretrain_600000']['config']


def linear_fwd_flops_per_token(cfg):
    """Exact dense matmul FLOPs (2*MACs) for one forward token through K2-Horizon-0.9B."""
    L = int(cfg['num_hidden_layers'])
    d = int(cfg['hidden_size'])
    d_ff = int(cfg['intermediate_size'])
    n_q = int(cfg['num_attention_heads'])
    n_kv = int(cfg['num_key_value_heads'])
    hd = int(cfg['head_dim'])
    v = int(cfg['vocab_size'])

    attn_proj = 2 * d * (n_q * hd) + 2 * d * (n_kv * hd) + 2 * d * (n_kv * hd) + 2 * (n_q * hd) * d
    mlp_swiglu = 3 * (2 * d * d_ff)
    lm_head = 2 * d * v
    return L * (attn_proj + mlp_swiglu) + lm_head


def causal_attn_fwd_flops(cfg, seq_len):
    """Exact causal self-attention QK^T + AV FLOPs for a full forward pass of length seq_len."""
    if seq_len <= 0:
        return 0
    L = int(cfg['num_hidden_layers'])
    n_q = int(cfg['num_attention_heads'])
    hd = int(cfg['head_dim'])
    # Causal triangle has T*(T+1)/2 active query-key pairs; QK^T (2*hd) + AV (2*hd) = 4*hd per pair
    return 4 * L * n_q * hd * (seq_len * (seq_len + 1) // 2)


def forward_pass_flops(cfg, seq_len, *, logits_positions=None):
    """Analytical matmul FLOPs for one forward, optionally projecting only selected tokens."""
    if seq_len <= 0:
        return 0
    if logits_positions is None:
        logits_positions = seq_len
    head_flops = 2 * int(cfg['hidden_size']) * int(cfg['vocab_size'])
    return (seq_len * linear_fwd_flops_per_token(cfg) + causal_attn_fwd_flops(cfg, seq_len)
            - (seq_len - logits_positions) * head_flops)


def kv_decode_flops(cfg, prompt_len, gen_len):
    """Exact KV-cached autoregressive decode FLOPs for gen_len tokens conditioned on prompt_len."""
    if gen_len <= 0:
        return 0
    L = int(cfg['num_hidden_layers'])
    n_q = int(cfg['num_attention_heads'])
    hd = int(cfg['head_dim'])
    lin = gen_len * linear_fwd_flops_per_token(cfg)
    # Token step t in 0..gen_len-1 attends to (prompt_len + t + 1) cached KV positions
    total_kv_pairs = gen_len * prompt_len + (gen_len * (gen_len + 1) // 2)
    attn = 4 * L * n_q * hd * total_kv_pairs
    return lin + attn


def train_pass_flops(cfg, seq_len, *, grad_checkpointing=True):
    """Forward + backward (+ recomputation if grad_checkpointing) FLOPs for one sequence."""
    mult = 4 if grad_checkpointing else 3
    return mult * forward_pass_flops(cfg, seq_len)


@dataclass
class FlopLedger:
    arm: str
    seed: int
    grad_checkpointing: bool = True
    rollout_prefill_flops: int = 0
    rollout_decode_flops: int = 0
    rollout_decode_inactive_positions: int = 0
    ref_forward_flops: int = 0
    ema_forward_flops: int = 0
    reasoned_pred_flops: int = 0
    policy_train_flops: int = 0
    optimizer_steps: int = 0
    unique_prompts: int = 0
    prompt_exposures: int = 0
    generated_tokens: int = 0
    failed_rollouts: int = 0
    train_tokens_total: int = 0
    train_tokens_supervised: int = 0
    padding_tokens: int = 0
    gold_answer_bytes: int = 0
    rollout_seconds: float = 0.0
    ref_seconds: float = 0.0
    ema_seconds: float = 0.0
    reasoned_pred_seconds: float = 0.0
    ema_update_seconds: float = 0.0
    train_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    verifier_seconds: float = 0.0
    data_seconds: float = 0.0
    checkpoint_io_seconds: float = 0.0
    peak_allocated_gib: float = 0.0
    gpu_capacity_gib: float = 0.0

    @property
    def total_model_flops(self):
        return (
            self.rollout_prefill_flops
            + self.rollout_decode_flops
            + self.ref_forward_flops
            + self.ema_forward_flops
            + self.reasoned_pred_flops
            + self.policy_train_flops
        )

    @property
    def total_wall_seconds(self):
        return (
            self.rollout_seconds
            + self.ref_seconds
            + self.ema_seconds
            + self.reasoned_pred_seconds
            + self.ema_update_seconds
            + self.train_seconds
            + self.optimizer_seconds
            + self.verifier_seconds
            + self.data_seconds
            + self.checkpoint_io_seconds
        )

    def add_batched_rollout(self, cfg, prompt_len, generation_rounds, completion_lengths, *, elapsed_s=0.0):
        """Charge all rows of the fixed-width Transformers sampling batch, including ended rows."""
        self.rollout_prefill_flops += len(completion_lengths) * forward_pass_flops(cfg, prompt_len, logits_positions=1)
        # Prefill emits the first sampled token. Later forwards feed one token per row per round.
        decode_steps = generation_rounds - 1
        self.rollout_decode_flops += len(completion_lengths) * kv_decode_flops(cfg, prompt_len, decode_steps)
        self.rollout_decode_inactive_positions += sum(max(0, decode_steps - length) for length in completion_lengths)
        self.generated_tokens += sum(completion_lengths)
        self.rollout_seconds += elapsed_s

    def add_ref_forward(self, cfg, seq_lens, *, elapsed_s=0.0):
        for sl in seq_lens:
            self.ref_forward_flops += forward_pass_flops(cfg, sl)
        self.ref_seconds += elapsed_s

    def add_ema_forward(self, cfg, seq_lens, *, logits_positions=1, elapsed_s=0.0):
        for sl in seq_lens:
            self.ema_forward_flops += forward_pass_flops(cfg, sl, logits_positions=logits_positions)
        self.ema_seconds += elapsed_s

    def add_reasoned_pred_forward(self, cfg, seq_lens, *, logits_positions=1, elapsed_s=0.0):
        for sl in seq_lens:
            self.reasoned_pred_flops += forward_pass_flops(cfg, sl, logits_positions=logits_positions)
        self.reasoned_pred_seconds += elapsed_s

    def add_train_step(self, cfg, seq_lens, supervised_tokens, *, padding_tokens=0, elapsed_s=0.0):
        for sl in seq_lens:
            self.policy_train_flops += train_pass_flops(
                cfg, sl, grad_checkpointing=self.grad_checkpointing,
            )
            self.train_tokens_total += sl
        self.train_tokens_supervised += supervised_tokens
        self.padding_tokens += padding_tokens
        self.train_seconds += elapsed_s

    def to_dict(self):
        d = asdict(self)
        d['accounting_revision'] = ACCOUNTING_REVISION
        d['total_model_flops'] = self.total_model_flops
        d['total_wall_seconds'] = self.total_wall_seconds
        d['effective_tflops'] = (
            (self.total_model_flops / 1e12) / self.total_wall_seconds
            if self.total_wall_seconds > 0 else 0.0
        )
        d['peak_vram_fraction'] = (
            self.peak_allocated_gib / self.gpu_capacity_gib
            if self.gpu_capacity_gib > 0 else 0.0
        )
        return d

    @classmethod
    def from_dict(cls, data):
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})


def relative_flop_spread(ledgers):
    """Return max relative spread (max - min) / mean across a dict/list of FlopLedger or ledger dicts."""
    totals = [
        x.total_model_flops if isinstance(x, FlopLedger) else int(x['total_model_flops'])
        for x in (ledgers.values() if isinstance(ledgers, dict) else ledgers)
    ]
    if len(totals) < 2:
        return 0.0
    mean = sum(totals) / len(totals)
    return (max(totals) - min(totals)) / mean if mean > 0 else 0.0
