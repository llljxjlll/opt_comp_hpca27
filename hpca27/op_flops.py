"""Per-chip operator FLOP accounting for a selected prefill plan.

The counts use the same tensor geometry as the latency model.  They represent
useful work executed by one active chip for the whole batch (all microbatches),
excluding communication and PP bubble/idle time.  For MoE, the busiest EP rank
is reported, including the configured routing imbalance.
"""

from __future__ import annotations

from .blocks import PrefillResult, ceil_div, shard_attention
from .models import ModelView
from .workload import PrefillBatch

OP_COLUMNS = [
    'q_proj_flops', 'k_proj_flops', 'v_proj_flops', 'qk_flops',
    'softmax_flops', 'sv_flops', 'o_proj_flops',
    'ffn_up_flops', 'ffn_down_flops', 'router_flops',
    'moe_up_flops', 'moe_down_flops',
    'shared_ffn_up_flops', 'shared_ffn_down_flops',
]


def _attention(model: ModelView, tp: int, tokens: float,
               pair_sum: float) -> dict[str, float]:
    sh = shard_attention(model, tp)
    h = model.hidden
    # QK/SV use causal masking, hence one rather than two FLOPs per
    # head-dimension/prompt-pair product. Softmax follows the timing model's
    # estimate of five operations per causal attention element.
    return {
        'q_proj_flops': 2 * tokens * h * sh.q_dim_local,
        'k_proj_flops': 2 * tokens * h * sh.kv_dim_local,
        'v_proj_flops': 2 * tokens * h * sh.kv_dim_local,
        'qk_flops': sh.heads_local * model.head_dim * pair_sum,
        'softmax_flops': 2.5 * sh.heads_local * pair_sum,
        'sv_flops': sh.heads_local * model.head_dim * pair_sum,
        'o_proj_flops': 2 * tokens * sh.q_dim_local * h,
    }


def _ffn(tokens: float, hidden: int, inter_local: float,
         prefix: str = 'ffn') -> dict[str, float]:
    return {
        f'{prefix}_up_flops': 4 * tokens * hidden * inter_local,
        f'{prefix}_down_flops': 2 * tokens * inter_local * hidden,
    }


def _add_scaled(dst: dict[str, float], src: dict[str, float],
                scale: float) -> None:
    for key, value in src.items():
        dst[key] = dst.get(key, 0.0) + value * scale


def per_chip_flops(model: ModelView, batch: PrefillBatch, result: PrefillResult,
                   load_imbalance: float = 0.1) -> dict[str, float]:
    """Return operator FLOPs executed by one chip for this selected result."""
    plan = result.plan
    out = {name: 0.0 for name in OP_COLUMNS}

    # Summing all microbatches leaves one DP rank with 1/dp of the batch.
    tokens_rank = batch.total_tokens / plan.dp
    pairs_rank = batch.attn_pair_sum / plan.dp

    if not model.is_moe:
        layers = model.layers / plan.pp
        _add_scaled(out, _attention(model, plan.tp, tokens_rank, pairs_rank),
                    layers)
        _add_scaled(out, _ffn(tokens_rank, model.hidden,
                              model.inter / plan.tp), layers)
    else:
        sparse_layers = model.sparse_layers / plan.pp
        dense_layers = model.dense_layers / plan.pp

        if sparse_layers:
            _add_scaled(out, _attention(model, plan.tp, tokens_rank, pairs_rank),
                        sparse_layers)
            out['router_flops'] += (
                2 * tokens_rank * model.hidden * model.routed_experts
                * sparse_layers)

            # Match moe_prefill._ep_experts exactly: imbalance and ceil are
            # applied per microbatch, then all microbatches are accumulated.
            n_mb = plan.n_microbatches if plan.pp > 1 else 1
            tokens_ep_mb = batch.total_tokens / n_mb
            recv_mb = ceil_div(
                int(tokens_ep_mb * model.topk * (1 + load_imbalance)), plan.ep)
            recv_rank = recv_mb * n_mb
            out['moe_up_flops'] += (
                4 * recv_rank * model.hidden * model.moe_inter * sparse_layers)
            out['moe_down_flops'] += (
                2 * recv_rank * model.moe_inter * model.hidden * sparse_layers)

            if model.shared_experts:
                inter_local = (model.moe_inter * model.shared_experts
                               / plan.tp)
                _add_scaled(
                    out,
                    _ffn(tokens_rank, model.hidden, inter_local, 'shared_ffn'),
                    sparse_layers)

        if dense_layers:
            _add_scaled(out, _attention(model, plan.tp, tokens_rank, pairs_rank),
                        dense_layers)
            _add_scaled(out, _ffn(tokens_rank, model.hidden,
                                  model.inter / plan.tp), dense_layers)

    out['total_flops'] = sum(out.values())
    return out


def result_row(model: ModelView, batch: PrefillBatch,
               result: PrefillResult, load_imbalance: float = 0.1) -> dict:
    counts = per_chip_flops(model, batch, result, load_imbalance)
    row = {
        'case': f'{result.model}/{result.dataset}/bs{result.batch_size}',
        'system': result.system,
        'model': result.model,
        'batch_size': result.batch_size,
        'dataset': result.dataset,
        'seq_mode': result.seq_mode,
        'total_tokens': result.total_tokens,
        'plan': result.plan_label,
        'tp': result.plan.tp,
        'dp': result.plan.dp,
        'pp': result.plan.pp,
        'ep': result.plan.ep,
    }
    row.update({key: int(round(value)) for key, value in counts.items()})
    row['total_tflops'] = round(counts['total_flops'] / 1e12, 6)
    return row


FLOP_COLUMNS = [
    'case', 'system', 'model', 'batch_size', 'dataset', 'seq_mode',
    'total_tokens', 'plan', 'tp', 'dp', 'pp', 'ep',
] + OP_COLUMNS + ['total_flops', 'total_tflops']
