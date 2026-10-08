"""Per-chip operator FLOP accounting for a selected prefill plan.

The counts use the same tensor geometry as the latency model.  They represent
useful work assigned to one active chip for the whole batch (all microbatches),
excluding communication and PP bubble/idle time.  Dense once-only ops are
averaged across PP stages so multiplying by the plan world size recovers the
exact full-model logical count.  For MoE, selected EP plans report the busiest
rank including the configured routing imbalance.  A non-EP tp=dp=pp=1 plan
is also the exact logical-count view used by the alignment tests.
"""

from __future__ import annotations

from .blocks import PrefillResult, ceil_div, shard_attention
from .models import ModelView
from .workload import PrefillBatch

OP_COLUMNS = [
    'embedding_add_flops',
    'attention_norm_flops',
    'qkv_proj_flops', 'q_proj_flops', 'k_proj_flops', 'v_proj_flops',
    'rope_flops', 'qk_flops', 'softmax_flops', 'sv_flops',
    'o_proj_flops', 'attention_residual_flops',
    'ffn_norm_flops', 'ffn_gate_flops', 'ffn_up_flops',
    'ffn_activation_flops', 'ffn_down_flops', 'ffn_residual_flops',
    'final_norm_flops', 'lm_head_flops',
    'router_flops', 'router_select_flops',
    'moe_gate_flops', 'moe_up_flops', 'moe_activation_flops',
    'moe_down_flops',
    'shared_ffn_gate_flops', 'shared_ffn_up_flops',
    'shared_ffn_activation_flops', 'shared_ffn_down_flops',
    'moe_reduce_flops',
]


def _dense_attention(model: ModelView, tp: int, tokens: float,
                     causal_pairs: float) -> dict[str, float]:
    sh = shard_attention(model, tp)
    h = model.hidden
    out = {
        'attention_norm_flops': (
            model.norm_ops_per_element * tokens * h / tp),
        'rope_flops': 0.0,
        'qk_flops': 2 * sh.heads_local * model.head_dim * causal_pairs,
        'softmax_flops': 10 * sh.heads_local * causal_pairs,
        'sv_flops': 2 * sh.heads_local * model.head_dim * causal_pairs,
        'o_proj_flops': 2 * tokens * sh.q_dim_local * h,
        'attention_residual_flops': tokens * h / tp,
    }
    if model.qkv_fused:
        out['qkv_proj_flops'] = (
            2 * tokens * h * (sh.q_dim_local + 2 * sh.kv_dim_local))
    else:
        out.update({
            'q_proj_flops': 2 * tokens * h * sh.q_dim_local,
            'k_proj_flops': 2 * tokens * h * sh.kv_dim_local,
            'v_proj_flops': 2 * tokens * h * sh.kv_dim_local,
        })
    if model.position_type == 'rope':
        out['rope_flops'] = 3 * tokens * (sh.q_dim_local + sh.kv_dim_local)
    return out


def _legacy_attention(model: ModelView, tp: int, tokens: float,
                      pair_sum: float) -> dict[str, float]:
    """Pre-alignment MoE attention accounting retained for other models."""
    sh = shard_attention(model, tp)
    h = model.hidden
    return {
        'q_proj_flops': 2 * tokens * h * sh.q_dim_local,
        'k_proj_flops': 2 * tokens * h * sh.kv_dim_local,
        'v_proj_flops': 2 * tokens * h * sh.kv_dim_local,
        'qk_flops': sh.heads_local * model.head_dim * pair_sum,
        'softmax_flops': 2.5 * sh.heads_local * pair_sum,
        'sv_flops': sh.heads_local * model.head_dim * pair_sum,
        'o_proj_flops': 2 * tokens * sh.q_dim_local * h,
    }


def _legacy_ffn(tokens: float, hidden: int, inter_local: float,
                prefix: str = 'ffn') -> dict[str, float]:
    return {
        f'{prefix}_up_flops': 4 * tokens * hidden * inter_local,
        f'{prefix}_down_flops': 2 * tokens * inter_local * hidden,
    }


def _swiglu(tokens: float, hidden: int, inter_local: float,
            prefix: str) -> dict[str, float]:
    return {
        f'{prefix}_gate_flops': 2 * tokens * hidden * inter_local,
        f'{prefix}_up_flops': 2 * tokens * hidden * inter_local,
        f'{prefix}_activation_flops': 8 * tokens * inter_local,
        f'{prefix}_down_flops': 2 * tokens * inter_local * hidden,
    }


def _dense_ffn(model: ModelView, tp: int,
               tokens: float) -> dict[str, float]:
    h = model.hidden
    inter_local = model.inter / tp
    out = {
        'ffn_norm_flops': model.norm_ops_per_element * tokens * h / tp,
        'ffn_gate_flops': 0.0,
        'ffn_up_flops': 2 * tokens * h * inter_local,
        'ffn_activation_flops': 8 * tokens * inter_local,
        'ffn_down_flops': 2 * tokens * inter_local * h,
        'ffn_residual_flops': tokens * h / tp,
    }
    if model.ffn_type == 'swiglu':
        out['ffn_gate_flops'] = 2 * tokens * h * inter_local
    elif model.ffn_type != 'gelu':
        raise ValueError(f'{model.name}: unsupported FFN type {model.ffn_type!r}')
    return out


def _dense_once(model: ModelView, tp: int, pp: int,
                tokens: float, requests: float) -> dict[str, float]:
    """Average useful once-only work per chip across PP stages."""
    h_local = model.hidden / tp
    return {
        'embedding_add_flops': (
            tokens * h_local / pp if model.position_type == 'learned' else 0.0),
        'final_norm_flops': (
            model.norm_ops_per_element * tokens * h_local / pp),
        'lm_head_flops': (
            2 * requests * model.hidden * (model.vocab / tp) / pp),
    }


def _add_scaled(dst: dict[str, float], src: dict[str, float],
                scale: float) -> None:
    for key, value in src.items():
        dst[key] = dst.get(key, 0.0) + value * scale


def _legacy_moe_flops(out: dict[str, float], model: ModelView,
                      batch: PrefillBatch, plan, tokens_rank: float,
                      load_imbalance: float) -> None:
    """Preserve the pre-alignment accounting for MoE models not in scope."""
    sparse_layers = model.sparse_layers / plan.pp
    dense_layers = model.dense_layers / plan.pp
    pairs_rank = batch.attn_pair_sum / plan.dp

    if sparse_layers:
        _add_scaled(out, _legacy_attention(
            model, plan.tp, tokens_rank, pairs_rank), sparse_layers)
        out['router_flops'] += (
            2 * tokens_rank * model.hidden * model.routed_experts
            * sparse_layers)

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
            inter_local = model.moe_inter * model.shared_experts / plan.tp
            _add_scaled(
                out,
                _legacy_ffn(tokens_rank, model.hidden, inter_local,
                            'shared_ffn'),
                sparse_layers)

    if dense_layers:
        _add_scaled(out, _legacy_attention(
            model, plan.tp, tokens_rank, pairs_rank), dense_layers)
        _add_scaled(out, _legacy_ffn(
            tokens_rank, model.hidden, model.inter / plan.tp), dense_layers)


def per_chip_flops(model: ModelView, batch: PrefillBatch, result: PrefillResult,
                   load_imbalance: float = 0.1) -> dict[str, float]:
    """Return operator FLOPs executed by one chip for this selected result."""
    plan = result.plan
    out = {name: 0.0 for name in OP_COLUMNS}

    # Summing all microbatches leaves one DP rank with 1/dp of the batch.
    tokens_rank = batch.total_tokens / plan.dp
    if not model.is_moe:
        layers = model.layers / plan.pp
        causal_rank = batch.causal_pair_sum / plan.dp
        _add_scaled(out, _dense_attention(
            model, plan.tp, tokens_rank, causal_rank),
                    layers)
        _add_scaled(out, _dense_ffn(model, plan.tp, tokens_rank), layers)
        _add_scaled(out, _dense_once(
            model, plan.tp, plan.pp, tokens_rank,
            batch.batch_size / plan.dp), 1.0)
    else:
        if model.moe_operator_graph != 'deepseek_mha40':
            _legacy_moe_flops(
                out, model, batch, plan, tokens_rank, load_imbalance)
            out['total_flops'] = sum(out.values())
            return out

        sparse_layers = model.sparse_layers / plan.pp
        dense_layers = model.dense_layers / plan.pp
        causal_rank = batch.causal_pair_sum / plan.dp

        # Attention geometry is shared by the dense first layer and the 59
        # MoE layers in the MHA-40 surrogate.
        _add_scaled(out, _dense_attention(
            model, plan.tp, tokens_rank, causal_rank),
                    sparse_layers + dense_layers)

        if sparse_layers:
            out['ffn_norm_flops'] += (
                model.norm_ops_per_element * tokens_rank * model.hidden
                / plan.tp * sparse_layers)
            out['router_flops'] += (
                2 * tokens_rank * model.hidden * model.routed_experts
                * sparse_layers)
            out['router_select_flops'] += (
                (10 * tokens_rank * model.routed_experts
                 + 4 * tokens_rank * model.topk) * sparse_layers)

            if plan.expert_parallel:
                # Match moe_prefill._ep_experts exactly: imbalance and ceil
                # are applied per microbatch, then all microbatches accumulate.
                n_mb = plan.n_microbatches if plan.pp > 1 else 1
                tokens_ep_mb = batch.total_tokens / n_mb
                recv_mb = ceil_div(
                    int(tokens_ep_mb * model.topk * (1 + load_imbalance)),
                    plan.ep)
                recv_rank = recv_mb * n_mb
                routed_inter = model.moe_inter
            else:
                recv_rank = tokens_rank * model.topk
                routed_inter = model.moe_inter / plan.tp
            _add_scaled(
                out,
                _swiglu(recv_rank, model.hidden, routed_inter, 'moe'),
                sparse_layers)

            if model.shared_experts:
                inter_local = (model.moe_inter * model.shared_experts
                               / plan.tp)
                _add_scaled(
                    out,
                    _swiglu(tokens_rank, model.hidden, inter_local,
                            'shared_ffn'),
                    sparse_layers)
            out['moe_reduce_flops'] += (
                2 * model.topk * tokens_rank * model.hidden / plan.tp
                * sparse_layers)
            out['ffn_residual_flops'] += (
                tokens_rank * model.hidden / plan.tp * sparse_layers)

        if dense_layers:
            _add_scaled(out, _dense_ffn(
                model, plan.tp, tokens_rank), dense_layers)

        _add_scaled(out, _dense_once(
            model, plan.tp, plan.pp, tokens_rank,
            batch.batch_size / plan.dp), 1.0)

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
