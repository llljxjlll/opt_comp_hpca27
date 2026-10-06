"""MoE-model prefill (Qwen3 30B A3B).

Attention is shared with the dense path (blocks.attention_block).  The FFN has
two forms:

expert-parallel (vLLM `--enable-expert-parallel`, ep = tp*dp)
    router -> dispatch all-to-all -> local experts (whole, unsharded)
           -> combine all-to-all
    Each rank holds routed_experts/ep complete experts and receives
    total_tokens*topk/ep tokens, inflated by `load_imbalance` because routing is
    not uniform.

tensor-parallel experts (ep = 1)
    every rank computes all `topk` activated experts for its own tokens with
    the expert intermediate dimension sharded over tp, then one TP all-reduce.
    No all-to-all, but topk times the FLOPs per rank.

The all-to-all cost comes from the topology (bisection bandwidth on a mesh,
egress bandwidth on an NVLink domain), replacing the hand-tuned
EP_COMM_MULTIPLIER table in opt_comp_exp2/moe_inference.py.
"""

from __future__ import annotations

from .blocks import (LayerCost, PrefillResult, attention_block, ceil_div,
                     dense_ffn_block)
from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .ops import GPU, OPTICAL, GemmOp, eval_gemm
from .strategy import ParallelPlan
from .workload import PrefillBatch

# routing is not uniform across experts; the busiest rank sets the pace
DEFAULT_LOAD_IMBALANCE = 0.1


def _router(model: ModelView, system: SystemSpec, tokens: int,
            roofline_mode: str) -> LayerCost:
    domain = OPTICAL if system.is_hybrid else GPU
    cost = LayerCost()
    cost.add_op(eval_gemm(
        GemmOp('router', tokens, model.hidden, model.routed_experts,
               domain, system.gemm_precision),
        system.chip, roofline_mode))
    return cost


def _ep_experts(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                tokens_in_ep_group: float, load_imbalance: float,
                roofline_mode: str) -> LayerCost:
    """Dispatch, local expert GEMMs, combine -- for one rank of the EP group."""
    ep = plan.ep
    b = dtype_bytes(system.ep_comm_precision)
    H, mi = model.hidden, model.moe_inter
    experts_local = model.routed_experts // ep
    domain = OPTICAL if system.is_hybrid else GPU

    # tokens this rank receives, with routing imbalance
    recv = ceil_div(int(tokens_in_ep_group * model.topk * (1 + load_imbalance)), ep)

    # each rank owns 1/ep of the distinct tokens and sends topk copies of each
    bytes_out = tokens_in_ep_group / ep * model.topk * H * b
    topo = system.topology.subgroup(ep)
    t_a2a = topo.all2all_ns(bytes_out, ep)

    cost = LayerCost()
    cost.add_time(t_a2a, 'comm_ep_ns')                      # dispatch
    cost.add_op(eval_gemm(
        GemmOp('moe_up', recv, H, 2 * mi, domain, system.gemm_precision,
               read_elems=recv * H + experts_local * 2 * H * mi,
               write_elems=recv * 2 * mi),
        system.chip, roofline_mode))
    cost.add_op(eval_gemm(
        GemmOp('moe_down', recv, mi, H, domain, system.gemm_precision,
               read_elems=recv * mi + experts_local * mi * H,
               write_elems=recv * H),
        system.chip, roofline_mode))
    cost.add_time(t_a2a, 'comm_ep_ns')                      # combine
    return cost


def _tp_experts(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                tokens: int, roofline_mode: str) -> LayerCost:
    """Experts replicated and TP-sharded: topk experts per token, on every rank."""
    cost = dense_ffn_block(model, system, plan.tp, tokens * model.topk,
                           inter_dim=model.moe_inter,
                           roofline_mode=roofline_mode,
                           collective_tokens=tokens)
    return cost


def sparse_layer_cost(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                      tokens: int, pair_sum: float, load_imbalance: float,
    roofline_mode: str = 'max') -> LayerCost:
    cost = attention_block(model, system, plan.tp, tokens, pair_sum, roofline_mode)
    cost = cost + _router(model, system, tokens, roofline_mode)

    if plan.expert_parallel:
        # with DP-attention the ep group spans dp ranks, each holding `tokens`
        cost = cost + _ep_experts(model, system, plan, tokens * plan.dp,
                                  load_imbalance, roofline_mode)
    else:
        cost = cost + _tp_experts(model, system, plan, tokens, roofline_mode)

    if model.shared_experts:
        cost = cost + dense_ffn_block(
            model, system, plan.tp, tokens,
            inter_dim=model.moe_inter * model.shared_experts,
            roofline_mode=roofline_mode)
    return cost


def dense_layer_cost(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                     tokens: int, pair_sum: float,
    roofline_mode: str = 'max') -> LayerCost:
    cost = attention_block(model, system, plan.tp, tokens, pair_sum, roofline_mode)
    cost = cost + dense_ffn_block(model, system, plan.tp, tokens,
                                  roofline_mode=roofline_mode)
    return cost


def run(model: ModelView, system: SystemSpec, batch: PrefillBatch,
        plan: ParallelPlan, roofline_mode: str = 'max',
        load_imbalance: float = DEFAULT_LOAD_IMBALANCE) -> PrefillResult:
    if not model.is_moe:
        raise ValueError(f'{model.name} is dense; use dense_prefill.run')

    notes: list[str] = []
    n_mb = plan.n_microbatches if plan.pp > 1 else 1
    groups = plan.dp * n_mb
    tokens_mb = batch.total_tokens / groups
    pairs_mb = batch.attn_pair_sum / groups
    if batch.seq_mode == 'sample' and groups > 1:
        notes.append('variable-length batch split evenly across dp/microbatches')
    if plan.expert_parallel:
        notes.append(f'expert parallel ep={plan.ep}, '
                     f'{model.routed_experts // plan.ep} experts/rank, '
                     f'imbalance {load_imbalance:.0%}')

    dense_l = model.dense_layers // plan.pp
    sparse_l = model.sparse_layers // plan.pp
    if (model.dense_layers % plan.pp) or (model.sparse_layers % plan.pp):
        notes.append('layer types not evenly divisible by pp; using floor split')

    stage = LayerCost()
    if sparse_l:
        stage = stage + sparse_layer_cost(
            model, system, plan, int(tokens_mb), pairs_mb, load_imbalance,
            roofline_mode).scaled(sparse_l)
    if dense_l:
        stage = stage + dense_layer_cost(
            model, system, plan, int(tokens_mb), pairs_mb,
            roofline_mode).scaled(dense_l)

    if plan.pp > 1:
        act_bytes = tokens_mb * model.hidden * dtype_bytes(system.comm_precision)
        stage.add_time(system.topology.p2p_ns(act_bytes), 'comm_pp_ns')

    work = stage.scaled(n_mb)
    bubble_ns = (plan.pp - 1) * stage.t_ns
    ttft_ns = work.t_ns + bubble_ns

    bd = work.breakdown
    bd.pp_bubble_ns += bubble_ns
    bd.assert_consistent(ttft_ns, f'{model.name} on {system.name} [{plan.label}]')

    return PrefillResult(
        system=system.name, model=model.name, batch_size=batch.batch_size,
        dataset=batch.dataset, seq_mode=batch.seq_mode, plan_label=plan.label,
        plan=plan, ttft_ns=ttft_ns, breakdown=bd,
        total_tokens=batch.total_tokens,
        comm_overlap_mode=system.comm_overlap_mode,
        comm_overlap_scenario=system.comm_overlap_scenario,
        overlap_details=work.overlap_details, notes=notes)
