"""MoE-model prefill.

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

The DeepSeek-V2 MHA-40 logical graph follows MoE_Model_Operator_Alignment:
exact causal attention, fused QKV, vector operators, one dense first layer,
59 MoE layers, and once-only final norm/LM head.  Communication, HBM traffic,
load imbalance, and overlap remain the project's existing performance model.

The all-to-all cost comes from the topology (bisection bandwidth on a mesh,
egress bandwidth on an NVLink domain), replacing the hand-tuned
EP_COMM_MULTIPLIER table in opt_comp_exp2/moe_inference.py.
"""

from __future__ import annotations

from .blocks import (LayerCost, PrefillResult, add_gemm_collective_pair,
                     attention_block, ceil_div, dense_ffn_block,
                     dense_once_cost, tp_allreduce, vector_result)
from .breakdown import TTFTBreakdown
from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .ops import GPU, OPTICAL, GemmOp, eval_gemm
from .strategy import ParallelPlan
from .workload import PrefillBatch

# routing is not uniform across experts; the busiest rank sets the pace
DEFAULT_LOAD_IMBALANCE = 0.1


def _aligned_mha40(model: ModelView) -> bool:
    return model.moe_operator_graph == 'deepseek_mha40'


def _router(model: ModelView, system: SystemSpec, tokens: int,
            roofline_mode: str, aligned: bool) -> LayerCost:
    domain = OPTICAL if system.is_hybrid else GPU
    cost = LayerCost()
    cost.add_op(eval_gemm(
        GemmOp('router', tokens, model.hidden, model.routed_experts,
               domain, system.gemm_precision),
        system.chip, roofline_mode))
    if aligned:
        cost.add_op(vector_result(
            'router_select',
            10 * tokens * model.routed_experts + 4 * tokens * model.topk,
            system))
    return cost


def _ep_experts(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                tokens_in_ep_group: float, load_imbalance: float,
                roofline_mode: str, aligned: bool) -> LayerCost:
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
    if aligned:
        # Keep the full local expert-pool weight reads from the existing HBM
        # model, but expose gate and up as distinct aligned-graph GEMMs.
        for name in ('moe_gate', 'moe_up'):
            cost.add_op(eval_gemm(
                GemmOp(name, recv, H, mi, domain, system.gemm_precision,
                       read_elems=recv * H + experts_local * H * mi,
                       write_elems=recv * mi),
                system.chip, roofline_mode))
        cost.add_op(vector_result('moe_activation', 8 * recv * mi, system))
    else:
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
                tokens: int, roofline_mode: str, aligned: bool) -> LayerCost:
    """Experts replicated and TP-sharded: topk experts per token, on every rank."""
    if not aligned:
        return dense_ffn_block(
            model, system, plan.tp, tokens * model.topk,
            inter_dim=model.moe_inter, roofline_mode=roofline_mode,
            collective_tokens=tokens)
    return _tp_swiglu_branch(
        model, system, plan, tokens * model.topk, model.moe_inter,
        tokens, 'moe', roofline_mode)


def _tp_swiglu_branch(model: ModelView, system: SystemSpec,
                      plan: ParallelPlan, rows: int, inter_dim: int,
                      collective_tokens: int, prefix: str,
                      roofline_mode: str) -> LayerCost:
    """One TP-sharded SwiGLU branch without block-level norm/residual ops."""
    if inter_dim % plan.tp:
        raise ValueError(
            f'{model.name}: inter_dim {inter_dim} not divisible by tp {plan.tp}')
    inter_local = inter_dim // plan.tp
    domain = OPTICAL if system.is_hybrid else GPU
    precision = system.gemm_precision
    h = model.hidden

    cost = LayerCost()
    for suffix in ('gate', 'up'):
        cost.add_op(eval_gemm(
            GemmOp(f'{prefix}_{suffix}', rows, h, inter_local,
                   domain, precision),
            system.chip, roofline_mode))
    cost.add_op(vector_result(
        f'{prefix}_activation', 8 * rows * inter_local, system))
    down = eval_gemm(
        GemmOp(f'{prefix}_down', rows, inter_local, h, domain, precision),
        system.chip, roofline_mode)
    add_gemm_collective_pair(
        cost, down,
        tp_allreduce(system, plan.tp, collective_tokens, model),
        'comm_tp_ns', system, plan.tp)
    return cost


def _shared_experts(model: ModelView, system: SystemSpec,
                    plan: ParallelPlan, tokens: int,
                    roofline_mode: str) -> LayerCost:
    """Combined shared-expert branch (width = shared_experts * expert width)."""
    return _tp_swiglu_branch(
        model, system, plan, tokens,
        model.moe_inter * model.shared_experts,
        tokens, 'shared_ffn', roofline_mode)


def sparse_layer_cost(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                      tokens: int, pair_sum: float, load_imbalance: float,
    roofline_mode: str = 'max') -> LayerCost:
    aligned = _aligned_mha40(model)
    cost = attention_block(
        model, system, plan.tp, tokens, pair_sum, roofline_mode,
        exact_causal=aligned, include_dense_vector_ops=aligned)
    if aligned:
        cost.add_op(vector_result(
            'ffn_norm',
            model.norm_ops_per_element * tokens * model.hidden / plan.tp,
            system))
    cost = cost + _router(model, system, tokens, roofline_mode, aligned)

    if plan.expert_parallel:
        # with DP-attention the ep group spans dp ranks, each holding `tokens`
        cost = cost + _ep_experts(model, system, plan, tokens * plan.dp,
                                  load_imbalance, roofline_mode, aligned)
    else:
        cost = cost + _tp_experts(
            model, system, plan, tokens, roofline_mode, aligned)

    if model.shared_experts:
        if aligned:
            cost = cost + _shared_experts(
                model, system, plan, tokens, roofline_mode)
        else:
            cost = cost + dense_ffn_block(
                model, system, plan.tp, tokens,
                inter_dim=model.moe_inter * model.shared_experts,
                roofline_mode=roofline_mode)

    if aligned:
        # Six routed outputs each require a gate multiply; reducing them takes
        # five adds, followed by one add of the combined shared-expert output.
        cost.add_op(vector_result(
            'moe_reduce', 2 * model.topk * tokens * model.hidden / plan.tp,
            system))
        cost.add_op(vector_result(
            'ffn_residual', tokens * model.hidden / plan.tp, system))
    return cost


def dense_layer_cost(model: ModelView, system: SystemSpec, plan: ParallelPlan,
                     tokens: int, pair_sum: float,
    roofline_mode: str = 'max') -> LayerCost:
    aligned = _aligned_mha40(model)
    cost = attention_block(
        model, system, plan.tp, tokens, pair_sum, roofline_mode,
        exact_causal=aligned, include_dense_vector_ops=aligned)
    cost = cost + dense_ffn_block(model, system, plan.tp, tokens,
                                  roofline_mode=roofline_mode,
                                  include_dense_vector_ops=aligned)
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
    aligned = _aligned_mha40(model)
    pairs_mb = ((batch.causal_pair_sum if aligned else batch.attn_pair_sum)
                / groups)
    if batch.seq_mode == 'sample' and groups > 1:
        notes.append('variable-length batch split evenly across dp/microbatches')
    if plan.expert_parallel:
        notes.append(f'expert parallel ep={plan.ep}, '
                     f'{model.routed_experts // plan.ep} experts/rank, '
                     f'imbalance {load_imbalance:.0%}')

    # Average the two layer types over PP stages.  This preserves all 60 layers
    # for the 1-dense + 59-MoE reference without changing the existing
    # homogeneous-stage pipeline approximation.
    dense_l = model.dense_layers / plan.pp
    sparse_l = model.sparse_layers / plan.pp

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
    if aligned:
        once = dense_once_cost(
            model, system, plan.tp,
            int(batch.total_tokens / plan.dp), batch.batch_size // plan.dp,
            roofline_mode)
        work = work + once
    ttft_ns = work.t_ns + bubble_ns

    # Attribute PP fill/drain to the same six categories as one additional
    # stage per bubble slot, rather than exposing a standalone bubble slice.
    ttft_breakdown = (
        TTFTBreakdown.from_resource_breakdown(work.breakdown)
        + TTFTBreakdown.from_resource_breakdown(stage.breakdown).scaled(
            plan.pp - 1))
    context = f'{model.name} on {system.name} [{plan.label}]'
    ttft_breakdown.assert_consistent(ttft_ns, context)

    bd = work.breakdown
    bd.pp_bubble_ns += bubble_ns
    bd.assert_consistent(ttft_ns, context)

    return PrefillResult(
        system=system.name, model=model.name, batch_size=batch.batch_size,
        dataset=batch.dataset, seq_mode=batch.seq_mode, plan_label=plan.label,
        plan=plan, ttft_ns=ttft_ns, breakdown=bd,
        total_tokens=batch.total_tokens, ttft_breakdown=ttft_breakdown,
        gemm_precision=system.gemm_precision,
        qk_precision=system.qk_precision,
        hbm_precision=system.chip.hbm_precision,
        comm_precision=system.comm_precision,
        ep_comm_precision=system.ep_comm_precision,
        comm_overlap_mode=system.comm_overlap_mode,
        comm_overlap_scenario=system.comm_overlap_scenario,
        overlap_details=work.overlap_details, notes=notes)
