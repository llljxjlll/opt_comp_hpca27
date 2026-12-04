"""Dense-model prefill aligned to the model-specific logical operator graph.

Per layer, per rank:

    norm -> QKV projection -> [RoPE] -> QK^T -> softmax -> probability*V
         -> o_proj -> [TP all-reduce] -> residual
    norm -> SwiGLU(gate/up) or GELU(up) -> activation -> ffn_down
         -> [TP all-reduce] -> residual

GPT uses fused QKV plus a two-matrix GELU FFN; Llama uses separate Q/K/V plus
three-matrix SwiGLU.  Embedding-add (GPT), final norm, and last-token LM head
are charged once per prefill batch.

Pipeline parallelism, when used, splits the layers across pp stages and the
requests of a dp group into `n_microbatches`; the makespan of a pp-stage
pipeline over M microbatches is (M + pp - 1) stage times, so the (pp-1) extra
stage times are reported as `pp_bubble_ns`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import (LayerCost, PrefillResult, attention_block,
                     dense_ffn_block, dense_once_cost)
from .breakdown import TTFTBreakdown
from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .strategy import ParallelPlan
from .workload import PrefillBatch


def layer_cost(model: ModelView, system: SystemSpec, plan: ParallelPlan,
               tokens: int, pair_sum: float,
               roofline_mode: str = 'max') -> LayerCost:
    """One transformer layer on one rank."""
    cost = attention_block(
        model, system, plan.tp, tokens, pair_sum, roofline_mode,
        exact_causal=True, include_dense_vector_ops=True)
    cost = cost + dense_ffn_block(model, system, plan.tp, tokens,
                                  roofline_mode=roofline_mode,
                                  include_dense_vector_ops=True)
    return cost


def run(model: ModelView, system: SystemSpec, batch: PrefillBatch,
        plan: ParallelPlan, roofline_mode: str = 'max') -> PrefillResult:
    if model.is_moe:
        raise ValueError(f'{model.name} is MoE; use moe_prefill.run')

    notes: list[str] = []

    # a dp replica handles 1/dp of the requests; pp splits those into microbatches
    n_mb = plan.n_microbatches if plan.pp > 1 else 1
    groups = plan.dp * n_mb
    tokens_mb = batch.total_tokens / groups
    # Exact causal pairs are additive over requests, so an even request split
    # divides them by the same number of groups.
    pairs_mb = batch.causal_pair_sum / groups
    if batch.seq_mode == 'sample' and groups > 1:
        notes.append('variable-length batch split evenly across dp/microbatches')

    layers_per_stage = model.layers // plan.pp
    lc = layer_cost(model, system, plan, int(tokens_mb), pairs_mb, roofline_mode)
    stage = lc.scaled(layers_per_stage)

    if plan.pp > 1:
        act_bytes = tokens_mb * model.hidden * dtype_bytes(system.comm_precision)
        stage.add_time(system.topology.p2p_ns(act_bytes), 'comm_pp_ns')

    work = stage.scaled(n_mb)
    bubble_ns = (plan.pp - 1) * stage.t_ns
    once = dense_once_cost(
        model, system, plan.tp,
        int(batch.total_tokens / plan.dp), batch.batch_size // plan.dp,
        roofline_mode)
    work = work + once
    ttft_ns = work.t_ns + bubble_ns

    # Display the PP fill/drain as one additional stage breakdown per bubble
    # slot.  This preserves TTFT while avoiding a seventh stacked category.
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
