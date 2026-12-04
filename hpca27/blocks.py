"""Shared building blocks for the dense and MoE prefill graphs.

Both workloads need the same attention block, the same TP all-reduce
accounting, and the same result container, so they live here and
dense_prefill.py / moe_prefill.py only differ in their FFN.

Two conventions worth knowing:

1.  Attention ops are GemmOps whose (m, k, n) are chosen so that 2*m*k*n is the
    right FLOP count, not so that they are literal matrix shapes: with
    P = sum_i(S_i^2) over the requests in the batch, QK^T is
    (heads_local, head_dim, P) with flop_scale=0.5 for causal masking.  HBM
    element counts are always passed explicitly, flash-attention style -- the
    S matrix never round-trips through HBM.

2.  Breakdown attribution keeps the identity sum(fields) == t exactly: an op
    contributes t_compute to its compute bucket and max(0, t - t_compute) --
    the *exposed* memory stall -- to hbm_ns.  The full raw memory service time
    is also accumulated in hbm_total_ns as a diagnostic, but is not added to
    TTFT a second time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .breakdown import Breakdown, TTFTBreakdown
from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .ops import (ELECTRONIC, GPU, OPTICAL, GemmOp, OpResult, VectorOp,
                  eval_gemm, eval_vector)
from .overlap import (CommOverlapStats, OverlapRecord, attention_overlap,
                      gemm_collective_overlap)
from .overlap_calibration import overlap_profile
from .units import ns_to_s


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@dataclass
class PrefillResult:
    system: str
    model: str
    batch_size: int
    dataset: str
    seq_mode: str
    plan_label: str
    plan: object
    ttft_ns: float
    breakdown: Breakdown
    total_tokens: int
    ttft_breakdown: TTFTBreakdown
    gemm_precision: str = 'int8'
    qk_precision: str = 'fp16'
    hbm_precision: str = 'fp16'
    comm_precision: str = 'fp8'
    ep_comm_precision: str = 'fp8'
    comm_overlap_mode: str = 'off'
    comm_overlap_scenario: str = 'conservative'
    overlap_details: list[OverlapRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float:
        return self.ttft_ns / 1e6

    @property
    def throughput_tokens_per_s(self) -> float:
        return self.total_tokens / ns_to_s(self.ttft_ns) if self.ttft_ns > 0 else 0.0

    @property
    def throughput_req_per_s(self) -> float:
        return self.batch_size / ns_to_s(self.ttft_ns) if self.ttft_ns > 0 else 0.0


@dataclass
class LayerCost:
    t_ns: float = 0.0
    breakdown: Breakdown = field(default_factory=Breakdown)
    overlap_details: list[OverlapRecord] = field(default_factory=list)

    def add_op(self, res: OpResult) -> None:
        self.t_ns += res.t_ns
        charge_op(self.breakdown, res)

    def add_time(self, t_ns: float, bucket: str) -> None:
        if t_ns <= 0:
            return
        self.t_ns += t_ns
        setattr(self.breakdown, bucket, getattr(self.breakdown, bucket) + t_ns)

    def __add__(self, other: 'LayerCost') -> 'LayerCost':
        return LayerCost(self.t_ns + other.t_ns,
                         self.breakdown + other.breakdown,
                         self.overlap_details + other.overlap_details)

    def scaled(self, factor: float) -> 'LayerCost':
        return LayerCost(
            self.t_ns * factor,
            self.breakdown.scaled(factor),
            [record.scaled(factor) for record in self.overlap_details])


_COMPUTE_BUCKET = {GPU: 'compute_gpu_ns',
                   OPTICAL: 'compute_optical_ns',
                   ELECTRONIC: 'compute_electronic_ns'}


def charge_op(bd: Breakdown, res: OpResult) -> None:
    """Add one op's time to a Breakdown, preserving sum(fields) == t_ns."""
    bucket = _COMPUTE_BUCKET[res.domain]
    setattr(bd, bucket, getattr(bd, bucket) + res.t_compute_ns)
    if res.domain == GPU:
        split_bucket = ('compute_gpu_nonlinear_ns'
                        if res.operator_class == 'nonlinear'
                        else 'compute_gpu_linear_ns')
        setattr(bd, split_bucket,
                getattr(bd, split_bucket) + res.t_compute_ns)
    elif res.domain == ELECTRONIC:
        # Electronic ops charged normally are outside the special attention
        # pipeline and are therefore fully exposed.  Electronic attention is
        # charged as an aggregate below, where only its pipeline residue is
        # added to this diagnostic.
        bd.compute_electronic_exposed_ns += res.t_compute_ns
    bd.hbm_ns += max(0.0, res.t_ns - res.t_compute_ns)
    bd.hbm_total_ns += res.t_hbm_ns


def vector_result(name: str, flops: float, system: SystemSpec) -> OpResult:
    """Evaluate a logical nonlinear/vector op without inventing HBM traffic."""
    domain = ELECTRONIC if system.is_hybrid else GPU
    return eval_vector(VectorOp(name, flops, domain), system.chip)


def add_gemm_collective_pair(cost: LayerCost, gemm: OpResult,
                             collective_ns: float, comm_bucket: str,
                             system: SystemSpec, tp: int,
                             comm_kind: str = 'tp') -> CommOverlapStats:
    """Charge one producer GEMM and its dependent collective exactly once."""
    profile = overlap_profile(
        system.name, gemm.m, gemm.k, gemm.n, tp,
        mode=system.comm_overlap_mode,
        scenario=system.comm_overlap_scenario)
    stats = gemm_collective_overlap(gemm.t_ns, collective_ns, profile)

    # Keep full compute and communication visible, then credit the hidden
    # interval.  This mirrors the optical/electronic accounting convention.
    charge_op(cost.breakdown, gemm)
    setattr(cost.breakdown, comm_bucket,
            getattr(cost.breakdown, comm_bucket) + collective_ns)
    cost.breakdown.overlap_overhead_ns += stats.t_overhead_ns
    if comm_kind == 'tp':
        cost.breakdown.tp_overlap_saved_ns += stats.t_hidden_ns
    elif comm_kind == 'ep':
        cost.breakdown.ep_overlap_saved_ns += stats.t_hidden_ns
    else:
        raise ValueError(f'unknown overlap communication kind {comm_kind!r}')
    cost.t_ns += stats.t_total_ns
    cost.overlap_details.append(OverlapRecord(
        op=gemm.name, m=gemm.m, k=gemm.k, n=gemm.n, tp=tp,
        comm_kind=comm_kind, stats=stats))
    return stats


# ---------------------------------------------------------------------------
# per-rank tensor geometry under tensor parallelism
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AttnShards:
    heads_local: int
    kv_heads_local: int
    q_dim_local: int
    kv_dim_local: int
    kv_replicated: bool


def shard_attention(model: ModelView, tp: int) -> AttnShards:
    if model.heads % tp:
        raise ValueError(f'{model.name}: heads {model.heads} not divisible by tp {tp}')
    heads_local = model.heads // tp
    if model.kv_heads >= tp:
        kv_heads_local = ceil_div(model.kv_heads, tp)
        replicated = bool(model.kv_heads % tp)
    else:
        # vLLM replicates KV heads when tp exceeds their count
        kv_heads_local = 1
        replicated = True
    return AttnShards(
        heads_local=heads_local,
        kv_heads_local=kv_heads_local,
        q_dim_local=heads_local * model.head_dim,
        kv_dim_local=kv_heads_local * model.head_dim,
        kv_replicated=replicated)


# ---------------------------------------------------------------------------
# attention block
# ---------------------------------------------------------------------------

def attention_block(model: ModelView, system: SystemSpec, tp: int,
                    tokens: int, pair_sum: float,
                    roofline_mode: str = 'max', *,
                    exact_causal: bool = False,
                    include_dense_vector_ops: bool = False) -> LayerCost:
    """Q/K/V projections, causal attention, and O_proj for one layer, one rank.

    `tokens` is the number of tokens this rank's attention sees.  Aligned dense
    and MoE models pass exact causal pairs with ``exact_causal=True``.  The TP
    all-reduce after O_proj is added here.
    """
    chip = system.chip
    sh = shard_attention(model, tp)
    prec = system.gemm_precision
    hybrid = system.is_hybrid
    gemm_domain = OPTICAL if hybrid else GPU
    # the requirement: GPUs compute QK^T in FP16; hybrid chips run it on the
    # electronic die at its own rate
    qk_domain = ELECTRONIC if hybrid else GPU
    qk_prec = prec if hybrid else system.qk_precision

    H = model.hidden

    if model.qkv_fused:
        projections = [GemmOp(
            'qkv_proj', tokens, H,
            sh.q_dim_local + 2 * sh.kv_dim_local, gemm_domain, prec)]
    else:
        projections = [
            GemmOp('q_proj', tokens, H, sh.q_dim_local, gemm_domain, prec),
            GemmOp('k_proj', tokens, H, sh.kv_dim_local, gemm_domain, prec),
            GemmOp('v_proj', tokens, H, sh.kv_dim_local, gemm_domain, prec),
        ]

    causal_scale = 1.0 if exact_causal else 0.5
    valid_pairs = pair_sum if exact_causal else pair_sum * 0.5

    # 2*m*k*n = 2 * heads_local * head_dim * pair_sum = QK^T FLOPs; halved for
    # causal masking.  Flash-attention: read Q/K, keep S on chip.
    qk = GemmOp('qk', sh.heads_local, model.head_dim, int(pair_sum),
                qk_domain, qk_prec, flop_scale=causal_scale,
                read_elems=tokens * (sh.q_dim_local + sh.kv_dim_local),
                write_elems=0, kind='attn')
    sv = GemmOp('sv', sh.heads_local, model.head_dim, int(pair_sum),
                gemm_domain, prec, flop_scale=causal_scale,
                read_elems=tokens * sh.kv_dim_local,
                write_elems=tokens * sh.q_dim_local, kind='attn')
    o = GemmOp('o_proj', tokens, sh.q_dim_local, H, gemm_domain, prec)

    r_projections = [eval_gemm(x, chip, roofline_mode) for x in projections]
    r_qk = eval_gemm(qk, chip, roofline_mode)
    r_sv = eval_gemm(sv, chip, roofline_mode)
    r_o = eval_gemm(o, chip, roofline_mode)

    cost = LayerCost()
    if include_dense_vector_ops:
        # Useful-work accounting is TP-sharded so the aggregate across the TP
        # group matches the full-model alignment trace.
        cost.add_op(vector_result(
            'attention_norm', model.norm_ops_per_element * tokens * H / tp,
            system))

    rope = None
    if include_dense_vector_ops and model.position_type == 'rope':
        rope = vector_result(
            'rope', 3 * tokens * (sh.q_dim_local + sh.kv_dim_local), system)
    softmax_factor = 10.0 if include_dense_vector_ops else 5.0
    softmax_flops = softmax_factor * sh.heads_local * valid_pairs
    softmax = vector_result('softmax', softmax_flops, system)

    if hybrid:
        # optical <-> electronic die traffic: Q/K over, the attention weight
        # matrix back for SV
        b = dtype_bytes(prec)
        to_elec = tokens * (sh.q_dim_local + sh.kv_dim_local) * b / chip.hb_b_per_ns
        from_elec = sh.heads_local * valid_pairs * b / chip.hb_b_per_ns
        if include_dense_vector_ops:
            t_softmax = softmax.t_compute_ns
        else:
            # Preserve the pre-alignment MoE assumption: five equivalent ops
            # per causal element at the electronic attention rate.
            t_softmax = softmax_flops / chip.electronic_flop_per_ns('attn')
        t_elec = r_qk.t_compute_ns + t_softmax
        if rope is not None:
            t_elec += rope.t_compute_ns

        if model.qkv_fused:
            t_q, t_k, t_v = r_projections[0].t_ns, 0.0, 0.0
        else:
            t_q, t_k, t_v = (r.t_ns for r in r_projections)

        st = attention_overlap(
            t_q=t_q, t_k=t_k, t_v=t_v, t_sv=r_sv.t_ns,
            t_elec_qk=t_elec, t_to_elec=to_elec, t_from_elec=from_elec,
            mode=system.overlap_mode, n_chunks=system.overlap_chunks)

        # Charge the *serial* cost of every part, then credit back what the
        # pipeline hid.  Because t_serial = t_optical + t_elec + t_transfer and
        # st.t_saved_ns = t_serial - t_total exactly, the breakdown sums to
        # t_total by construction -- and the reader still sees the full
        # electronic and die-to-die cost rather than only its exposed residue.
        for r in (*r_projections, r_sv):
            charge_op(cost.breakdown, r)          # contributes t_optical
        cost.breakdown.compute_electronic_ns += t_elec
        # The overlap model treats electronic work and die-to-die transfer as
        # one dependency path.  Its residual above the optical makespan is the
        # exposed electrical-side path; retain it as a diagnostic split while
        # the full electronic and transfer costs remain in the exact identity.
        cost.breakdown.compute_electronic_exposed_ns += (
            st.t_exposed_electronic_ns)
        cost.breakdown.opt_elec_transfer_ns += to_elec + from_elec
        cost.breakdown.opt_elec_overlap_saved_ns += st.t_saved_ns
        cost.t_ns += st.t_total_ns
    else:
        for r in r_projections:
            cost.add_op(r)
        if rope is not None:
            cost.add_op(rope)
        cost.add_op(r_qk)
        if include_dense_vector_ops:
            cost.add_op(softmax)
        cost.add_op(r_sv)

    add_gemm_collective_pair(
        cost, r_o, tp_allreduce(system, tp, tokens, model),
        'comm_tp_ns', system, tp)
    if include_dense_vector_ops:
        cost.add_op(vector_result('attention_residual', tokens * H / tp,
                                  system))
    return cost


# ---------------------------------------------------------------------------
# dense FFN (also used for MoE shared experts and MoE dense layers)
# ---------------------------------------------------------------------------

def dense_ffn_block(model: ModelView, system: SystemSpec, tp: int, tokens: int,
                    inter_dim: int | None = None,
                    roofline_mode: str = 'max',
                    collective_tokens: int | None = None, *,
                    include_dense_vector_ops: bool = False) -> LayerCost:
    """Model-specific dense FFN including the down-projection AllReduce."""
    inter = model.inter if inter_dim is None else inter_dim
    if inter % tp:
        raise ValueError(f'{model.name}: inter_dim {inter} not divisible by tp {tp}')
    inter_local = inter // tp
    domain = OPTICAL if system.is_hybrid else GPU
    prec = system.gemm_precision
    H = model.hidden

    cost = LayerCost()
    if include_dense_vector_ops:
        cost.add_op(vector_result(
            'ffn_norm', model.norm_ops_per_element * tokens * H / tp,
            system))

    if model.ffn_type == 'swiglu':
        if include_dense_vector_ops:
            # Dense alignment trace keeps gate and up as distinct GEMMs.
            cost.add_op(eval_gemm(
                GemmOp('ffn_gate', tokens, H, inter_local, domain, prec),
                system.chip, roofline_mode))
            cost.add_op(eval_gemm(
                GemmOp('ffn_up', tokens, H, inter_local, domain, prec),
                system.chip, roofline_mode))
        else:
            # Preserve the existing fused MoE/shared-expert execution path.
            cost.add_op(eval_gemm(
                GemmOp('ffn_up', tokens, H, 2 * inter_local, domain, prec),
                system.chip, roofline_mode))
    elif model.ffn_type == 'gelu':
        cost.add_op(eval_gemm(
            GemmOp('ffn_up', tokens, H, inter_local, domain, prec),
            system.chip, roofline_mode))
    else:
        raise ValueError(f'{model.name}: unsupported FFN type {model.ffn_type!r}')

    if include_dense_vector_ops:
        # Both the alignment's GELU and SiLU+multiply conventions use eight
        # equivalent vector ops per intermediate element.
        cost.add_op(vector_result(
            'ffn_activation', 8 * tokens * inter_local, system))

    down = eval_gemm(
        GemmOp('ffn_down', tokens, inter_local, H, domain, prec),
        system.chip, roofline_mode)
    add_gemm_collective_pair(
        cost, down, tp_allreduce(
            system, tp,
            tokens if collective_tokens is None else collective_tokens,
            model),
        'comm_tp_ns', system, tp)
    if include_dense_vector_ops:
        cost.add_op(vector_result('ffn_residual', tokens * H / tp, system))
    return cost


def dense_once_cost(model: ModelView, system: SystemSpec, tp: int,
                    tokens: int, requests: int,
                    roofline_mode: str = 'max') -> LayerCost:
    """Embedding/final-norm/last-token LM-head work outside layer repeats."""
    cost = LayerCost()
    H = model.hidden
    if model.position_type == 'learned':
        cost.add_op(vector_result('embedding_add', tokens * H / tp, system))
    cost.add_op(vector_result(
        'final_norm', model.norm_ops_per_element * tokens * H / tp, system))

    if model.vocab % tp:
        raise ValueError(f'{model.name}: vocab {model.vocab} not divisible by tp {tp}')
    domain = OPTICAL if system.is_hybrid else GPU
    lm_head = GemmOp('lm_head', requests, H, model.vocab // tp,
                     domain, system.gemm_precision)
    cost.add_op(eval_gemm(lm_head, system.chip, roofline_mode))
    return cost


# ---------------------------------------------------------------------------
# collectives
# ---------------------------------------------------------------------------

def tp_allreduce(system: SystemSpec, tp: int, tokens: int,
                 model: ModelView) -> float:
    """Time of one TP all-reduce over the layer's activations, in ns."""
    if tp <= 1:
        return 0.0
    nbytes = tokens * model.hidden * dtype_bytes(system.comm_precision)
    return system.topology.subgroup(tp).allreduce_ns(nbytes, tp)
