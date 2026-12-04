"""Generate GPT-3 175B prefill timeline figures for the three target systems.

The trace uses the same hardware, topology, roofline, and parallel-plan search
as the main experiment.  Each GEMM starts a compute-service event and an HBM
service event at the same timestamp; the next dependent operation starts after
``max(compute, HBM)``.  Communication is placed after the dependent O/FFN
projection.  Thus the HBM lane is raw service time (and may overlap GEMM),
matching ``hbm_total_ms`` in the analytical model rather than double-counting
it on the critical path.

Default workload: GPT-3 175B, batch 16, 2048 input tokens per request, with
conservative calibrated GEMM--AllReduce overlap enabled.  Run:

    python -m hpca27.generate_prefill_trace

Outputs are written to
``output/prefill_trace/gpt3_175b_bs16_s2048_overlap_on_conservative``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .blocks import shard_attention, tp_allreduce, vector_result
from .evaluate import select_best
from .hardware import SystemSpec, dtype_bytes, load_systems
from .models import ModelView, get_model
from .ops import GPU, GemmOp, OpResult, eval_gemm
from .overlap import CommOverlapStats, gemm_collective_overlap
from .overlap_calibration import overlap_profile
from .strategy import ParallelPlan
from .workload import PrefillBatch


TARGET_SYSTEMS = (
    'dgx_h100_2x8', 'dgx_b200_1x8', 'dgx_b200_4tb', 'wafer_b200_8')
MODEL_NAME = 'GPT3_175B'
TRACE_EFFECTIVE_CHUNKS = 4
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TraceEvent:
    system: str
    plan: str
    category: str
    op: str
    slot: int
    layer: int | None
    start_ns: float
    duration_ns: float
    detail: str = ''
    chunk: int | None = None
    chunks: int | None = None
    pair_id: str = ''
    overlap_enabled: bool = False

    @property
    def end_ns(self) -> float:
        return self.start_ns + self.duration_ns

    def csv_row(self) -> dict[str, object]:
        row = asdict(self)
        row['start_ms'] = self.start_ns / 1e6
        row['duration_ms'] = self.duration_ns / 1e6
        row['end_ms'] = self.end_ns / 1e6
        del row['start_ns']
        del row['duration_ns']
        return row


@dataclass
class SystemTrace:
    system: SystemSpec
    plan: ParallelPlan
    result: object
    events: list[TraceEvent]
    slot_bounds_ns: list[float]
    bubble_span_ns: tuple[float, float] | None
    trace_end_ns: float
    overlap_pairs: list['TracePairRecord']

    @property
    def tp_overlap_saved_ns(self) -> float:
        return sum(pair.stats.t_hidden_ns for pair in self.overlap_pairs)

    @property
    def overlap_overhead_ns(self) -> float:
        return sum(pair.stats.t_overhead_ns for pair in self.overlap_pairs)


@dataclass(frozen=True)
class TracePairRecord:
    op: str
    m: int
    k: int
    n: int
    tp: int
    comm_kind: str
    stats: CommOverlapStats


def _fixed_batch(batch_size: int, seq_len: int) -> PrefillBatch:
    return PrefillBatch(
        dataset=f'fixed_s{seq_len}', seq_mode='fixed',
        seqs=(seq_len,) * batch_size)


def _append_gemm(events: list[TraceEvent], cursor_ns: float,
                 result: OpResult, system: str, plan: str,
                 slot: int, layer: int | None) -> float:
    """Place overlapping GEMM-compute and HBM-service events."""
    common = dict(system=system, plan=plan, op=result.name, slot=slot,
                  layer=layer, start_ns=cursor_ns)
    if result.t_compute_ns > 0:
        events.append(TraceEvent(
            category='gemm', duration_ns=result.t_compute_ns,
            detail=(f'{result.precision} m={result.m} k={result.k} '
                    f'n={result.n}; {result.flops:.6g} FLOP; '
                    f'HBM={result.memory_precision}'), **common))
    if result.t_hbm_ns > 0:
        events.append(TraceEvent(
            category='memory', duration_ns=result.t_hbm_ns,
            detail=(f'{result.bytes_moved:.6g} bytes; '
                    f'precision={result.memory_precision}'), **common))
    return cursor_ns + result.t_ns


def _append_vector(events: list[TraceEvent], cursor_ns: float, name: str,
                   flops: float, system: SystemSpec, plan: str, slot: int,
                   layer: int | None) -> float:
    """Place a vector-compute event on its own trace lane."""
    result = vector_result(name, flops, system)
    if result.t_ns > 0:
        events.append(TraceEvent(
            system=system.name, plan=plan, category='vector', op=name,
            slot=slot, layer=layer, start_ns=cursor_ns,
            duration_ns=result.t_ns,
            detail=(f'{result.flops:.6g} FLOP; domain={result.domain}; '
                    'logical vector/nonlinear op')))
    return cursor_ns + result.t_ns


def _append_comm(events: list[TraceEvent], cursor_ns: float, duration_ns: float,
                 op: str, system: str, plan: str, slot: int,
                 layer: int | None, detail: str) -> float:
    if duration_ns > 0:
        events.append(TraceEvent(
            system=system, plan=plan, category='communication', op=op,
            slot=slot, layer=layer, start_ns=cursor_ns,
            duration_ns=duration_ns, detail=detail))
    return cursor_ns + duration_ns


def _append_gemm_collective(
        events: list[TraceEvent], cursor_ns: float, result: OpResult,
        collective_ns: float, comm_op: str, system: SystemSpec,
        plan: ParallelPlan, slot: int, layer: int,
        overlap_pairs: list[TracePairRecord], trace_chunks: int) -> float:
    """Schedule a calibrated tile producer/consumer pipeline.

    The analytical model specifies the pair makespan but intentionally uses an
    *effective* chunk count rather than pretending to know every physical tile.
    To turn that algebra into a trace, this function interpolates each
    communication chunk's start between two valid schedules:

    * eta=0: the complete GEMM is followed by the complete AllReduce;
    * eta=1: communication chunk i starts as soon as GEMM chunk i and the
      previous communication chunk have completed.

    This construction has the exact model makespan
    ``G' + C' - eta*(1-1/N)*min(G', C') + O`` while preserving producer-before-
    consumer dependencies for every chunk.
    """
    profile = overlap_profile(
        system.name, result.m, result.k, result.n, plan.tp,
        mode=system.comm_overlap_mode,
        scenario=system.comm_overlap_scenario)
    # The trace has an explicit, visualization-local pipeline granularity.
    # Do not change configs/overlap.yaml: the main experiment continues to use
    # its calibrated effective_chunks value independently of this generator.
    if profile.enabled:
        profile = replace(profile, effective_chunks=trace_chunks)
    stats = gemm_collective_overlap(result.t_ns, collective_ns, profile)
    overlap_pairs.append(TracePairRecord(
        op=result.name, m=result.m, k=result.k, n=result.n, tp=plan.tp,
        comm_kind=comm_op, stats=stats))

    if not profile.enabled or collective_ns <= 0:
        cursor_ns = _append_gemm(
            events, cursor_ns, result, system.name, plan.label, slot, layer)
        return _append_comm(
            events, cursor_ns, collective_ns, comm_op, system.name,
            plan.label, slot, layer,
            f'TP={plan.tp}; {system.comm_precision.upper()} activation')

    chunks = profile.effective_chunks
    g_chunk = stats.t_gemm_effective_ns / chunks
    c_chunk = stats.t_collective_effective_ns / chunks
    compute_chunk = (result.t_compute_ns * profile.gemm_slowdown / chunks)
    hbm_chunk = result.t_hbm_ns / chunks
    pair_id = f'slot{slot}.layer{layer}.{result.name}'

    ideal_comm_end = cursor_ns
    for chunk in range(chunks):
        producer_start = cursor_ns + chunk * g_chunk
        producer_end = producer_start + g_chunk
        common = dict(
            system=system.name, plan=plan.label, slot=slot, layer=layer,
            start_ns=producer_start, chunk=chunk + 1, chunks=chunks,
            pair_id=pair_id, overlap_enabled=True)
        detail = (
            f'chunk={chunk + 1}/{chunks}; eta={profile.eta:.4f}; '
            f'scenario={profile.scenario}; method={profile.method}; '
            f'evidence={profile.evidence_level}; '
            f'HBM={result.memory_precision}; '
            f'comm={system.comm_precision}')
        if compute_chunk > 0:
            events.append(TraceEvent(
                category='gemm', op=result.name,
                duration_ns=compute_chunk, detail=detail, **common))
        if hbm_chunk > 0:
            events.append(TraceEvent(
                category='memory', op=result.name,
                duration_ns=hbm_chunk,
                detail=f'{detail}; raw HBM service', **common))

        # Ideal two-stage pipeline start, with the communication engine itself
        # serialized across chunks.
        ideal_start = max(producer_end, ideal_comm_end)
        ideal_comm_end = ideal_start + c_chunk
        serial_start = cursor_ns + stats.t_gemm_effective_ns + chunk * c_chunk
        comm_start = (profile.eta * ideal_start
                      + (1.0 - profile.eta) * serial_start)
        events.append(TraceEvent(
            system=system.name, plan=plan.label, category='communication',
            op=comm_op, slot=slot, layer=layer, start_ns=comm_start,
            duration_ns=c_chunk, detail=detail, chunk=chunk + 1,
            chunks=chunks, pair_id=pair_id, overlap_enabled=True))

    pair_end = cursor_ns + stats.t_total_ns
    last_event_end = max(
        event.end_ns for event in events if event.pair_id == pair_id)
    if last_event_end > pair_end + max(1.0, pair_end * 1e-12):
        raise AssertionError(
            f'{system.name}/{pair_id}: event schedule exceeds calibrated '
            f'pair makespan by {(last_event_end - pair_end) / 1e6:.9f} ms')
    return pair_end


def _layer(cursor_ns: float, events: list[TraceEvent], model: ModelView,
           system: SystemSpec, plan: ParallelPlan, tokens: int,
           pair_sum: float, slot: int, layer: int,
           overlap_pairs: list[TracePairRecord], trace_chunks: int) -> float:
    """Schedule one dense GPT layer using hpca27.blocks' operator semantics."""
    sh = shard_attention(model, plan.tp)
    chip = system.chip
    precision = system.gemm_precision
    h = model.hidden
    common = dict(system=system.name, plan=plan.label,
                  slot=slot, layer=layer)

    cursor_ns = _append_vector(
        events, cursor_ns, 'attention_norm',
        model.norm_ops_per_element * tokens * h / plan.tp,
        system, plan.label, slot, layer)

    qkv = eval_gemm(GemmOp(
        'qkv_proj', tokens, h,
        sh.q_dim_local + 2 * sh.kv_dim_local, GPU, precision), chip)
    cursor_ns = _append_gemm(events, cursor_ns, qkv, **common)

    qk = eval_gemm(GemmOp(
        'qk', sh.heads_local, model.head_dim, int(pair_sum), GPU,
        system.qk_precision, flop_scale=1.0,
        read_elems=tokens * (sh.q_dim_local + sh.kv_dim_local),
        write_elems=0, kind='attn'), chip)
    cursor_ns = _append_gemm(events, cursor_ns, qk, **common)

    cursor_ns = _append_vector(
        events, cursor_ns, 'softmax',
        10.0 * sh.heads_local * pair_sum,
        system, plan.label, slot, layer)

    sv = eval_gemm(GemmOp(
        'sv', sh.heads_local, model.head_dim, int(pair_sum), GPU, precision,
        flop_scale=1.0, read_elems=tokens * sh.kv_dim_local,
        write_elems=tokens * sh.q_dim_local, kind='attn'), chip)
    cursor_ns = _append_gemm(events, cursor_ns, sv, **common)

    o_proj = eval_gemm(GemmOp(
        'o_proj', tokens, sh.q_dim_local, h, GPU, precision), chip)
    ar_ns = tp_allreduce(system, plan.tp, tokens, model)
    cursor_ns = _append_gemm_collective(
        events, cursor_ns, o_proj, ar_ns, 'attention_allreduce',
        system, plan, slot, layer, overlap_pairs, trace_chunks)
    cursor_ns = _append_vector(
        events, cursor_ns, 'attention_residual', tokens * h / plan.tp,
        system, plan.label, slot, layer)

    cursor_ns = _append_vector(
        events, cursor_ns, 'ffn_norm',
        model.norm_ops_per_element * tokens * h / plan.tp,
        system, plan.label, slot, layer)
    inter_local = model.inter // plan.tp
    ffn_up = eval_gemm(GemmOp(
        'ffn_up', tokens, h, inter_local, GPU, precision), chip)
    cursor_ns = _append_gemm(events, cursor_ns, ffn_up, **common)
    cursor_ns = _append_vector(
        events, cursor_ns, 'ffn_activation',
        8.0 * tokens * inter_local,
        system, plan.label, slot, layer)
    ffn_down = eval_gemm(GemmOp(
        'ffn_down', tokens, inter_local, h, GPU, precision), chip)
    cursor_ns = _append_gemm_collective(
        events, cursor_ns, ffn_down, ar_ns, 'ffn_allreduce',
        system, plan, slot, layer, overlap_pairs, trace_chunks)
    return _append_vector(
        events, cursor_ns, 'ffn_residual', tokens * h / plan.tp,
        system, plan.label, slot, layer)


def build_system_trace(model: ModelView, system: SystemSpec,
                       batch: PrefillBatch,
                       trace_chunks: int = TRACE_EFFECTIVE_CHUNKS
                       ) -> SystemTrace:
    """Build a trace with a generator-local GEMM/collective chunk count."""
    if trace_chunks < 1:
        raise ValueError('trace_chunks must be >= 1')
    result = select_best(model, system, batch).best
    plan = result.plan
    n_mb = plan.n_microbatches if plan.pp > 1 else 1
    groups = plan.dp * n_mb
    tokens = int(batch.total_tokens / groups)
    pairs = batch.causal_pair_sum / groups
    layers_per_stage = model.layers // plan.pp
    n_slots = n_mb

    events: list[TraceEvent] = []
    overlap_pairs: list[TracePairRecord] = []
    cursor_ns = 0.0

    # GPT learned-position embedding add.
    once_tokens = int(batch.total_tokens / plan.dp)
    cursor_ns = _append_vector(
        events, cursor_ns, 'embedding_add',
        once_tokens * model.hidden / plan.tp,
        system, plan.label, -1, None)

    slot_bounds = [cursor_ns]
    for slot in range(n_slots):
        for local_layer in range(layers_per_stage):
            cursor_ns = _layer(
                cursor_ns, events, model, system, plan, tokens, pairs,
                slot, local_layer, overlap_pairs, trace_chunks)
        if plan.pp > 1:
            act_bytes = (tokens * model.hidden
                         * dtype_bytes(system.comm_precision))
            p2p_ns = system.topology.p2p_ns(act_bytes)
            cursor_ns = _append_comm(
                events, cursor_ns, p2p_ns, 'pipeline_p2p', system.name,
                plan.label, slot, None,
                f'{system.comm_precision.upper()} stage activation')
        slot_bounds.append(cursor_ns)

    # The analytical model records PP fill/drain as an aggregate bubble rather
    # than charging its internals to compute, communication, or HBM.  Preserve
    # that convention in the trace as an explicitly shaded idle interval.
    bubble_span = None
    if result.breakdown.pp_bubble_ns > 0:
        bubble_span = (cursor_ns,
                       cursor_ns + result.breakdown.pp_bubble_ns)
        cursor_ns = bubble_span[1]

    cursor_ns = _append_vector(
        events, cursor_ns, 'final_norm',
        model.norm_ops_per_element * once_tokens * model.hidden / plan.tp,
        system, plan.label, n_slots, None)
    lm_head = eval_gemm(GemmOp(
        'lm_head', batch.batch_size // plan.dp, model.hidden,
        model.vocab // plan.tp, GPU, system.gemm_precision), system.chip)
    cursor_ns = _append_gemm(
        events, cursor_ns, lm_head, system.name, plan.label,
        n_slots, None)

    trace_saved_ns = sum(x.stats.t_hidden_ns for x in overlap_pairs)
    trace_overhead_ns = sum(x.stats.t_overhead_ns for x in overlap_pairs)
    expected_ns = (
        result.ttft_ns
        + result.breakdown.tp_overlap_saved_ns - trace_saved_ns
        - result.breakdown.overlap_overhead_ns + trace_overhead_ns
    )
    tolerance_ns = max(1.0, expected_ns * 1e-10)
    if abs(cursor_ns - expected_ns) > tolerance_ns:
        raise AssertionError(
            f'{system.name}: trace {cursor_ns / 1e6:.9f} ms != local-chunk '
            f'prediction {expected_ns / 1e6:.9f} ms')
    return SystemTrace(
        system, plan, result, events, slot_bounds, bubble_span, cursor_ns,
        overlap_pairs)


def _event_color(category: str, op: str) -> str:
    if category == 'communication':
        return '#e1812c' if 'allreduce' in op else '#c44e52'
    if category == 'memory':
        return '#55a868'
    if category == 'vector':
        colors = {
            'softmax': '#e377c2',
            'ffn_activation': '#c76da7',
            'attention_norm': '#f0a3d1',
            'ffn_norm': '#f0a3d1',
            'final_norm': '#f0a3d1',
            'attention_residual': '#d99ac5',
            'ffn_residual': '#d99ac5',
            'embedding_add': '#d99ac5',
        }
        return colors.get(op, '#d17bb1')
    colors = {
        'qkv_proj': '#4c72b0', 'qk': '#6b8fd6', 'sv': '#8ca6db',
        'o_proj': '#2f5597', 'ffn_up': '#8172b3',
        'ffn_down': '#5f4b8b', 'lm_head': '#64b5cd',
    }
    return colors.get(op, '#4c72b0')


def _draw_events(ax, events: list[TraceEvent], x_origin_ns: float = 0.0,
                 alpha: float = 0.95) -> None:
    lanes = {'memory': 0, 'communication': 1, 'vector': 2, 'gemm': 3}
    # Mark intervals where a fused pair has both compute and communication in
    # flight.  These bands are deliberately behind the lane events.
    pairs: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list))
    for event in events:
        if event.overlap_enabled and event.pair_id:
            pairs[event.pair_id][event.category].append(
                (event.start_ns, event.end_ns))
    for resources in pairs.values():
        for g_start, g_end in resources.get('gemm', []):
            for c_start, c_end in resources.get('communication', []):
                left, right = max(g_start, c_start), min(g_end, c_end)
                if right > left:
                    ax.axvspan(
                        (left - x_origin_ns) / 1e6,
                        (right - x_origin_ns) / 1e6,
                        color='#f2cf5b', alpha=0.18, zorder=0)

    grouped: dict[tuple[str, str, bool], list[tuple[float, float]]] = (
        defaultdict(list))
    for event in events:
        grouped[(event.category, event.op, event.overlap_enabled)].append(
            ((event.start_ns - x_origin_ns) / 1e6,
             event.duration_ns / 1e6))
    for (category, op, tiled), spans in grouped.items():
        ax.broken_barh(
            spans, (lanes[category] - 0.32, 0.64),
            facecolors=_event_color(category, op),
            edgecolors='white' if tiled else 'none',
            linewidths=0.35 if tiled else 0.0, alpha=alpha, zorder=2)
    ax.set_yticks(
        [0, 1, 2, 3],
        ['HBM access', 'Communication', 'Vector compute', 'GEMM compute'])
    ax.set_ylim(-0.55, 3.55)
    ax.grid(axis='x', color='#dddddd', linewidth=0.7)
    ax.set_axisbelow(True)


def _classic_ring_comm_hbm_fraction(
        trace: SystemTrace, record: TracePairRecord) -> float:
    """Estimate NCCL's HBM share while keeping communication link-bound.

    A classic ring moves ``2*(P-1)/P`` payload bytes over the link per rank.
    Charging one HBM read for the send and one HBM write for the receive gives
    twice that amount of HBM traffic.  Dividing by the unchanged collective
    duration gives the average fraction of peak HBM occupied by NCCL.

    This is deliberately a layer-detail visualization correction.  It does
    not change the main experiment, the communication duration, or the
    critical-path schedule.
    """
    stats = record.stats
    if record.tp <= 1 or stats.t_collective_effective_ns <= 0:
        return 0.0
    payload_bytes = (
        record.m * record.n * dtype_bytes(trace.system.comm_precision))
    link_bytes = 2.0 * (record.tp - 1) / record.tp * payload_bytes
    comm_hbm_bytes = 2.0 * link_bytes
    fraction = (
        comm_hbm_bytes
        / stats.t_collective_effective_ns
        / trace.system.chip.hbm_b_per_ns
    )
    # A link-bound communication assumption requires some HBM capacity to
    # remain.  All current target systems are below this guard.
    return min(0.95, max(0.0, fraction))


def _stretched_service_duration(
        start_ns: float, service_ns: float,
        comm_intervals: list[tuple[float, float]],
        available_fraction: float) -> float:
    """Convert peak-HBM service work into wall time under piecewise sharing."""
    if service_ns <= 0 or available_fraction >= 1.0:
        return service_ns
    cursor = start_ns
    work = service_ns
    for left, right in sorted(comm_intervals):
        if right <= cursor:
            continue
        if cursor < left:
            full_rate_span = left - cursor
            if work <= full_rate_span:
                return cursor + work - start_ns
            work -= full_rate_span
            cursor = left
        if cursor < right:
            shared_span = right - cursor
            capacity = shared_span * available_fraction
            if work <= capacity:
                return cursor + work / available_fraction - start_ns
            work -= capacity
            cursor = right
    return cursor + work - start_ns


def _layer_detail_hbm_contention(
        trace: SystemTrace,
        layer_events: list[TraceEvent],
        ) -> tuple[list[TraceEvent], tuple[float, ...]]:
    """Stretch HBM events only where they overlap link-bound communication."""
    records_by_op: dict[str, TracePairRecord] = {}
    for record in trace.overlap_pairs:
        records_by_op.setdefault(record.op, record)

    comm_by_pair: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for event in layer_events:
        if event.category == 'communication' and event.pair_id:
            comm_by_pair[event.pair_id].append(
                (event.start_ns, event.end_ns))

    fractions: set[float] = set()
    adjusted: list[TraceEvent] = []
    for event in layer_events:
        record = records_by_op.get(event.op)
        intervals = comm_by_pair.get(event.pair_id, [])
        if event.category != 'memory' or record is None or not intervals:
            adjusted.append(event)
            continue
        comm_fraction = _classic_ring_comm_hbm_fraction(trace, record)
        available = 1.0 - comm_fraction
        duration = _stretched_service_duration(
            event.start_ns, event.duration_ns, intervals, available)
        fractions.add(comm_fraction)
        adjusted.append(replace(
            event, duration_ns=duration,
            detail=(f'{event.detail}; layer-detail HBM contention: '
                    f'comm_share={comm_fraction:.4f}, '
                    f'available={available:.4f}, '
                    f'max_stretch={1.0 / available:.4f}x; '
                    'communication duration unchanged/link-bound')))
    return adjusted, tuple(sorted(fractions))


def _load_pyplot():
    cache = Path(os.environ.get('MPLCONFIGDIR', '/tmp/hpca27-matplotlib'))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_overview(traces: list[SystemTrace], path: Path, dpi: int,
                  batch_size: int, seq_len: int, overlap_mode: str,
                  overlap_scenario: str, trace_chunks: int) -> None:
    plt = _load_pyplot()
    fig, axes = plt.subplots(len(traces), 1, figsize=(15, 8.5), sharex=True)
    if len(traces) == 1:
        axes = [axes]
    max_ms = max(t.trace_end_ns for t in traces) / 1e6
    for ax, trace in zip(axes, traces):
        _draw_events(ax, trace.events, alpha=0.9)
        for boundary in trace.slot_bounds_ns[1:-1]:
            ax.axvline(boundary / 1e6, color='#777777', linewidth=0.5,
                       linestyle=':', alpha=0.6)
        if trace.bubble_span_ns is not None:
            left, right = (x / 1e6 for x in trace.bubble_span_ns)
            ax.axvspan(left, right, color='#bbbbbb', alpha=0.24)
            ax.text((left + right) / 2, 1, 'PP bubble', rotation=90,
                    ha='center', va='center', fontsize=8, color='#555555')
        ax.set_xlim(0, max_ms * 1.01)
        ax.set_title(
            f'{trace.system.name}  |  {trace.plan.label}  |  '
            f'TTFT {trace.trace_end_ns / 1e6:.2f} ms  |  '
            f'TP overlap saved '
            f'{trace.tp_overlap_saved_ns / 1e6:.2f} ms',
            loc='left', fontsize=11)
    axes[-1].set_xlabel('Critical-path time (ms)')
    fig.suptitle(
        f'GPT-3 175B Prefill Trace — batch {batch_size}, '
        f'sequence length {seq_len}, overlap {overlap_mode}/{overlap_scenario}, '
        f'trace chunks {trace_chunks}',
        fontsize=15, fontweight='bold')
    fig.text(
        0.5, 0.008,
        'Yellow bands mark GEMM–AllReduce overlap; white tile boundaries show the effective chunk pipeline.',
        ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_layer_detail(traces: list[SystemTrace], path: Path, dpi: int,
                      batch_size: int, seq_len: int, overlap_mode: str,
                      overlap_scenario: str, trace_chunks: int) -> None:
    plt = _load_pyplot()
    fig, axes = plt.subplots(len(traces), 1, figsize=(15, 8.5))
    if len(traces) == 1:
        axes = [axes]
    for ax, trace in zip(axes, traces):
        raw_layer_events = [
            event for event in trace.events
            if event.slot == 0 and event.layer == 0
        ]
        layer_events, comm_hbm_fractions = _layer_detail_hbm_contention(
            trace, raw_layer_events)
        start = min(event.start_ns for event in layer_events)
        end = max(event.end_ns for event in layer_events)
        _draw_events(ax, layer_events, x_origin_ns=start)
        ax.set_xlim(0, (end - start) / 1e6 * 1.015)
        if comm_hbm_fractions:
            comm_share = max(comm_hbm_fractions)
            contention = (
                f' | HBM available {100.0 * (1.0 - comm_share):.1f}%'
                f', max stretch {1.0 / (1.0 - comm_share):.2f}x')
        else:
            contention = ''
        ax.set_title(
            f'{trace.system.name}  |  representative layer, visible span '
            f'{(end - start) / 1e6:.3f} ms{contention}',
            loc='left', fontsize=10)
        # GEMM labels make the detailed trace useful without consulting CSV.
        for event in layer_events:
            if (event.category != 'gemm' or event.overlap_enabled
                    or event.duration_ns < (end - start) * 0.025):
                continue
            x = (event.start_ns - start + event.duration_ns / 2) / 1e6
            ax.text(x, 3, event.op, ha='center', va='center', fontsize=7,
                    color='white', clip_on=True)
        pair_events: dict[str, list[TraceEvent]] = defaultdict(list)
        for event in layer_events:
            if event.pair_id:
                pair_events[event.pair_id].append(event)
        for fused in pair_events.values():
            gemm_tiles = [e for e in fused if e.category == 'gemm']
            if not gemm_tiles:
                continue
            left = min(e.start_ns for e in fused)
            right = max(e.end_ns for e in fused)
            eta = gemm_tiles[0].detail.split('eta=', 1)[1].split(';', 1)[0]
            label = (f'{gemm_tiles[0].op} + AR  '
                     f'N={gemm_tiles[0].chunks}, eta={eta}')
            ax.text(
                ((left + right) / 2 - start) / 1e6, 3.39, label,
                ha='center', va='center', fontsize=6.5, color='#5d4b00',
                clip_on=True)
    axes[-1].set_xlabel('Time within representative transformer layer (ms)')
    fig.suptitle(
        f'GPT-3 175B Prefill Trace — Representative Layer Detail '
        f'(batch {batch_size}, sequence {seq_len}, '
        f'{overlap_mode}/{overlap_scenario}, trace chunks {trace_chunks}; '
        'HBM contention-adjusted, communication link-bound)',
        fontsize=15, fontweight='bold')
    fig.text(
        0.5, 0.008,
        'Layer-detail only: green HBM service is stretched while concurrent '
        'communication consumes classic-ring send/read + receive/write HBM; '
        'orange communication duration is unchanged.',
        ha='center', fontsize=8.5, color='#555555')
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def write_events(traces: list[SystemTrace], path: Path) -> None:
    columns = [
        'system', 'plan', 'category', 'op', 'slot', 'layer',
        'start_ms', 'duration_ms', 'end_ms', 'chunk', 'chunks', 'pair_id',
        'overlap_enabled', 'detail',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for trace in traces:
            writer.writerows(event.csv_row() for event in trace.events)


def write_layer_detail_events(traces: list[SystemTrace], path: Path) -> None:
    """Write the exact adjusted events rendered by ``plot_layer_detail``."""
    columns = [
        'system', 'plan', 'category', 'op', 'slot', 'layer',
        'start_ms', 'duration_ms', 'end_ms',
        'original_duration_ms', 'duration_scale',
        'hbm_contention_adjusted',
        'chunk', 'chunks', 'pair_id', 'overlap_enabled', 'detail',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for trace in traces:
            raw = [
                event for event in trace.events
                if event.slot == 0 and event.layer == 0
            ]
            adjusted, _ = _layer_detail_hbm_contention(trace, raw)
            if len(raw) != len(adjusted):
                raise AssertionError('layer-detail adjustment changed event count')
            for original, event in zip(raw, adjusted):
                row = event.csv_row()
                scale = (event.duration_ns / original.duration_ns
                         if original.duration_ns > 0 else 1.0)
                row.update({
                    'original_duration_ms': original.duration_ns / 1e6,
                    'duration_scale': scale,
                    'hbm_contention_adjusted': (
                        event.duration_ns > original.duration_ns
                        + max(1e-9, original.duration_ns * 1e-12)),
                })
                writer.writerow(row)


def write_chrome_trace(traces: list[SystemTrace], path: Path) -> None:
    """Write Chrome/Perfetto-compatible events (timestamps are microseconds)."""
    rows = []
    for pid, trace in enumerate(traces, start=1):
        tids = {'gemm': 1, 'vector': 2, 'communication': 3, 'memory': 4}
        for event in trace.events:
            rows.append({
                'name': event.op, 'cat': event.category, 'ph': 'X',
                'pid': pid, 'tid': tids[event.category],
                'ts': event.start_ns / 1e3, 'dur': event.duration_ns / 1e3,
                'args': {'system': event.system, 'plan': event.plan,
                         'slot': event.slot, 'layer': event.layer,
                         'chunk': event.chunk, 'chunks': event.chunks,
                         'pair_id': event.pair_id,
                         'overlap_enabled': event.overlap_enabled,
                         'detail': event.detail},
            })
    path.write_text(json.dumps({'traceEvents': rows}, indent=2))


def write_summary(traces: list[SystemTrace], path: Path,
                  batch_size: int, seq_len: int) -> None:
    columns = [
        'system', 'model', 'batch_size', 'seq_len', 'total_tokens', 'plan',
        'gemm_precision', 'hbm_precision', 'comm_precision',
        'gemm_collective_overlap', 'overlap_scenario',
        'ttft_ms', 'compute_ms', 'communication_ms', 'hbm_exposed_ms',
        'hbm_total_ms', 'gemm_compute_service_ms',
        'vector_compute_service_ms', 'trace_communication_service_ms',
        'trace_hbm_service_ms',
        'tp_overlap_saved_ms', 'overlap_overhead_ms', 'calibration_methods',
        'evidence_levels', 'effective_chunks', 'event_count',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for trace in traces:
            bd = trace.result.breakdown
            service_ms = {
                category: sum(
                    event.duration_ns for event in trace.events
                    if event.category == category) / 1e6
                for category in ('gemm', 'vector', 'communication', 'memory')
            }
            writer.writerow({
                'system': trace.system.name, 'model': MODEL_NAME,
                'batch_size': batch_size, 'seq_len': seq_len,
                'total_tokens': batch_size * seq_len,
                'plan': trace.plan.label,
                'gemm_precision': trace.system.gemm_precision,
                'hbm_precision': trace.system.chip.hbm_precision,
                'comm_precision': trace.system.comm_precision,
                'gemm_collective_overlap': trace.system.comm_overlap_mode,
                'overlap_scenario': trace.system.comm_overlap_scenario,
                'ttft_ms': trace.trace_end_ns / 1e6,
                'compute_ms': bd.compute_ns / 1e6,
                'communication_ms': bd.comm_ns / 1e6,
                'hbm_exposed_ms': bd.hbm_ns / 1e6,
                'hbm_total_ms': bd.hbm_total_ns / 1e6,
                'gemm_compute_service_ms': service_ms['gemm'],
                'vector_compute_service_ms': service_ms['vector'],
                'trace_communication_service_ms': service_ms['communication'],
                'trace_hbm_service_ms': service_ms['memory'],
                'tp_overlap_saved_ms': trace.tp_overlap_saved_ns / 1e6,
                'overlap_overhead_ms': trace.overlap_overhead_ns / 1e6,
                'calibration_methods': ';'.join(sorted({
                    pair.stats.profile.method
                    for pair in trace.overlap_pairs})),
                'evidence_levels': ';'.join(sorted({
                    pair.stats.profile.evidence_level
                    for pair in trace.overlap_pairs})),
                'effective_chunks': ';'.join(str(x) for x in sorted({
                    pair.stats.profile.effective_chunks
                    for pair in trace.overlap_pairs})),
                'event_count': len(trace.events),
            })


def write_overlap_pairs(traces: list[SystemTrace], path: Path) -> None:
    """Write auditable calibrated timing for each fused operator archetype."""
    columns = [
        'system', 'plan', 'op', 'occurrences', 'm', 'k', 'n', 'tp',
        'eta', 'effective_chunks', 'scenario', 'calibration_method',
        'evidence_level', 'shape_extrapolated', 'G_ms_per_occurrence',
        'C_ms_per_occurrence', 'T_serial_ms_per_occurrence',
        'T_overlap_ms_per_occurrence', 'overlap_saved_ms_per_occurrence',
        'overlap_saved_ms_total',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for trace in traces:
            grouped: dict[tuple[object, ...], list[TracePairRecord]] = (
                defaultdict(list))
            for record in trace.overlap_pairs:
                profile = record.stats.profile
                key = (
                    record.op, record.m, record.k, record.n, record.tp,
                    record.comm_kind, profile.eta,
                    profile.effective_chunks, profile.scenario,
                    profile.method, profile.evidence_level,
                    profile.shape_extrapolated,
                )
                grouped[key].append(record)
            for records in grouped.values():
                record = records[0]
                stats = record.stats
                profile = stats.profile
                occurrences = len(records)
                divisor = 1e6
                writer.writerow({
                    'system': trace.system.name, 'plan': trace.plan.label,
                    'op': record.op, 'occurrences': occurrences,
                    'm': record.m, 'k': record.k, 'n': record.n,
                    'tp': record.tp, 'eta': profile.eta,
                    'effective_chunks': profile.effective_chunks,
                    'scenario': profile.scenario,
                    'calibration_method': profile.method,
                    'evidence_level': profile.evidence_level,
                    'shape_extrapolated': profile.shape_extrapolated,
                    'G_ms_per_occurrence': stats.t_gemm_ns / divisor,
                    'C_ms_per_occurrence': stats.t_collective_ns / divisor,
                    'T_serial_ms_per_occurrence': stats.t_serial_ns / divisor,
                    'T_overlap_ms_per_occurrence': stats.t_total_ns / divisor,
                    'overlap_saved_ms_per_occurrence':
                        stats.t_hidden_ns / divisor,
                    'overlap_saved_ms_total':
                        sum(x.stats.t_hidden_ns for x in records) / 1e6,
                })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument(
        '--systems', default=','.join(TARGET_SYSTEMS),
        help='comma-separated systems (default: the three requested systems)')
    parser.add_argument(
        '--gemm-collective-overlap', choices=('on', 'off'), default='on',
        help='tile-pipelined GEMM+AllReduce overlap (default: on)')
    parser.add_argument(
        '--overlap-scenario',
        choices=('conservative', 'optimistic', 'ideal'),
        default='conservative', help='overlap calibration scenario')
    parser.add_argument(
        '--trace-chunks', type=int, default=TRACE_EFFECTIVE_CHUNKS,
        help='trace-local GEMM/collective pipeline chunks (default: 4; does '
             'not change the main experiment configuration)')
    parser.add_argument(
        '--output-dir', type=Path,
        help='output directory (default: output/prefill_trace/<workload>)')
    parser.add_argument('--dpi', type=int, default=220)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0 or args.seq_len <= 0 or args.trace_chunks <= 0:
        raise SystemExit('batch-size, seq-len, and trace-chunks must be positive')
    system_names = tuple(x.strip() for x in args.systems.split(',') if x.strip())
    available = load_systems()
    unknown = sorted(set(system_names) - set(available))
    if unknown:
        raise SystemExit(f'unknown systems: {unknown}; available: {sorted(available)}')

    model = get_model(MODEL_NAME)
    batch = _fixed_batch(args.batch_size, args.seq_len)
    selected = [
        replace(
            available[name], comm_overlap_mode=args.gemm_collective_overlap,
            comm_overlap_scenario=args.overlap_scenario)
        for name in system_names
    ]
    traces = [
        build_system_trace(model, system, batch, args.trace_chunks)
        for system in selected
    ]

    output_dir = (args.output_dir or REPO_ROOT / 'output' / 'prefill_trace' /
                  f'gpt3_175b_bs{args.batch_size}_s{args.seq_len}_'
                  f'overlap_{args.gemm_collective_overlap}_'
                  f'{args.overlap_scenario}')
    output_dir.mkdir(parents=True, exist_ok=True)
    overview = output_dir / 'prefill_trace_overview.png'
    detail = output_dir / 'prefill_trace_layer_detail.png'
    events = output_dir / 'prefill_trace_events.csv'
    layer_detail_events = output_dir / 'prefill_trace_layer_detail_events.csv'
    chrome = output_dir / 'prefill_trace_perfetto.json'
    summary = output_dir / 'prefill_trace_summary.csv'
    pairs = output_dir / 'prefill_trace_overlap_pairs.csv'
    plot_overview(
        traces, overview, args.dpi, args.batch_size, args.seq_len,
        args.gemm_collective_overlap, args.overlap_scenario,
        args.trace_chunks)
    plot_layer_detail(
        traces, detail, args.dpi, args.batch_size, args.seq_len,
        args.gemm_collective_overlap, args.overlap_scenario,
        args.trace_chunks)
    write_events(traces, events)
    write_layer_detail_events(traces, layer_detail_events)
    write_chrome_trace(traces, chrome)
    write_summary(traces, summary, args.batch_size, args.seq_len)
    write_overlap_pairs(traces, pairs)

    print(f'workload: {MODEL_NAME}, batch={args.batch_size}, seq={args.seq_len}, '
          f'overlap={args.gemm_collective_overlap}/{args.overlap_scenario}, '
          f'trace_chunks={args.trace_chunks}')
    for trace in traces:
        print(f'  {trace.system.name:<18} {trace.plan.label:<16} '
              f'TTFT={trace.trace_end_ns / 1e6:.3f} ms  '
              f'TP-saved={trace.tp_overlap_saved_ns / 1e6:.3f} ms  '
              f'events={len(trace.events)}')
    for path in (
            overview, detail, events, layer_detail_events, chrome, summary,
            pairs):
        print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
