"""Generate GPT-3 175B prefill timeline figures for the three target systems.

The trace uses the same hardware, topology, roofline, and parallel-plan search
as the main experiment.  Each GEMM starts a compute-service event and an HBM
service event at the same timestamp; the next dependent operation starts after
``max(compute, HBM)``.  Communication is placed after the dependent O/FFN
projection.  Thus the HBM lane is raw service time (and may overlap GEMM),
matching ``hbm_total_ms`` in the analytical model rather than double-counting
it on the critical path.

Default workload: GPT-3 175B, batch 16, 2048 input tokens per request.  Run:

    python -m hpca27.generate_prefill_trace

Outputs are written to ``output/prefill_trace/gpt3_175b_bs16_s2048``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .blocks import shard_attention, tp_allreduce, vector_result
from .evaluate import select_best
from .hardware import SystemSpec, load_systems
from .models import ModelView, get_model
from .ops import GPU, GemmOp, OpResult, eval_gemm
from .strategy import ParallelPlan
from .workload import PrefillBatch


TARGET_SYSTEMS = ('dgx_h100_2x8', 'dgx_b200_1x8', 'wafer_b200_8')
MODEL_NAME = 'GPT3_175B'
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
    trace_end_ns: float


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
                    f'n={result.n}; {result.flops:.6g} FLOP'), **common))
    if result.t_hbm_ns > 0:
        events.append(TraceEvent(
            category='memory', duration_ns=result.t_hbm_ns,
            detail=f'{result.bytes_moved:.6g} bytes', **common))
    return cursor_ns + result.t_ns


def _append_vector(cursor_ns: float, name: str, flops: float,
                   system: SystemSpec) -> float:
    """Advance over a non-GEMM vector op; it is intentionally not a trace lane."""
    return cursor_ns + vector_result(name, flops, system).t_ns


def _append_comm(events: list[TraceEvent], cursor_ns: float, duration_ns: float,
                 op: str, system: str, plan: str, slot: int,
                 layer: int | None, detail: str) -> float:
    if duration_ns > 0:
        events.append(TraceEvent(
            system=system, plan=plan, category='communication', op=op,
            slot=slot, layer=layer, start_ns=cursor_ns,
            duration_ns=duration_ns, detail=detail))
    return cursor_ns + duration_ns


def _layer(cursor_ns: float, events: list[TraceEvent], model: ModelView,
           system: SystemSpec, plan: ParallelPlan, tokens: int,
           pair_sum: float, slot: int, layer: int) -> float:
    """Schedule one dense GPT layer using hpca27.blocks' operator semantics."""
    sh = shard_attention(model, plan.tp)
    chip = system.chip
    precision = system.gemm_precision
    h = model.hidden
    common = dict(system=system.name, plan=plan.label,
                  slot=slot, layer=layer)

    cursor_ns = _append_vector(
        cursor_ns, 'attention_norm',
        model.norm_ops_per_element * tokens * h / plan.tp, system)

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
        cursor_ns, 'softmax', 10.0 * sh.heads_local * pair_sum, system)

    sv = eval_gemm(GemmOp(
        'sv', sh.heads_local, model.head_dim, int(pair_sum), GPU, precision,
        flop_scale=1.0, read_elems=tokens * sh.kv_dim_local,
        write_elems=tokens * sh.q_dim_local, kind='attn'), chip)
    cursor_ns = _append_gemm(events, cursor_ns, sv, **common)

    o_proj = eval_gemm(GemmOp(
        'o_proj', tokens, sh.q_dim_local, h, GPU, precision), chip)
    cursor_ns = _append_gemm(events, cursor_ns, o_proj, **common)
    ar_ns = tp_allreduce(system, plan.tp, tokens, model)
    cursor_ns = _append_comm(
        events, cursor_ns, ar_ns, 'attention_allreduce', **common,
        detail=f'TP={plan.tp}; FP16 activation')
    cursor_ns = _append_vector(
        cursor_ns, 'attention_residual', tokens * h / plan.tp, system)

    cursor_ns = _append_vector(
        cursor_ns, 'ffn_norm',
        model.norm_ops_per_element * tokens * h / plan.tp, system)
    inter_local = model.inter // plan.tp
    ffn_up = eval_gemm(GemmOp(
        'ffn_up', tokens, h, inter_local, GPU, precision), chip)
    cursor_ns = _append_gemm(events, cursor_ns, ffn_up, **common)
    cursor_ns = _append_vector(
        cursor_ns, 'ffn_activation', 8.0 * tokens * inter_local, system)
    ffn_down = eval_gemm(GemmOp(
        'ffn_down', tokens, inter_local, h, GPU, precision), chip)
    cursor_ns = _append_gemm(events, cursor_ns, ffn_down, **common)
    cursor_ns = _append_comm(
        events, cursor_ns, ar_ns, 'ffn_allreduce', **common,
        detail=f'TP={plan.tp}; FP16 activation')
    return _append_vector(
        cursor_ns, 'ffn_residual', tokens * h / plan.tp, system)


def build_system_trace(model: ModelView, system: SystemSpec,
                       batch: PrefillBatch) -> SystemTrace:
    """Build the critical-path trace and verify it against dense_prefill.run."""
    result = select_best(model, system, batch).best
    plan = result.plan
    n_mb = plan.n_microbatches if plan.pp > 1 else 1
    groups = plan.dp * n_mb
    tokens = int(batch.total_tokens / groups)
    pairs = batch.causal_pair_sum / groups
    layers_per_stage = model.layers // plan.pp
    n_slots = n_mb + plan.pp - 1

    events: list[TraceEvent] = []
    cursor_ns = 0.0

    # GPT learned-position embedding add: included in total time but not in the
    # requested GEMM/communication/HBM lanes.
    once_tokens = int(batch.total_tokens / plan.dp)
    cursor_ns = _append_vector(
        cursor_ns, 'embedding_add', once_tokens * model.hidden / plan.tp,
        system)

    slot_bounds = [cursor_ns]
    for slot in range(n_slots):
        for local_layer in range(layers_per_stage):
            cursor_ns = _layer(
                cursor_ns, events, model, system, plan, tokens, pairs,
                slot, local_layer)
        if plan.pp > 1:
            act_bytes = (tokens * model.hidden * 2)  # FP16 communication
            p2p_ns = system.topology.p2p_ns(act_bytes)
            cursor_ns = _append_comm(
                events, cursor_ns, p2p_ns, 'pipeline_p2p', system.name,
                plan.label, slot, None, 'FP16 stage activation')
        slot_bounds.append(cursor_ns)

    cursor_ns = _append_vector(
        cursor_ns, 'final_norm',
        model.norm_ops_per_element * once_tokens * model.hidden / plan.tp,
        system)
    lm_head = eval_gemm(GemmOp(
        'lm_head', batch.batch_size // plan.dp, model.hidden,
        model.vocab // plan.tp, GPU, system.gemm_precision), system.chip)
    cursor_ns = _append_gemm(
        events, cursor_ns, lm_head, system.name, plan.label,
        n_slots, None)

    tolerance_ns = max(1.0, result.ttft_ns * 1e-10)
    if abs(cursor_ns - result.ttft_ns) > tolerance_ns:
        raise AssertionError(
            f'{system.name}: trace {cursor_ns / 1e6:.9f} ms != model '
            f'{result.ttft_ns / 1e6:.9f} ms')
    return SystemTrace(system, plan, result, events, slot_bounds, cursor_ns)


def _event_color(category: str, op: str) -> str:
    if category == 'communication':
        return '#e1812c' if 'allreduce' in op else '#c44e52'
    if category == 'memory':
        return '#55a868'
    colors = {
        'qkv_proj': '#4c72b0', 'qk': '#6b8fd6', 'sv': '#8ca6db',
        'o_proj': '#2f5597', 'ffn_up': '#8172b3',
        'ffn_down': '#5f4b8b', 'lm_head': '#64b5cd',
    }
    return colors.get(op, '#4c72b0')


def _draw_events(ax, events: list[TraceEvent], x_origin_ns: float = 0.0,
                 alpha: float = 0.95) -> None:
    lanes = {'memory': 0, 'communication': 1, 'gemm': 2}
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for event in events:
        grouped[(event.category, event.op)].append(
            ((event.start_ns - x_origin_ns) / 1e6,
             event.duration_ns / 1e6))
    for (category, op), spans in grouped.items():
        ax.broken_barh(
            spans, (lanes[category] - 0.32, 0.64),
            facecolors=_event_color(category, op), edgecolors='none',
            alpha=alpha)
    ax.set_yticks([0, 1, 2], ['HBM access', 'Communication', 'GEMM compute'])
    ax.set_ylim(-0.55, 2.55)
    ax.grid(axis='x', color='#dddddd', linewidth=0.7)
    ax.set_axisbelow(True)


def _load_pyplot():
    cache = Path(os.environ.get('MPLCONFIGDIR', '/tmp/hpca27-matplotlib'))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_overview(traces: list[SystemTrace], path: Path, dpi: int) -> None:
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
        ax.set_xlim(0, max_ms * 1.01)
        ax.set_title(
            f'{trace.system.name}  |  {trace.plan.label}  |  '
            f'TTFT {trace.trace_end_ns / 1e6:.2f} ms', loc='left', fontsize=11)
    axes[-1].set_xlabel('Critical-path time (ms)')
    fig.suptitle(
        'GPT-3 175B Prefill Trace — batch 16, sequence length 2048',
        fontsize=15, fontweight='bold')
    fig.text(
        0.5, 0.008,
        'HBM service overlaps GEMM under the roofline model; communication is serialized after O/FFN projections.',
        ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_layer_detail(traces: list[SystemTrace], path: Path, dpi: int) -> None:
    plt = _load_pyplot()
    fig, axes = plt.subplots(len(traces), 1, figsize=(15, 8.5))
    if len(traces) == 1:
        axes = [axes]
    for ax, trace in zip(axes, traces):
        layer_events = [
            event for event in trace.events
            if event.slot == 0 and event.layer == 0
        ]
        start = min(event.start_ns for event in layer_events)
        end = max(event.end_ns for event in layer_events)
        _draw_events(ax, layer_events, x_origin_ns=start)
        ax.set_xlim(0, (end - start) / 1e6 * 1.015)
        ax.set_title(
            f'{trace.system.name}  |  representative layer '
            f'({(end - start) / 1e6:.3f} ms)', loc='left', fontsize=11)
        # GEMM labels make the detailed trace useful without consulting CSV.
        for event in layer_events:
            if event.category != 'gemm' or event.duration_ns < (end - start) * 0.025:
                continue
            x = (event.start_ns - start + event.duration_ns / 2) / 1e6
            ax.text(x, 2, event.op, ha='center', va='center', fontsize=7,
                    color='white', clip_on=True)
    axes[-1].set_xlabel('Time within representative transformer layer (ms)')
    fig.suptitle(
        'GPT-3 175B Prefill Trace — Representative Layer Detail',
        fontsize=15, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def write_events(traces: list[SystemTrace], path: Path) -> None:
    columns = [
        'system', 'plan', 'category', 'op', 'slot', 'layer',
        'start_ms', 'duration_ms', 'end_ms', 'detail',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for trace in traces:
            writer.writerows(event.csv_row() for event in trace.events)


def write_chrome_trace(traces: list[SystemTrace], path: Path) -> None:
    """Write Chrome/Perfetto-compatible events (timestamps are microseconds)."""
    rows = []
    for pid, trace in enumerate(traces, start=1):
        tids = {'gemm': 1, 'communication': 2, 'memory': 3}
        for event in trace.events:
            rows.append({
                'name': event.op, 'cat': event.category, 'ph': 'X',
                'pid': pid, 'tid': tids[event.category],
                'ts': event.start_ns / 1e3, 'dur': event.duration_ns / 1e3,
                'args': {'system': event.system, 'plan': event.plan,
                         'slot': event.slot, 'layer': event.layer,
                         'detail': event.detail},
            })
    path.write_text(json.dumps({'traceEvents': rows}, indent=2))


def write_summary(traces: list[SystemTrace], path: Path,
                  batch_size: int, seq_len: int) -> None:
    columns = [
        'system', 'model', 'batch_size', 'seq_len', 'total_tokens', 'plan',
        'ttft_ms', 'compute_ms', 'communication_ms', 'hbm_exposed_ms',
        'hbm_total_ms', 'event_count',
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for trace in traces:
            bd = trace.result.breakdown
            writer.writerow({
                'system': trace.system.name, 'model': MODEL_NAME,
                'batch_size': batch_size, 'seq_len': seq_len,
                'total_tokens': batch_size * seq_len,
                'plan': trace.plan.label,
                'ttft_ms': trace.result.ttft_ms,
                'compute_ms': bd.compute_ns / 1e6,
                'communication_ms': bd.comm_ns / 1e6,
                'hbm_exposed_ms': bd.hbm_ns / 1e6,
                'hbm_total_ms': bd.hbm_total_ns / 1e6,
                'event_count': len(trace.events),
            })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument(
        '--systems', default=','.join(TARGET_SYSTEMS),
        help='comma-separated systems (default: the three requested systems)')
    parser.add_argument(
        '--output-dir', type=Path,
        default=REPO_ROOT / 'output' / 'prefill_trace' /
                'gpt3_175b_bs16_s2048')
    parser.add_argument('--dpi', type=int, default=220)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0 or args.seq_len <= 0:
        raise SystemExit('batch-size and seq-len must be positive')
    system_names = tuple(x.strip() for x in args.systems.split(',') if x.strip())
    available = load_systems()
    unknown = sorted(set(system_names) - set(available))
    if unknown:
        raise SystemExit(f'unknown systems: {unknown}; available: {sorted(available)}')

    model = get_model(MODEL_NAME)
    batch = _fixed_batch(args.batch_size, args.seq_len)
    traces = [
        build_system_trace(model, available[name], batch)
        for name in system_names
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overview = args.output_dir / 'prefill_trace_overview.png'
    detail = args.output_dir / 'prefill_trace_layer_detail.png'
    events = args.output_dir / 'prefill_trace_events.csv'
    chrome = args.output_dir / 'prefill_trace_perfetto.json'
    summary = args.output_dir / 'prefill_trace_summary.csv'
    plot_overview(traces, overview, args.dpi)
    plot_layer_detail(traces, detail, args.dpi)
    write_events(traces, events)
    write_chrome_trace(traces, chrome)
    write_summary(traces, summary, args.batch_size, args.seq_len)

    print(f'workload: {MODEL_NAME}, batch={args.batch_size}, seq={args.seq_len}')
    for trace in traces:
        print(f'  {trace.system.name:<18} {trace.plan.label:<16} '
              f'TTFT={trace.result.ttft_ms:.3f} ms  '
              f'events={len(trace.events)}')
    for path in (overview, detail, events, chrome, summary):
        print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
