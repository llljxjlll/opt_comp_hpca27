"""CSV output and terminal summary tables."""

from __future__ import annotations

import csv
import os

from .blocks import PrefillResult
from .evaluate import Search

RESULT_COLUMNS = [
    'case', 'system', 'model', 'batch_size', 'dataset', 'seq_mode',
    'total_tokens', 'plan', 'tp', 'dp', 'pp', 'ep',
    'gemm_precision', 'qk_precision', 'hbm_precision',
    'comm_precision', 'ep_comm_precision',
    'gemm_collective_overlap', 'overlap_scenario', 'calibration_method',
    'evidence_level', 'effective_chunks', 'shape_extrapolated',
    'ttft_ms', 'throughput_tok_per_s', 'throughput_req_per_s',
    'compute_ms', 'comm_ms', 'hbm_ms', 'hbm_total_ms',
    'compute_gpu_ms', 'compute_gpu_linear_ms', 'compute_gpu_nonlinear_ms',
    'compute_optical_ms', 'compute_electronic_ms',
    'compute_electronic_exposed_ms',
    'comm_tp_ms', 'comm_ep_ms', 'comm_pp_ms', 'comm_dp_ms',
    'opt_elec_transfer_ms', 'pp_bubble_ms', 'overlap_overhead_ms',
    'opt_elec_overlap_saved_ms', 'tp_overlap_saved_ms',
    'ep_overlap_saved_ms', 'overlap_saved_ms',
    'compute_frac', 'comm_frac', 'hbm_frac', 'notes',
]


def case_key(res: PrefillResult) -> str:
    """Label of the workload case a result belongs to.

    Rows sharing a case label are the configured hardware variants of the same
    workload, and are written adjacently.
    """
    return f'{res.model}/{res.dataset}/bs{res.batch_size}'


def sort_results(results: list[PrefillResult], models: list[str],
                 datasets: list[str], batch_sizes: list[int],
                 systems: list[str]) -> list[PrefillResult]:
    """Order rows so that the systems of one workload case sit together.

    Within each group the ordering follows the sweep configuration, not
    alphabetical order, so the hardware configurations always appear in the
    same sequence.
    """
    def rank(seq, value):
        try:
            return seq.index(value)
        except ValueError:
            return len(seq)

    return sorted(results, key=lambda r: (
        rank(models, r.model),
        rank(datasets, r.dataset),
        rank(batch_sizes, r.batch_size),
        r.seq_mode,
        rank(systems, r.system)))


def result_row(res: PrefillResult) -> dict:
    bd = res.breakdown
    profiles = [d.stats.profile for d in res.overlap_details]
    methods = sorted({p.method for p in profiles})
    evidence = sorted({p.evidence_level for p in profiles})
    chunks = sorted({p.effective_chunks for p in profiles})
    row = {
        'case': case_key(res),
        'system': res.system, 'model': res.model, 'batch_size': res.batch_size,
        'dataset': res.dataset, 'seq_mode': res.seq_mode,
        'total_tokens': res.total_tokens, 'plan': res.plan_label,
        'tp': res.plan.tp, 'dp': res.plan.dp, 'pp': res.plan.pp,
        'ep': res.plan.ep,
        'gemm_precision': res.gemm_precision,
        'qk_precision': res.qk_precision,
        'hbm_precision': res.hbm_precision,
        'comm_precision': res.comm_precision,
        'ep_comm_precision': res.ep_comm_precision,
        'gemm_collective_overlap': res.comm_overlap_mode,
        'overlap_scenario': res.comm_overlap_scenario,
        'calibration_method': ';'.join(methods),
        'evidence_level': ';'.join(evidence),
        'effective_chunks': ';'.join(str(n) for n in chunks),
        'shape_extrapolated': int(any(p.shape_extrapolated for p in profiles)),
        'ttft_ms': round(res.ttft_ms, 4),
        'throughput_tok_per_s': round(res.throughput_tokens_per_s, 1),
        'throughput_req_per_s': round(res.throughput_req_per_s, 3),
        'compute_frac': round(bd.compute_frac, 4),
        'comm_frac': round(bd.comm_frac, 4),
        'hbm_frac': round(bd.hbm_frac, 4),
        'notes': '; '.join(res.notes),
    }
    for k, v in bd.as_ms_dict().items():
        row[k] = round(v, 4)
    return row


BREAKDOWN_COLUMNS = [
    'case', 'system', 'model', 'batch_size', 'dataset', 'seq_mode',
    'total_tokens', 'plan', 'tp', 'dp', 'pp', 'ep',
    'gemm_collective_overlap', 'overlap_scenario',
    'ttft_ms',
    'compute_gpu_linear_ms', 'compute_gpu_nonlinear_ms',
    'comm_exposed_ms', 'hbm_exposed_ms',
    'compute_optical_ms', 'compute_electronic_exposed_ms',
    'breakdown_sum_ms', 'breakdown_error_ms',
    'pp_bubble_ms', 'notes',
]


def breakdown_row(res: PrefillResult) -> dict:
    """One six-way, mutually exclusive TTFT display breakdown."""
    display = res.ttft_breakdown
    display.assert_consistent(
        res.ttft_ns, f'{res.model} on {res.system} [{res.plan_label}]')
    row = {
        'case': case_key(res),
        'system': res.system,
        'model': res.model,
        'batch_size': res.batch_size,
        'dataset': res.dataset,
        'seq_mode': res.seq_mode,
        'total_tokens': res.total_tokens,
        'plan': res.plan_label,
        'tp': res.plan.tp,
        'dp': res.plan.dp,
        'pp': res.plan.pp,
        'ep': res.plan.ep,
        'gemm_collective_overlap': res.comm_overlap_mode,
        'overlap_scenario': res.comm_overlap_scenario,
        'ttft_ms': round(res.ttft_ns / 1e6, 6),
        'breakdown_sum_ms': round(display.total_ns / 1e6, 6),
        'breakdown_error_ms': round(
            (display.total_ns - res.ttft_ns) / 1e6, 12),
        # Retained only as a diagnostic showing how much latency was
        # redistributed across the six categories.
        'pp_bubble_ms': round(res.breakdown.pp_bubble_ns / 1e6, 6),
        'notes': '; '.join(res.notes),
    }
    for key, value in display.as_ms_dict().items():
        row[key] = round(value, 6)
    return row


OVERLAP_DETAIL_COLUMNS = [
    'case', 'system', 'model', 'batch_size', 'dataset', 'plan',
    'comm_overlap_mode', 'overlap_scenario', 'op', 'comm_kind',
    'm', 'k', 'n', 'tp', 'occurrences', 'G_ms', 'C_ms',
    'G_effective_ms', 'C_effective_ms', 'T_serial_ms', 'T_ideal_ms',
    'T_overlap_ms', 'overlap_saved_ms', 'overhead_ms', 'eta', 'eta_raw',
    'chunks', 'calibration_method', 'evidence_level', 'shape_extrapolated',
    'paper_non_overlap_residual_ms',
]


def overlap_detail_rows(results: list[PrefillResult]) -> list[dict]:
    rows = []
    for res in results:
        for record in res.overlap_details:
            st = record.stats
            p = st.profile
            rows.append({
                'case': case_key(res), 'system': res.system,
                'model': res.model, 'batch_size': res.batch_size,
                'dataset': res.dataset, 'plan': res.plan_label,
                'comm_overlap_mode': res.comm_overlap_mode,
                'overlap_scenario': res.comm_overlap_scenario,
                'op': record.op, 'comm_kind': record.comm_kind,
                'm': record.m, 'k': record.k, 'n': record.n,
                'tp': record.tp, 'occurrences': record.occurrences,
                'G_ms': st.t_gemm_ns / 1e6,
                'C_ms': st.t_collective_ns / 1e6,
                'G_effective_ms': st.t_gemm_effective_ns / 1e6,
                'C_effective_ms': st.t_collective_effective_ns / 1e6,
                'T_serial_ms': st.t_serial_ns / 1e6,
                'T_ideal_ms': st.t_ideal_ns / 1e6,
                'T_overlap_ms': st.t_total_ns / 1e6,
                'overlap_saved_ms': st.t_hidden_ns / 1e6,
                'overhead_ms': st.t_overhead_ns / 1e6,
                'eta': p.eta, 'eta_raw': p.eta_raw,
                'chunks': p.effective_chunks,
                'calibration_method': p.method,
                'evidence_level': p.evidence_level,
                'shape_extrapolated': int(p.shape_extrapolated),
                'paper_non_overlap_residual_ms':
                    p.non_overlap_residual_ns / 1e6,
            })
    return rows


PLAN_COLUMNS = ['system', 'model', 'batch_size', 'dataset', 'plan', 'tp', 'dp',
                'pp', 'ep', 'feasible', 'per_chip_gb', 'ttft_ms', 'is_best',
                'reason']


def plan_rows(search: Search, model: str, system: str, batch_size: int,
              dataset: str) -> list[dict]:
    rows = []
    for c in search.candidates:
        rows.append({
            'system': system, 'model': model, 'batch_size': batch_size,
            'dataset': dataset, 'plan': c.plan.label, 'tp': c.plan.tp,
            'dp': c.plan.dp, 'pp': c.plan.pp, 'ep': c.plan.ep,
            'feasible': int(c.result is not None),
            'per_chip_gb': round(c.feasibility.per_chip_gb, 2),
            'ttft_ms': round(c.result.ttft_ms, 4) if c.result else '',
            'is_best': int(c.result is search.best),
            'reason': c.error,
        })
    return rows


def write_csv(rows: list[dict], path: str, columns: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction='ignore',
            lineterminator='\n',
        )
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# terminal tables
# ---------------------------------------------------------------------------

def print_summary(results: list[PrefillResult], systems: list[str]) -> None:
    """One table per (model, batch, dataset), systems across the columns."""
    by_key: dict[tuple, dict[str, PrefillResult]] = {}
    for r in results:
        by_key.setdefault((r.model, r.batch_size, r.dataset, r.seq_mode),
                          {})[r.system] = r

    width = max((len(s) for s in systems), default=10) + 2
    for (model, bs, ds, mode), per_sys in by_key.items():
        title = f'{model}  batch={bs}  dataset={ds}'
        if mode != 'mean':
            title += f'  ({mode})'
        print()
        print(title)
        print('-' * (28 + width * len(systems)))
        hdr = f'{"":<26}' + ''.join(f'{s:>{width}}' for s in systems)
        print(hdr)
        rows = [
            ('plan', lambda r: r.plan_label),
            ('TTFT (ms)', lambda r: f'{r.ttft_ms:.2f}'),
            ('throughput (ktok/s)', lambda r: f'{r.throughput_tokens_per_s / 1e3:.1f}'),
            ('compute (ms)', lambda r: f'{r.breakdown.compute_ns / 1e6:.2f}'),
            ('  comm (ms)', lambda r: f'{r.breakdown.comm_ns / 1e6:.2f}'),
            ('  HBM exposed (ms)', lambda r: f'{r.breakdown.hbm_ns / 1e6:.2f}'),
            ('  HBM total (ms)', lambda r: f'{r.breakdown.hbm_total_ns / 1e6:.2f}'),
            ('  opt<->elec (ms)',
             lambda r: f'{r.breakdown.opt_elec_transfer_ns / 1e6:.2f}'),
            ('  PP bubble (ms)', lambda r: f'{r.breakdown.pp_bubble_ns / 1e6:.2f}'),
            ('  overlap overhead (ms)',
             lambda r: f'{r.breakdown.overlap_overhead_ns / 1e6:.2f}'),
            ('  overlap saved (ms)',
             lambda r: f'{r.breakdown.overlap_saved_ns / 1e6:.2f}'),
            ('comm share', lambda r: f'{r.breakdown.comm_frac:.1%}'),
        ]
        for label, fn in rows:
            cells = ''.join(f'{(fn(per_sys[s]) if s in per_sys else "-"):>{width}}'
                            for s in systems)
            print(f'{label:<26}' + cells)


# ---------------------------------------------------------------------------
# grouped breakdown table, written to a file
# ---------------------------------------------------------------------------

# (column header, extractor, format) -- the breakdown as presented in the paper
TABLE_COLUMNS = [
    ('config', lambda r: r.system, '<24'),
    ('parallel plan', lambda r: r.plan_label, '<18'),
    ('TTFT (ms)', lambda r: f'{r.ttft_ms:.2f}', '>10'),
    ('ktok/s', lambda r: f'{r.throughput_tokens_per_s / 1e3:.1f}', '>9'),
    ('compute', lambda r: f'{r.breakdown.compute_ns / 1e6:.2f}', '>10'),
    ('comm', lambda r: f'{r.breakdown.comm_ns / 1e6:.2f}', '>10'),
    ('HBM exp', lambda r: f'{r.breakdown.hbm_ns / 1e6:.2f}', '>8'),
    ('HBM total', lambda r: f'{r.breakdown.hbm_total_ns / 1e6:.2f}', '>10'),
    ('cmp %', lambda r: f'{r.breakdown.compute_frac:.1%}', '>7'),
    ('comm %', lambda r: f'{r.breakdown.comm_frac:.1%}', '>7'),
    ('TP', lambda r: f'{r.breakdown.comm_tp_ns / 1e6:.2f}', '>9'),
    ('EP a2a', lambda r: f'{r.breakdown.comm_ep_ns / 1e6:.2f}', '>9'),
    ('PP p2p', lambda r: f'{r.breakdown.comm_pp_ns / 1e6:.2f}', '>8'),
    ('PP bubble', lambda r: f'{r.breakdown.pp_bubble_ns / 1e6:.2f}', '>10'),
    ('opt<->elec', lambda r: f'{r.breakdown.opt_elec_transfer_ns / 1e6:.2f}', '>11'),
    ('ovl overhead', lambda r: f'{r.breakdown.overlap_overhead_ns / 1e6:.2f}', '>12'),
    ('TP ovl', lambda r: f'{r.breakdown.tp_overlap_saved_ns / 1e6:.2f}', '>9'),
    ('ovl saved', lambda r: f'{r.breakdown.overlap_saved_ns / 1e6:.2f}', '>10'),
]

_TABLE_LEGEND = """\
Prefill TTFT and compute/communication breakdown.
All times in ms.  The hardware configurations of each workload case are
grouped together; within a group the fastest TTFT is marked with *.

  compute      = compute_gpu + compute_optical + compute_electronic
  comm         = TP all-reduce + EP all-to-all + PP p2p + DP
  HBM exp      = exposed memory stall after compute/HBM roofline overlap
  HBM total    = full raw HBM service time before overlap (diagnostic only;
                 not added to TTFT because HBM exp is already on the critical path)
  opt<->elec   = optical <-> electronic die traffic on the lightening chip
  ovl overhead = resource/control cost introduced by GEMM-collective fusion
  TP ovl       = TP GEMM+AllReduce time hidden by the calibrated tile pipeline
  ovl saved    = optical/electronic + TP + EP overlap saved in total;
                 compute/comm above are the full costs, so with a nonzero
                 ovl saved the percentages can exceed 100%
  TTFT         = compute + comm + HBM exp + opt<->elec + PP bubble
                 + ovl overhead - ovl saved
"""


def format_grouped_table(results: list[PrefillResult]) -> str:
    """Grouped fixed-width table; consecutive rows are one workload case."""
    groups: dict[str, list[PrefillResult]] = {}
    for r in results:
        groups.setdefault(case_key(r), []).append(r)

    headers = [h for h, _, _ in TABLE_COLUMNS]
    specs = [s for _, _, s in TABLE_COLUMNS]
    widths = [max(len(h), int(s[1:])) for h, s in zip(headers, specs)]
    aligns = [s[0] for s in specs]

    def line(cells: list[str]) -> str:
        return ' '.join(f'{c:{a}{w}}' for c, a, w in zip(cells, aligns, widths))

    rule = '-' * (sum(widths) + len(widths) - 1)
    out = [_TABLE_LEGEND, rule, line(headers), rule]

    for case, rows in groups.items():
        best = min(rows, key=lambda r: r.ttft_ns)
        seq = rows[0]
        out.append(f'{case}   ({seq.total_tokens} tokens, '
                   f'{seq.seq_mode} lengths)')
        for r in rows:
            cells = [fn(r) for _, fn, _ in TABLE_COLUMNS]
            cells[0] = ('* ' if r is best else '  ') + cells[0]
            out.append(line(cells))
        out.append(rule)
    return '\n'.join(out) + '\n'


def write_grouped_table(results: list[PrefillResult], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write(format_grouped_table(results))


def format_markdown_table(results: list[PrefillResult]) -> str:
    """Same content as a Markdown table, for pasting into a document."""
    headers = ['case'] + [h for h, _, _ in TABLE_COLUMNS]
    out = ['# Prefill TTFT and compute/communication breakdown', '',
           'All times in ms. See `summary_table.txt` for the column legend.', '',
           '| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join('---' for _ in headers) + '|']
    last_case = None
    for r in results:
        case = case_key(r)
        cells = [case if case != last_case else ''] + \
                [fn(r) for _, fn, _ in TABLE_COLUMNS]
        last_case = case
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def write_markdown_table(results: list[PrefillResult], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write(format_markdown_table(results))


def print_result_detail(res: PrefillResult) -> None:
    print(f'\n{res.model} on {res.system}  [{res.plan_label}]  '
          f'batch={res.batch_size} {res.dataset}/{res.seq_mode}')
    print(f'  TTFT {res.ttft_ms:.3f} ms   '
          f'{res.throughput_tokens_per_s / 1e3:.1f} ktok/s   '
          f'{res.throughput_req_per_s:.2f} req/s')
    print(res.breakdown.pretty())
    for n in res.notes:
        print(f'  note: {n}')
