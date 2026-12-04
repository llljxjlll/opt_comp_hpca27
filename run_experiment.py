#!/usr/bin/env python3
"""Driver for the HPCA'27 distributed prefill experiment.

    python run_experiment.py                                  # full sweep
    python run_experiment.py --models Llama2_70B --batch 16    # one slice
    python run_experiment.py --seq-mode sample                 # variable-length
    python run_experiment.py --detail                          # per-config breakdown

Writes output/prefill_results.csv (one row per configuration, with the
compute/communication breakdown) and output/plan_search.csv (every parallel plan
considered, so the chosen one can be justified).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hpca27 import models, op_flops, report                    # noqa: E402
from hpca27.evaluate import run_prefill, select_best           # noqa: E402
from hpca27.hardware import load_systems                       # noqa: E402
from hpca27.strategy import ParallelPlan                       # noqa: E402
from hpca27.workload import make_batch                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, 'configs', 'experiment.yaml')


def _split(arg: str | None) -> list[str] | None:
    return [x.strip() for x in arg.split(',') if x.strip()] if arg else None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=DEFAULT_CONFIG)
    p.add_argument('--systems', help='comma-separated system names')
    p.add_argument('--models', help='comma-separated model names')
    p.add_argument('--batch', help='comma-separated batch sizes')
    p.add_argument('--dataset', help='comma-separated datasets (code, conv)')
    p.add_argument('--seq-mode', help='mean | sample (comma-separated for both)')
    p.add_argument('--out', help='output directory')
    p.add_argument('--results-csv',
                   help='override only the result CSV path (absolute or relative to cwd)')
    p.add_argument('--breakdown-csv',
                   help='override the six-category TTFT breakdown CSV path')
    p.add_argument('--detail', action='store_true',
                   help='print the full breakdown for every configuration')
    p.add_argument('--column-view', action='store_true',
                   help='also print the per-case table with systems as columns')
    p.add_argument('--max-pp', type=int, default=None,
                   help='cap the pipeline-parallel degree (default: from topology)')
    p.add_argument('--gemm-collective-overlap', choices=('off', 'on'),
                   help='enable/disable TP GEMM+AllReduce tile overlap')
    p.add_argument('--overlap-scenario',
                   choices=('conservative', 'optimistic', 'ideal'),
                   help='calibration/transfer scenario when overlap is on')
    p.add_argument('--overlap-preset',
                   choices=('none', 'opt_elec_only', 'comm_only', 'all'),
                   help='joint optical/electronic and GEMM-collective ablation')
    p.add_argument('--list', action='store_true',
                   help='list the available systems and models, then exit')
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    all_systems = load_systems()
    if args.list:
        print('systems:')
        for s in all_systems.values():
            print(f'  {s.name:<32} {s.describe()}')
        print('models:')
        for name in models.all_models():
            print(f'  {name:<32} {models.get_model(name).describe()}')
        return 0

    sys_names = _split(args.systems) or cfg['systems']
    model_names = _split(args.models) or cfg['models']
    batch_sizes = [int(b) for b in (_split(args.batch) or cfg['batch_sizes'])]
    datasets = _split(args.dataset) or cfg['datasets']
    seq_modes = _split(args.seq_mode) or cfg['seq_modes']

    cm = cfg.get('cost_model', {})
    roofline_mode = cm.get('roofline_mode', 'max')
    load_imbalance = float(cm.get('load_imbalance', 0.1))
    comm_overlap_mode = (args.gemm_collective_overlap
                         or cm.get('gemm_collective_overlap', 'off'))
    overlap_scenario = (args.overlap_scenario
                        or cm.get('overlap_scenario', 'conservative'))
    optical_overlap_override = None
    if args.overlap_preset:
        comm_overlap_mode = ('on' if args.overlap_preset in ('comm_only', 'all')
                             else 'off')
        optical_overlap_override = args.overlap_preset in ('opt_elec_only', 'all')

    st = cfg.get('strategy', {})
    max_pp = args.max_pp if args.max_pp is not None else st.get('max_pp')
    overrides = st.get('plan_override') or {}

    out_cfg = cfg.get('output', {})
    out_dir = args.out or os.path.join(HERE, out_cfg.get('dir', 'output'))
    seed = int(cfg.get('sample_seed', 0))

    unknown = [s for s in sys_names if s not in all_systems]
    if unknown:
        raise SystemExit(f'unknown system(s): {unknown}; '
                         f'available: {sorted(all_systems)}')

    results = []
    all_plan_rows = []
    failures = []

    for model_name in model_names:
        model = models.get_model(model_name)
        for sys_name in sys_names:
            base_system = all_systems[sys_name]
            opt_mode = base_system.overlap_mode
            if optical_overlap_override is not None and base_system.is_hybrid:
                opt_mode = 'pipeline' if optical_overlap_override else 'serial'
            system = replace(
                base_system,
                overlap_mode=opt_mode,
                comm_overlap_mode=comm_overlap_mode,
                comm_overlap_scenario=overlap_scenario)
            for dataset in datasets:
                for seq_mode in seq_modes:
                    for bs in batch_sizes:
                        batch = make_batch(dataset, bs, seq_mode, seed)
                        key = f'{model_name}/{sys_name}'
                        try:
                            if key in overrides:
                                plan = ParallelPlan(**overrides[key])
                                res = run_prefill(model, system, batch, plan,
                                                  roofline_mode, load_imbalance)
                                res.notes.append('plan pinned by config')
                            else:
                                search = select_best(
                                    model, system, batch, roofline_mode,
                                    load_imbalance, max_pp)
                                res = search.best
                                all_plan_rows.extend(report.plan_rows(
                                    search, model_name, sys_name, bs, dataset))
                        except Exception as exc:                # noqa: BLE001
                            failures.append((model_name, sys_name, bs, dataset,
                                             str(exc)))
                            continue
                        results.append(res)
                        if args.detail:
                            report.print_result_detail(res)

    if not results:
        print('no results produced', file=sys.stderr)
        for f in failures:
            print(f'  FAILED {f}', file=sys.stderr)
        return 1

    # group the four hardware configurations of each workload case together
    results = report.sort_results(results, model_names, datasets, batch_sizes,
                                 sys_names)

    if args.column_view:
        report.print_summary(results, sys_names)
        print()
    print(report.format_grouped_table(results))

    results_path = (args.results_csv or os.path.join(
        out_dir, out_cfg.get('results_csv', 'prefill_results.csv')))
    report.write_csv([report.result_row(r) for r in results], results_path,
                     report.RESULT_COLUMNS)
    print(f'wrote {len(results)} rows -> {results_path}')

    breakdown_path = (args.breakdown_csv or os.path.join(
        out_dir, out_cfg.get('breakdown_csv', 'prefill_breakdown.csv')))
    report.write_csv([report.breakdown_row(r) for r in results],
                     breakdown_path, report.BREAKDOWN_COLUMNS)
    print(f'wrote six-way TTFT breakdown -> {breakdown_path}')

    op_rows = []
    for res in results:
        model = models.get_model(res.model)
        batch = make_batch(res.dataset, res.batch_size, res.seq_mode, seed)
        op_rows.append(op_flops.result_row(
            model, batch, res, load_imbalance))
    op_path = os.path.join(
        out_dir, out_cfg.get('op_comp_breakdown_csv',
                             'op_comp_breakdown.csv'))
    report.write_csv(op_rows, op_path, op_flops.FLOP_COLUMNS)
    print(f'wrote per-chip operator FLOPs -> {op_path}')

    overlap_path = os.path.join(
        out_dir, out_cfg.get('overlap_detail_csv', 'overlap_detail.csv'))
    detail_rows = report.overlap_detail_rows(results)
    report.write_csv(detail_rows, overlap_path, report.OVERLAP_DETAIL_COLUMNS)
    print(f'wrote {len(detail_rows)} overlap detail rows -> {overlap_path}')

    table_path = os.path.join(out_dir, out_cfg.get('summary_table',
                                                   'summary_table.txt'))
    report.write_grouped_table(results, table_path)
    print(f'wrote grouped table         -> {table_path}')

    md_path = os.path.join(out_dir, out_cfg.get('summary_table_md',
                                                'summary_table.md'))
    report.write_markdown_table(results, md_path)
    print(f'wrote markdown table        -> {md_path}')

    if all_plan_rows:
        plans_path = os.path.join(out_dir, out_cfg.get('plan_search_csv',
                                                       'plan_search.csv'))
        report.write_csv(all_plan_rows, plans_path, report.PLAN_COLUMNS)
        print(f'wrote {len(all_plan_rows)} plan candidates -> {plans_path}')

    if failures:
        print(f'\n{len(failures)} configuration(s) failed:', file=sys.stderr)
        for model_name, sys_name, bs, ds, err in failures:
            print(f'  {model_name} / {sys_name} / bs{bs} / {ds}: {err}',
                  file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
