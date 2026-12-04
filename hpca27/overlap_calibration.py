"""Paper calibration and cross-architecture transfer for GEMM+AllReduce.

Only published throughput labels and explicit assumptions live here.  Workload
code asks for an :class:`OverlapProfile`; it never embeds a paper speedup or
multiplies an end-to-end model time by one.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import yaml

from .hardware import dtype_bytes, load_systems
from .ops import GPU, GemmOp, eval_gemm
from .overlap import OverlapProfile
from .units import tbps_to_b_per_ns


DEFAULT_OVERLAP_YAML = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'configs', 'overlap.yaml')


@dataclass(frozen=True)
class CalibrationPoint:
    l: int
    local_k: int
    speedup: float
    eta_raw: float
    eta_overlap: float
    non_overlap_residual_ns: float


@lru_cache(maxsize=None)
def load_overlap_config(path: str = DEFAULT_OVERLAP_YAML) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    defaults = cfg.get('defaults', {})
    if int(defaults.get('effective_chunks', 8)) < 1:
        raise ValueError('overlap effective_chunks must be >= 1')
    for key in ('gemm_slowdown', 'collective_factor'):
        if float(defaults.get(key, 1.0)) < 1.0:
            raise ValueError(f'overlap {key} must be >= 1 in the first '
                             'implementation')
    return cfg


def _curve_ratios(rows: list[dict]) -> dict[int, float]:
    out = {}
    for row in rows:
        l = int(row['l'])
        serial = float(row['serial_tflops'])
        fused = float(row['fused_tflops'])
        if l in out or serial <= 0 or fused <= 0:
            raise ValueError(f'invalid paper calibration row: {row}')
        out[l] = fused / serial
    return out


def paper_speedups(path: str = DEFAULT_OVERLAP_YAML) -> dict[str, dict[int, float]]:
    paper = load_overlap_config(path)['paper']
    return {name: _curve_ratios(rows) for name, rows in paper.items()}


def inferred_b200_ar_speedups(
        path: str = DEFAULT_OVERLAP_YAML) -> dict[int, float]:
    """B200 RS speedup times the H100 AR/RS ratio at the same L."""
    curves = paper_speedups(path)
    h_ar = curves['h100_gemm_ar']
    h_rs = curves['h100_gemm_rs']
    b_rs = curves['b200_gemm_rs']
    if set(h_ar) != set(h_rs) or set(h_ar) != set(b_rs):
        raise ValueError('H100 AR/RS and B200 RS paper points must share L')
    return {l: b_rs[l] * h_ar[l] / h_rs[l] for l in sorted(h_ar)}


def _reference_system(kind: str):
    systems = load_systems()
    if kind == 'h100_ar':
        return systems['dgx_h100_2x8']
    if kind == 'b200_ar':
        return systems['dgx_b200_1x8']
    raise ValueError(f'unknown overlap calibration kind {kind!r}')


@lru_cache(maxsize=None)
def calibration_points(kind: str, effective_chunks: int = 8,
                       path: str = DEFAULT_OVERLAP_YAML
                       ) -> tuple[CalibrationPoint, ...]:
    """Convert published/inferred pair speedups into transferable eta values."""
    if effective_chunks < 1:
        raise ValueError('effective_chunks must be >= 1')
    curves = paper_speedups(path)
    if kind == 'h100_ar':
        speedups = curves['h100_gemm_ar']
    elif kind == 'b200_ar':
        speedups = inferred_b200_ar_speedups(path)
    else:
        raise ValueError(f'unknown calibration curve {kind!r}')

    system = _reference_system(kind)
    topo = system.topology.subgroup(8)
    points = []
    for l, speedup in sorted(speedups.items()):
        local_k = l // 8
        op = GemmOp(f'paper_{kind}_{l}', l, local_k, l, GPU, 'fp16')
        g = eval_gemm(op, system.chip, 'max').t_ns
        nbytes = l * l * dtype_bytes('fp16')
        c = topo.allreduce_ns(nbytes, 8)
        serial = g + c
        target = serial / speedup
        hideable = (1.0 - 1.0 / effective_chunks) * min(g, c)
        eta_raw = ((serial - target) / hideable
                   if hideable > 0 else 0.0)
        eta = min(1.0, max(0.0, eta_raw))
        prediction = serial - eta * hideable
        # Positive residual means the paper-derived target is faster than pure
        # overlap permits under this analytical G/C decomposition.  It may be
        # algorithm/launch/layout benefit and is never transferred to wafers.
        residual = max(0.0, prediction - target)
        points.append(CalibrationPoint(
            l=l, local_k=local_k, speedup=speedup,
            eta_raw=eta_raw, eta_overlap=eta,
            non_overlap_residual_ns=residual))
    return tuple(points)


def _interp(points: tuple[CalibrationPoint, ...], local_k: int,
            attr: str) -> float:
    if local_k <= 0:
        raise ValueError('local K must be positive')
    if local_k <= points[0].local_k:
        return float(getattr(points[0], attr))
    if local_k >= points[-1].local_k:
        return float(getattr(points[-1], attr))
    x = math.log2(local_k)
    for left, right in zip(points, points[1:]):
        if left.local_k <= local_k <= right.local_k:
            x0, x1 = math.log2(left.local_k), math.log2(right.local_k)
            w = (x - x0) / (x1 - x0)
            a = float(getattr(left, attr))
            b = float(getattr(right, attr))
            return a + w * (b - a)
    raise AssertionError('calibration interpolation failed')


def _shape_is_extrapolated(m: int, k: int, n: int, tp: int,
                           points: tuple[CalibrationPoint, ...]) -> bool:
    if k < points[0].local_k or k > points[-1].local_k or tp != 8:
        return True
    short = min(m, n)
    aspect = max(m, n) / short if short > 0 else float('inf')
    return aspect > 4.0


def overlap_profile(system_name: str, m: int, k: int, n: int, tp: int,
                    mode: str = 'off', scenario: str = 'conservative',
                    path: str = DEFAULT_OVERLAP_YAML) -> OverlapProfile:
    """Build the calibrated profile for one actual workload GEMM.

    Paper speedups calibrate eta only.  The target workload always recomputes
    its own GEMM and topology-specific AllReduce times.
    """
    if mode not in ('off', 'on'):
        raise ValueError(f'comm overlap mode must be off|on, got {mode!r}')
    if scenario not in ('conservative', 'optimistic', 'ideal'):
        raise ValueError('overlap scenario must be '
                         'conservative|optimistic|ideal')
    if mode == 'off' or tp <= 1:
        return OverlapProfile(enabled=False, scenario='off')

    cfg = load_overlap_config(path)
    defaults = cfg['defaults']
    chunks = int(defaults.get('effective_chunks', 8))
    if scenario == 'ideal':
        return OverlapProfile(
            enabled=True, scenario='ideal', method='ideal_pipeline_bound',
            evidence_level='theoretical_upper_bound',
            effective_chunks=chunks, eta=1.0, eta_raw=1.0)

    try:
        spec = cfg['systems'][system_name]
    except KeyError:
        raise KeyError(f'no overlap calibration for system {system_name!r}') from None
    method = spec['method']
    curve_kind = 'h100_ar' if method == 'h100_ar_direct' else 'b200_ar'
    points = calibration_points(curve_kind, chunks, path)
    eta_raw = _interp(points, k, 'eta_raw')
    eta = _interp(points, k, 'eta_overlap')
    residual = _interp(points, k, 'non_overlap_residual_ns')
    shape_extra = _shape_is_extrapolated(m, k, n, tp, points)

    if method == 'h100_ar_direct':
        # Direct only for the paper's 8-GPU NVLink-domain shape family.
        if scenario == 'conservative' and shape_extra:
            eta *= float(spec.get('conservative_transfer', 0.75))
        evidence = ('paper_direct_calibration' if not shape_extra
                    else 'paper_shape_or_topology_extrapolation')
    elif method == 'b200_ar_from_rs':
        factor = float(spec.get(
            f'{scenario}_transfer', 1.0))
        eta *= factor
        evidence = 'paper_indirect_calibration'
    elif method == 'wafer_b200_from_b200_ar':
        eta *= float(spec[f'mesh_transfer_{scenario}'])
        evidence = 'topology_extrapolation'
        residual = 0.0
    elif method == 'lightening_from_wafer_b200':
        eta *= float(spec[f'mesh_transfer_{scenario}'])
        eta *= float(spec[f'optical_tile_factor_{scenario}'])
        evidence = 'architecture_extrapolation'
        residual = 0.0
    else:
        raise ValueError(f'unknown overlap calibration method {method!r}')

    tile_overhead = float(defaults.get('tile_overhead_ns', 0.0))
    tile_overhead += (chunks - 1) * float(spec.get('mesh_tile_sync_ns', 0.0))
    tile_overhead += ((chunks - 1)
                      * float(spec.get('optical_tile_publish_ns', 0.0)))
    if spec.get('interface_transfer_enabled', False):
        # Use the target system's configured wire precision.  This term is
        # disabled unless the architecture explicitly requires the D2D path to
        # cross the optical/electronic interface.
        interface_bw = float(spec['interface_bandwidth_tbps'])
        if interface_bw <= 0:
            raise ValueError('interface_bandwidth_tbps must be positive')
        interface_precision = load_systems()[system_name].comm_precision
        interface_bytes = m * n * dtype_bytes(interface_precision)
        tile_overhead += interface_bytes / tbps_to_b_per_ns(interface_bw)

    gemm_slowdown = (float(defaults.get('gemm_slowdown', 1.0))
                     * float(spec.get('hbm_contention_factor', 1.0)))

    return OverlapProfile(
        enabled=True,
        scenario=scenario,
        method=method,
        evidence_level=evidence,
        effective_chunks=chunks,
        eta=min(1.0, max(0.0, eta)),
        eta_raw=eta_raw,
        gemm_slowdown=gemm_slowdown,
        collective_factor=float(defaults.get('collective_factor', 1.0)),
        tile_overhead_ns=tile_overhead,
        shape_extrapolated=shape_extra,
        non_overlap_residual_ns=residual)
