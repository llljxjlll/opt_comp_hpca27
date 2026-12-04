"""Chip and system specifications, loaded from configs/systems.yaml.

A chip is described purely by what the cost model needs: peak rate per
precision, HBM bandwidth/capacity, and -- for the optical-electronic hybrid
chip -- the separate optical/electronic peak rates and the hybrid-bonding
bandwidth between the two dies.

Deliberately *not* modelled here: the optical device-level design space
(wavelengths, ADC/DAC counts, die area).  That is opt_comp_exp2's
hardware_model.py; this experiment's independent variables are topology and
parallel strategy, so the chip is a black box with a peak rate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from .topology import Topology, build_topology

_DEFAULT_MFU = {'gemm': 0.8, 'attn': 0.6}


@dataclass(frozen=True)
class ChipSpec:
    name: str
    # peak dense rate in TFLOPS (INT8 in TOPS) keyed by precision label
    peak_tflops: dict[str, float]
    hbm_bw_tbps: float
    hbm_cap_gb: float
    # Precision used to account all HBM reads/writes.  This is deliberately
    # independent of GEMM arithmetic precision for mixed-precision studies.
    hbm_precision: str = 'fp16'
    # optical-electronic hybrid chips only; None for GPUs
    optical_tflops: float | None = None
    electronic_tflops: float | None = None
    hybrid_bonding_bw_tbps: float | None = None
    # achieved fraction of peak, keyed by 'gemm' / 'attn'
    mfu: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_MFU))
    notes: str = ''

    @property
    def is_hybrid(self) -> bool:
        return self.optical_tflops is not None

    def rate_flop_per_ns(self, precision: str, kind: str = 'gemm') -> float:
        """Achieved rate for a GPU-domain op at `precision`."""
        from .units import tflops_to_flop_per_ns
        if precision not in self.peak_tflops:
            raise KeyError(
                f'chip {self.name} has no peak rate for precision {precision!r}; '
                f'known: {sorted(self.peak_tflops)}')
        return tflops_to_flop_per_ns(
            self.peak_tflops[precision] * self.mfu.get(kind, 1.0))

    def optical_flop_per_ns(self, kind: str = 'gemm') -> float:
        from .units import tflops_to_flop_per_ns
        if self.optical_tflops is None:
            raise ValueError(f'chip {self.name} has no optical domain')
        return tflops_to_flop_per_ns(self.optical_tflops * self.mfu.get(kind, 1.0))

    def electronic_flop_per_ns(self, kind: str = 'gemm') -> float:
        from .units import tflops_to_flop_per_ns
        if self.electronic_tflops is None:
            raise ValueError(f'chip {self.name} has no electronic domain')
        return tflops_to_flop_per_ns(
            self.electronic_tflops * self.mfu.get(kind, 1.0))

    @property
    def hbm_b_per_ns(self) -> float:
        from .units import tbps_to_b_per_ns
        return tbps_to_b_per_ns(self.hbm_bw_tbps)

    @property
    def hb_b_per_ns(self) -> float:
        """Optical<->electronic die bandwidth in bytes/ns."""
        from .units import tbps_to_b_per_ns
        if self.hybrid_bonding_bw_tbps is None:
            raise ValueError(f'chip {self.name} has no hybrid bonding link')
        return tbps_to_b_per_ns(self.hybrid_bonding_bw_tbps)


@dataclass(frozen=True)
class SystemSpec:
    name: str
    label: str
    chip: ChipSpec
    n_chips: int
    topology: Topology
    # precision used for the bulk GEMMs and for QK^T
    gemm_precision: str = 'int8'
    qk_precision: str = 'fp16'
    # Precision on the wire.  This experiment explicitly studies 8-bit TP/PP
    # communication independently of the GEMM arithmetic and HBM precisions.
    comm_precision: str = 'fp8'
    # MoE dispatch/combine can legitimately ship FP8 tokens (DeepEP-style)
    ep_comm_precision: str = 'fp8'
    # optical-electronic overlap mode for hybrid chips: 'pipeline' | 'basic' | 'serial'
    overlap_mode: str = 'pipeline'
    overlap_chunks: int = 8
    # GEMM + collective overlap is an experiment/runtime choice.  It is kept
    # on the immutable SystemSpec so every plan evaluated for a configured
    # system sees the same mode and calibration scenario.
    comm_overlap_mode: str = 'off'
    comm_overlap_scenario: str = 'conservative'
    notes: str = ''

    @property
    def is_hybrid(self) -> bool:
        return self.chip.is_hybrid

    def describe(self) -> str:
        return (f'{self.label}: {self.n_chips}x {self.chip.name}, '
                f'{self.topology.describe()}')


def _build_chip(name: str, spec: dict) -> ChipSpec:
    mfu = dict(_DEFAULT_MFU)
    mfu.update(spec.get('mfu', {}))
    return ChipSpec(
        name=name,
        peak_tflops=dict(spec['peak_tflops']),
        hbm_bw_tbps=spec['hbm_bw_tbps'],
        hbm_cap_gb=spec['hbm_cap_gb'],
        hbm_precision=spec.get('hbm_precision', 'fp16'),
        optical_tflops=spec.get('optical_tflops'),
        electronic_tflops=spec.get('electronic_tflops'),
        hybrid_bonding_bw_tbps=spec.get('hybrid_bonding_bw_tbps'),
        mfu=mfu,
        notes=spec.get('notes', ''))


DEFAULT_SYSTEMS_YAML = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'configs', 'systems.yaml')


def load_systems(path: str | None = None) -> dict[str, SystemSpec]:
    path = path or DEFAULT_SYSTEMS_YAML
    with open(path) as f:
        doc = yaml.safe_load(f)

    chips = {name: _build_chip(name, s) for name, s in doc['chips'].items()}

    systems: dict[str, SystemSpec] = {}
    for name, s in doc['systems'].items():
        topo = build_topology(s['topology'])
        n_chips = s.get('n_chips', topo.n_chips)
        if n_chips != topo.n_chips:
            raise ValueError(
                f'system {name}: n_chips={n_chips} disagrees with topology '
                f'({topo.n_chips})')
        systems[name] = SystemSpec(
            name=name,
            label=s.get('label', name),
            chip=chips[s['chip']],
            n_chips=n_chips,
            topology=topo,
            gemm_precision=s.get('gemm_precision', 'int8'),
            qk_precision=s.get('qk_precision', 'fp16'),
            comm_precision=s.get('comm_precision', 'fp8'),
            ep_comm_precision=s.get('ep_comm_precision', 'fp8'),
            overlap_mode=s.get('overlap_mode', 'pipeline'),
            overlap_chunks=s.get('overlap_chunks', 8),
            comm_overlap_mode=s.get('comm_overlap_mode', 'off'),
            comm_overlap_scenario=s.get('comm_overlap_scenario',
                                        'conservative'),
            notes=s.get('notes', ''))
    return systems


DTYPE_BYTES = {'int8': 1, 'fp8': 1, 'fp16': 2, 'bf16': 2, 'fp32': 4}


def dtype_bytes(precision: str) -> int:
    try:
        return DTYPE_BYTES[precision]
    except KeyError:
        raise KeyError(f'unknown precision {precision!r}') from None
