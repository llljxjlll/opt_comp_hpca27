"""Time breakdown with an enforced consistency identity.

The breakdown is only useful if it adds up to the reported TTFT.  Every field
is a *contribution* to the critical path, and

    sum(positive fields) - sum(overlap-saved fields) == ttft_ns

is asserted for every result (see `assert_consistent`).  This is the same guard
opt_comp_exp2/rebuttal/energy_breakdown.py applies to its energy split, moved
into the core so a breakdown can never silently drift from the total.

Optical/electronic attention overlap and GEMM/collective overlap are tracked
separately so their assumptions cannot be silently mixed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

_TOLERANCE_NS = 1e-6


@dataclass
class Breakdown:
    # compute
    compute_gpu_ns: float = 0.0
    compute_optical_ns: float = 0.0
    compute_electronic_ns: float = 0.0
    # compute diagnostics used to present architecture-specific splits
    compute_gpu_linear_ns: float = 0.0
    compute_gpu_nonlinear_ns: float = 0.0
    compute_electronic_exposed_ns: float = 0.0
    # memory
    hbm_ns: float = 0.0             # exposed HBM stall on the critical path
    hbm_total_ns: float = 0.0       # full raw HBM service time (diagnostic only)
    # communication
    comm_tp_ns: float = 0.0           # TP all-reduce (after O_proj, after FFN2)
    comm_ep_ns: float = 0.0           # MoE dispatch + combine all-to-all
    comm_pp_ns: float = 0.0           # pipeline stage-boundary p2p
    comm_dp_ns: float = 0.0           # attention-DP gather/scatter, if used
    # on-chip optical <-> electronic die traffic
    opt_elec_transfer_ns: float = 0.0
    # pipeline-parallel bubble
    pp_bubble_ns: float = 0.0
    # positive resource/control cost introduced by GEMM-collective fusion
    overlap_overhead_ns: float = 0.0
    # negative contributions: time hidden by independent overlap mechanisms
    opt_elec_overlap_saved_ns: float = 0.0
    tp_overlap_saved_ns: float = 0.0
    ep_overlap_saved_ns: float = 0.0

    _POSITIVE = ('compute_gpu_ns', 'compute_optical_ns', 'compute_electronic_ns',
                 'hbm_ns', 'comm_tp_ns', 'comm_ep_ns', 'comm_pp_ns',
                 'comm_dp_ns', 'opt_elec_transfer_ns', 'pp_bubble_ns',
                 'overlap_overhead_ns')
    _SAVED = ('opt_elec_overlap_saved_ns', 'tp_overlap_saved_ns',
              'ep_overlap_saved_ns')
    # Diagnostic fields are accumulated and reported, but are not additive
    # contributions to TTFT.  hbm_ns already contains the exposed portion.
    _DIAGNOSTIC = ('hbm_total_ns', 'compute_gpu_linear_ns',
                   'compute_gpu_nonlinear_ns',
                   'compute_electronic_exposed_ns')

    # -- algebra -----------------------------------------------------------
    def __add__(self, other: 'Breakdown') -> 'Breakdown':
        return Breakdown(**{f.name: getattr(self, f.name) + getattr(other, f.name)
                            for f in fields(self)})

    def scaled(self, factor: float) -> 'Breakdown':
        return Breakdown(**{f.name: getattr(self, f.name) * factor
                            for f in fields(self)})

    # -- derived quantities ------------------------------------------------
    @property
    def compute_ns(self) -> float:
        return (self.compute_gpu_ns + self.compute_optical_ns
                + self.compute_electronic_ns)

    @property
    def comm_ns(self) -> float:
        return (self.comm_tp_ns + self.comm_ep_ns + self.comm_pp_ns
                + self.comm_dp_ns)

    @property
    def total_ns(self) -> float:
        return (sum(getattr(self, n) for n in self._POSITIVE)
                - sum(getattr(self, n) for n in self._SAVED))

    @property
    def overlap_saved_ns(self) -> float:
        """Total hidden time, retained as a compatibility/reporting view."""
        return sum(getattr(self, n) for n in self._SAVED)

    def frac(self, value: float) -> float:
        return value / self.total_ns if self.total_ns > 0 else 0.0

    @property
    def compute_frac(self) -> float:
        return self.frac(self.compute_ns)

    @property
    def comm_frac(self) -> float:
        return self.frac(self.comm_ns)

    @property
    def hbm_frac(self) -> float:
        return self.frac(self.hbm_ns)

    # -- guard -------------------------------------------------------------
    def assert_consistent(self, ttft_ns: float, context: str = '') -> None:
        err = abs(self.total_ns - ttft_ns)
        scale = max(1.0, abs(ttft_ns))
        if err / scale > _TOLERANCE_NS:
            raise AssertionError(
                f'breakdown does not sum to TTFT{" for " + context if context else ""}: '
                f'sum={self.total_ns:.6f} ns, ttft={ttft_ns:.6f} ns, '
                f'err={err:.6f} ns\n{self.pretty()}')

    def pretty(self, indent: str = '  ') -> str:
        lines = []
        for name in self._POSITIVE + self._DIAGNOSTIC + self._SAVED:
            v = getattr(self, name)
            if v:
                lines.append(f'{indent}{name:<26} {v / 1e6:10.4f} ms')
        lines.append(f'{indent}{"TOTAL":<26} {self.total_ns / 1e6:10.4f} ms')
        return '\n'.join(lines)

    def as_ms_dict(self) -> dict[str, float]:
        d = {name.replace('_ns', '_ms'): getattr(self, name) / 1e6
             for name in self._POSITIVE + self._DIAGNOSTIC + self._SAVED}
        d['overlap_saved_ms'] = self.overlap_saved_ns / 1e6
        d['compute_ms'] = self.compute_ns / 1e6
        d['comm_ms'] = self.comm_ns / 1e6
        return d


@dataclass
class TTFTBreakdown:
    """Six mutually exclusive categories used to display end-to-end TTFT.

    Full resource service times remain in :class:`Breakdown`.  This view folds
    TP/EP overlap into exposed communication and optical/electronic overlap
    into the exposed electronic path, so its fields can be stacked directly.
    Pipeline fill/drain is attributed by adding the corresponding stage view
    ``pp - 1`` more times at the call site.
    """

    compute_gpu_linear_ns: float = 0.0
    compute_gpu_nonlinear_ns: float = 0.0
    comm_exposed_ns: float = 0.0
    hbm_exposed_ns: float = 0.0
    compute_optical_ns: float = 0.0
    compute_electronic_exposed_ns: float = 0.0

    @classmethod
    def from_resource_breakdown(cls, bd: Breakdown) -> 'TTFTBreakdown':
        return cls(
            compute_gpu_linear_ns=bd.compute_gpu_linear_ns,
            compute_gpu_nonlinear_ns=bd.compute_gpu_nonlinear_ns,
            comm_exposed_ns=(bd.comm_ns + bd.overlap_overhead_ns
                             - bd.tp_overlap_saved_ns
                             - bd.ep_overlap_saved_ns),
            hbm_exposed_ns=bd.hbm_ns,
            compute_optical_ns=bd.compute_optical_ns,
            compute_electronic_exposed_ns=(
                bd.compute_electronic_exposed_ns),
        )

    def __add__(self, other: 'TTFTBreakdown') -> 'TTFTBreakdown':
        return TTFTBreakdown(**{
            f.name: getattr(self, f.name) + getattr(other, f.name)
            for f in fields(self)
        })

    def scaled(self, factor: float) -> 'TTFTBreakdown':
        return TTFTBreakdown(**{
            f.name: getattr(self, f.name) * factor for f in fields(self)
        })

    @property
    def total_ns(self) -> float:
        return sum(getattr(self, f.name) for f in fields(self))

    def assert_consistent(self, ttft_ns: float, context: str = '') -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if value < -_TOLERANCE_NS:
                raise AssertionError(
                    f'negative TTFT category {f.name}={value:.6f} ns'
                    f'{" for " + context if context else ""}')
        err = abs(self.total_ns - ttft_ns)
        scale = max(1.0, abs(ttft_ns))
        if err / scale > _TOLERANCE_NS:
            raise AssertionError(
                f'TTFT display breakdown does not sum to TTFT'
                f'{" for " + context if context else ""}: '
                f'sum={self.total_ns:.6f} ns, ttft={ttft_ns:.6f} ns, '
                f'err={err:.6f} ns')

    def as_ms_dict(self) -> dict[str, float]:
        return {f.name.replace('_ns', '_ms'): getattr(self, f.name) / 1e6
                for f in fields(self)}
