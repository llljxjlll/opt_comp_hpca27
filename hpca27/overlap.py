"""Analytical overlap models.

This module contains two independent mechanisms:

* optical/electronic parallelism inside a lightening attention block; and
* tile-pipelined GEMM + collective overlap for TP output projections.

The second model intentionally contains no hardware lookup or paper data.  It
is a two-stage pipeline algebra driven by an :class:`OverlapProfile` produced
by ``overlap_calibration.py``.  Keeping calibration separate makes the timing
function deterministic and easy to test.

Optical-electronic attention model
----------------------------------

Structure of the attention block on a lightening chip:

    Q_proj, K_proj, V_proj, softmax(.)V   -> optical die
    QK^T (+ softmax)                      -> electronic die

Q/K must finish before QK^T can start, and QK^T must finish before SV can
start, so a single monolithic block would serialise the electronic die behind
the optical one.  Splitting the sequence into N chunks lets chunk i's
electronic QK^T run concurrently with the optical work of its neighbours.

Cost model -- a two-resource makespan bound:

    t = max( t_optical,                                    # optical die busy
             (t_q + t_k)/N + t_elec + t_transfer + t_sv/N )  # electronic path

The optical die must execute all of Q/K/V/SV, which bounds the makespan from
below.  The electronic path cannot start before the *first chunk's* Q/K are
done and the last chunk's SV cannot start before the *last* QK^T is done, so
the electronic total is bracketed by one chunk of fill and one of drain --
which is exactly what N-chunking shrinks.

This replaces the explicit fill/steady/drain sum in
opt_comp_exp2/inference.py:115-205.  That formula accumulated only N-1 of the
N SV chunks, so it could return less than the pure optical work; the bound
above cannot.  At N=1 it reduces to the same value as that file's `n_chunks<=2`
branch, so the un-pipelined case is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass
class OverlapStats:
    t_total_ns: float
    t_serial_ns: float           # same work with no overlap, for the ablation
    t_optical_ns: float          # pure optical work (Q/K/V/SV)
    t_electronic_ns: float       # pure electronic work (QK^T + softmax)
    t_transfer_ns: float         # optical <-> electronic die traffic
    mode: str
    n_chunks: int

    @property
    def t_exposed_electronic_ns(self) -> float:
        """Electronic + transfer time NOT hidden behind the optical pipeline.

        By construction t_total == t_optical + t_exposed, which is what keeps
        the breakdown identity in breakdown.py exact.
        """
        return max(0.0, self.t_total_ns - self.t_optical_ns)

    @property
    def t_exposed_ns(self) -> float:
        """Backward-compatible short name for the exposed electronic path."""
        return self.t_exposed_electronic_ns

    @property
    def t_saved_ns(self) -> float:
        return max(0.0, self.t_serial_ns - self.t_total_ns)

    @property
    def electronic_hidden(self) -> bool:
        return self.t_exposed_electronic_ns <= 0.0


def attention_overlap(t_q: float, t_k: float, t_v: float, t_sv: float,
                      t_elec_qk: float, t_to_elec: float, t_from_elec: float,
                      mode: str = 'pipeline', n_chunks: int = 8) -> OverlapStats:
    """Time the Q/K/V -> QK^T -> SV chain under optical-electronic overlap.

    `mode='serial'` is also the correct model for a GPU, where QK^T runs on the
    same silicon as everything else and only the precision differs; pass
    t_to_elec = t_from_elec = 0 in that case.
    """
    t_optical = t_q + t_k + t_v + t_sv
    t_transfer = t_to_elec + t_from_elec
    t_serial = t_optical + t_elec_qk + t_transfer

    if mode == 'serial':
        t_total = t_serial
        n = 1
    elif mode in ('basic', 'pipeline'):
        n = 1 if mode == 'basic' else max(1, int(n_chunks))
        t_elec_path = (t_q + t_k) / n + t_elec_qk + t_transfer + t_sv / n
        t_total = max(t_optical, t_elec_path)
    else:
        raise ValueError(f'mode must be serial|basic|pipeline, got {mode!r}')

    return OverlapStats(t_total_ns=t_total, t_serial_ns=t_serial,
                        t_optical_ns=t_optical, t_electronic_ns=t_elec_qk,
                        t_transfer_ns=t_transfer, mode=mode, n_chunks=n)


# ---------------------------------------------------------------------------
# GEMM + collective tile pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OverlapProfile:
    """Calibrated controls for one GEMM-collective pair."""

    enabled: bool = False
    scenario: str = 'off'
    method: str = 'disabled'
    evidence_level: str = 'serial_baseline'
    effective_chunks: int = 1
    eta: float = 0.0
    eta_raw: float = 0.0
    gemm_slowdown: float = 1.0
    collective_factor: float = 1.0
    tile_overhead_ns: float = 0.0
    shape_extrapolated: bool = False
    non_overlap_residual_ns: float = 0.0


@dataclass(frozen=True)
class CommOverlapStats:
    """Timing result for one producer GEMM and its following collective."""

    t_total_ns: float
    t_serial_ns: float
    t_ideal_ns: float
    t_gemm_ns: float
    t_collective_ns: float
    t_gemm_effective_ns: float
    t_collective_effective_ns: float
    t_hidden_ns: float
    t_overhead_ns: float
    profile: OverlapProfile

    def scaled(self, factor: float) -> 'CommOverlapStats':
        time_fields = {
            't_total_ns', 't_serial_ns', 't_ideal_ns', 't_gemm_ns',
            't_collective_ns', 't_gemm_effective_ns',
            't_collective_effective_ns', 't_hidden_ns', 't_overhead_ns',
        }
        values = {
            name: (getattr(self, name) * factor
                   if name in time_fields else getattr(self, name))
            for name in self.__dataclass_fields__
        }
        return CommOverlapStats(**values)


@dataclass(frozen=True)
class OverlapRecord:
    """One aggregated workload occurrence of a fused operator pair."""

    op: str
    m: int
    k: int
    n: int
    tp: int
    comm_kind: str
    stats: CommOverlapStats
    occurrences: float = 1.0

    def scaled(self, factor: float) -> 'OverlapRecord':
        return replace(self, stats=self.stats.scaled(factor),
                       occurrences=self.occurrences * factor)


def gemm_collective_overlap(t_gemm_ns: float, t_collective_ns: float,
                            profile: OverlapProfile) -> CommOverlapStats:
    """Evaluate an N-chunk two-stage GEMM/collective pipeline.

    ``eta`` is the fraction of the mathematically hideable interval that the
    calibrated implementation realizes.  Resource and tile-control overheads
    remain explicit, so enabling overlap is allowed to make a pair slower.
    """
    if t_gemm_ns < 0 or t_collective_ns < 0:
        raise ValueError('GEMM and collective times must be non-negative')
    if not 0.0 <= profile.eta <= 1.0:
        raise ValueError(f'overlap eta must be in [0,1], got {profile.eta}')
    if profile.effective_chunks < 1:
        raise ValueError('effective_chunks must be >= 1')
    if profile.gemm_slowdown < 1.0:
        raise ValueError('gemm_slowdown must be >= 1')
    # The first implementation keeps collective_factor at or above one.  A
    # faster communication algorithm is a distinct signed adjustment and must
    # not be mislabeled as physical overlap.
    if profile.collective_factor < 1.0:
        raise ValueError('collective_factor < 1 needs a separate signed '
                         'algorithm adjustment')
    if profile.tile_overhead_ns < 0:
        raise ValueError('tile_overhead_ns must be non-negative')

    enabled = profile.enabled and t_collective_ns > 0
    chunks = profile.effective_chunks if enabled else 1
    eta = profile.eta if enabled else 0.0

    g_eff = t_gemm_ns * (profile.gemm_slowdown if enabled else 1.0)
    c_eff = t_collective_ns * (profile.collective_factor if enabled else 1.0)
    tile_overhead = profile.tile_overhead_ns if enabled else 0.0
    t_serial_eff = g_eff + c_eff
    hideable = (1.0 - 1.0 / chunks) * min(g_eff, c_eff)
    hidden = eta * hideable
    resource_overhead = ((g_eff - t_gemm_ns)
                         + (c_eff - t_collective_ns))
    total_overhead = resource_overhead + tile_overhead
    total = t_gemm_ns + t_collective_ns + total_overhead - hidden
    ideal = max(g_eff, c_eff) + min(g_eff, c_eff) / chunks

    return CommOverlapStats(
        t_total_ns=total,
        t_serial_ns=t_gemm_ns + t_collective_ns,
        t_ideal_ns=ideal,
        t_gemm_ns=t_gemm_ns,
        t_collective_ns=t_collective_ns,
        t_gemm_effective_ns=g_eff,
        t_collective_effective_ns=c_eff,
        t_hidden_ns=hidden,
        t_overhead_ns=total_overhead,
        profile=profile)
