"""Roofline evaluation of a single GEMM on one chip.

Every op in every workload graph is a GEMM.  Attention is expressed as two
GEMMs (QK^T and softmax*V) with `flop_scale=0.5` for causal masking and with
explicit HBM element counts, so there is no second code path for it.

`domain` selects which peak rate applies:
    'gpu'         -> chip.peak_tflops[precision]
    'optical'     -> chip.optical_tflops     (lightening optical die)
    'electronic'  -> chip.electronic_tflops  (lightening electronic die)
"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import ChipSpec, dtype_bytes

GPU = 'gpu'
OPTICAL = 'optical'
ELECTRONIC = 'electronic'


@dataclass(frozen=True)
class GemmOp:
    name: str
    m: int
    k: int
    n: int
    domain: str
    precision: str
    flop_scale: float = 1.0     # 0.5 for causal attention
    read_elems: int = -1        # -1 -> m*k (activations) + k*n (weights)
    write_elems: int = -1       # -1 -> m*n
    kind: str = 'gemm'          # selects the MFU entry: 'gemm' or 'attn'

    @property
    def flops(self) -> float:
        return 2.0 * self.m * self.k * self.n * self.flop_scale

    @property
    def resolved_read_elems(self) -> float:
        return (self.m * self.k + self.k * self.n
                if self.read_elems < 0 else self.read_elems)

    @property
    def resolved_write_elems(self) -> float:
        return self.m * self.n if self.write_elems < 0 else self.write_elems


@dataclass
class OpResult:
    name: str
    domain: str
    m: int
    k: int
    n: int
    precision: str
    t_compute_ns: float
    t_hbm_ns: float
    t_ns: float
    flops: float
    bytes_moved: float

    @property
    def compute_bound(self) -> bool:
        return self.t_compute_ns >= self.t_hbm_ns


def _rate_flop_per_ns(op: GemmOp, chip: ChipSpec) -> float:
    if op.domain == GPU:
        return chip.rate_flop_per_ns(op.precision, op.kind)
    if op.domain == OPTICAL:
        return chip.optical_flop_per_ns(op.kind)
    if op.domain == ELECTRONIC:
        return chip.electronic_flop_per_ns(op.kind)
    raise ValueError(f'unknown domain {op.domain!r}')


def eval_gemm(op: GemmOp, chip: ChipSpec, roofline_mode: str = 'max') -> OpResult:
    """Time one GEMM as max(compute, HBM) -- or their sum if roofline_mode='sum'."""
    rate = _rate_flop_per_ns(op, chip)
    t_compute = op.flops / rate if rate > 0 else 0.0

    nbytes = ((op.resolved_read_elems + op.resolved_write_elems)
              * dtype_bytes(op.precision))
    t_hbm = nbytes / chip.hbm_b_per_ns

    if roofline_mode == 'max':
        t = max(t_compute, t_hbm)
    elif roofline_mode == 'sum':
        t = t_compute + t_hbm
    else:
        raise ValueError(f'roofline_mode must be max|sum, got {roofline_mode!r}')

    return OpResult(name=op.name, domain=op.domain,
                    m=op.m, k=op.k, n=op.n, precision=op.precision,
                    t_compute_ns=t_compute, t_hbm_ns=t_hbm, t_ns=t,
                    flops=op.flops, bytes_moved=nbytes)


def eval_all(ops: list[GemmOp], chip: ChipSpec,
             roofline_mode: str = 'max') -> dict[str, OpResult]:
    """Evaluate a list of ops, keyed by op name (names must be unique)."""
    out: dict[str, OpResult] = {}
    for op in ops:
        if op.name in out:
            raise ValueError(f'duplicate op name {op.name!r}')
        out[op.name] = eval_gemm(op, chip, roofline_mode)
    return out
