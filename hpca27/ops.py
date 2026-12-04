"""Evaluation of logical compute operators on one chip.

GEMMs use a compute/HBM roofline.  Aligned nonlinear and vector operators
use the alignment trace's equivalent-op counts and are compute-only because the
reference intentionally does not define their memory traffic.  Causal attention
can use an exact valid-pair count on the dense alignment path.

`domain` selects which peak rate applies:
    'gpu'         -> chip.peak_tflops[precision]
    'optical'     -> chip.optical_tflops     (lightening optical die)
    'electronic'  -> chip.electronic_tflops  (lightening electronic die)

Vector operators use the configured FP32 rate as the electrical/vector proxy;
the hardware parameters themselves are not changed by workload alignment.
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


@dataclass(frozen=True)
class VectorOp:
    """Compute-only equivalent-op model for nonlinear/vector operators.

    The operator-alignment references intentionally exclude memory traffic for
    these operators.  Keep that boundary here: the operator contributes its
    equivalent operations, while HBM traffic remains unchanged until a
    separate traffic reference is available.
    """

    name: str
    flops: float
    domain: str
    precision: str = 'fp32'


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
    memory_precision: str = 'fp16'
    operator_class: str = 'linear'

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

    # HBM traffic precision is a hardware/runtime scenario parameter and need
    # not equal the arithmetic precision.  The current experiment keeps INT8
    # bulk GEMM compute while moving 16-bit values through HBM.
    memory_precision = chip.hbm_precision
    nbytes = ((op.resolved_read_elems + op.resolved_write_elems)
              * dtype_bytes(memory_precision))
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
                    flops=op.flops, bytes_moved=nbytes,
                    memory_precision=memory_precision,
                    operator_class='linear')


def eval_vector(op: VectorOp, chip: ChipSpec) -> OpResult:
    """Time equivalent vector ops using the configured FP32/vector proxy.

    The alignment reference maps these ops to the electrical/vector path.  The
    existing per-chip FP32 rate is used without changing any hardware or MFU
    configuration; memory traffic is deliberately not inferred.
    """
    rate = chip.rate_flop_per_ns(op.precision, 'vector')
    t_compute = op.flops / rate if rate > 0 else 0.0
    return OpResult(name=op.name, domain=op.domain,
                    m=int(op.flops), k=0, n=0, precision=op.precision,
                    t_compute_ns=t_compute, t_hbm_ns=0.0, t_ns=t_compute,
                    flops=op.flops, bytes_moved=0.0,
                    memory_precision='none', operator_class='nonlinear')


def eval_all(ops: list[GemmOp], chip: ChipSpec,
             roofline_mode: str = 'max') -> dict[str, OpResult]:
    """Evaluate a list of ops, keyed by op name (names must be unique)."""
    out: dict[str, OpResult] = {}
    for op in ops:
        if op.name in out:
            raise ValueError(f'duplicate op name {op.name!r}')
        out[op.name] = eval_gemm(op, chip, roofline_mode)
    return out
