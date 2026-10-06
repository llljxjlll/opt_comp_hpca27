"""Unit conversions.

Every unit conversion in this project lives here.  The internal currency is
    time     -> ns
    data     -> bytes
    compute  -> FLOP
so a bandwidth in TB/s becomes bytes-per-ns and a peak rate in TFLOPS becomes
FLOP-per-ns, and every cost formula is a plain division with no stray 1e3/1e9.
"""

# 1 TB/s = 1e12 B/s = 1e12 / 1e9 B/ns = 1e3 B/ns
TBPS_TO_B_PER_NS = 1e3

# 1 TFLOPS = 1e12 FLOP/s = 1e3 FLOP/ns
TFLOPS_TO_FLOP_PER_NS = 1e3

US_TO_NS = 1e3
MS_TO_NS = 1e6
S_TO_NS = 1e9

GB_TO_BYTES = 1024 ** 3


def tbps_to_b_per_ns(tbps: float) -> float:
    """Bandwidth in TB/s -> bytes per ns."""
    return tbps * TBPS_TO_B_PER_NS


def tflops_to_flop_per_ns(tflops: float) -> float:
    """Peak rate in TFLOPS (or TOPS) -> FLOP (ops) per ns."""
    return tflops * TFLOPS_TO_FLOP_PER_NS


def ns_to_ms(ns: float) -> float:
    return ns / MS_TO_NS


def ns_to_us(ns: float) -> float:
    return ns / US_TO_NS


def ns_to_s(ns: float) -> float:
    return ns / S_TO_NS


def us_to_ns(us: float) -> float:
    return us * US_TO_NS


def gb_to_bytes(gb: float) -> float:
    return gb * GB_TO_BYTES


def bytes_to_gb(nbytes: float) -> float:
    return nbytes / GB_TO_BYTES
