"""Prefill batch description, driven by the Azure LLM inference traces.

Two sequence-length modes:
    'mean'   -- every request is the trace's mean input length.  Matches
                opt_comp_exp2's DATASET_SEQ = {'code': 2048, 'conv': 1155}.
    'sample' -- draw `batch_size` real input lengths from the trace with a
                fixed seed, so the batch is variable-length and reproducible.

A prefill batch is fully characterised for the cost model by two aggregates:
    total_tokens   = sum(S_i)     -> drives every projection / FFN GEMM (the m)
    causal_pair_sum = sum(S_i*(S_i+1)/2) -> exact causal QK^T / SV work

so variable-length batches are handled exactly, and 'mean' reduces to the old
single-length behaviour.
"""

from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass

DATASET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset')

TRACE_FILES = {
    'code': 'AzureLLMInferenceTrace_code.tsv',
    'conv': 'AzureLLMInferenceTrace_conv.tsv',
}

# Mean input-token counts of the two traces, as used by opt_comp_exp2
# (inference.py: DATASET_SEQ).  Kept as constants so 'mean' mode needs no I/O.
DATASET_MEAN_SEQ = {'code': 2048, 'conv': 1155}


def trace_path(dataset: str) -> str:
    try:
        return os.path.join(DATASET_DIR, TRACE_FILES[dataset])
    except KeyError:
        raise KeyError(f'unknown dataset {dataset!r}; '
                       f'known: {sorted(TRACE_FILES)}') from None


_TRACE_CACHE: dict[str, list[int]] = {}


def load_input_lengths(dataset: str) -> list[int]:
    """All `input_toks` values from a trace (cached)."""
    if dataset not in _TRACE_CACHE:
        lengths: list[int] = []
        with open(trace_path(dataset), newline='') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                lengths.append(int(row['input_toks']))
        if not lengths:
            raise ValueError(f'trace for {dataset!r} is empty')
        _TRACE_CACHE[dataset] = lengths
    return _TRACE_CACHE[dataset]


@dataclass(frozen=True)
class PrefillBatch:
    dataset: str
    seq_mode: str
    seqs: tuple[int, ...]

    @property
    def batch_size(self) -> int:
        return len(self.seqs)

    @property
    def total_tokens(self) -> int:
        return sum(self.seqs)

    @property
    def attn_pair_sum(self) -> int:
        """Legacy full-square attention pairs, retained for diagnostics."""
        return sum(s * s for s in self.seqs)

    @property
    def causal_pair_sum(self) -> int:
        """Exact number of valid entries in all causal attention matrices."""
        return sum(s * (s + 1) // 2 for s in self.seqs)

    @property
    def mean_seq(self) -> float:
        return self.total_tokens / self.batch_size

    @property
    def max_seq(self) -> int:
        return max(self.seqs)

    def describe(self) -> str:
        if self.seq_mode == 'mean':
            return f'{self.batch_size}x{self.seqs[0]} tok ({self.dataset})'
        return (f'{self.batch_size} reqs, mean {self.mean_seq:.0f} / '
                f'max {self.max_seq} tok ({self.dataset}, sampled)')


def make_batch(dataset: str, batch_size: int, seq_mode: str = 'mean',
               seed: int = 0) -> PrefillBatch:
    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    if seq_mode == 'mean':
        seqs = (DATASET_MEAN_SEQ[dataset],) * batch_size
    elif seq_mode == 'sample':
        pool = load_input_lengths(dataset)
        rng = random.Random(seed)
        seqs = tuple(rng.choice(pool) for _ in range(batch_size))
    else:
        raise ValueError(f'seq_mode must be mean|sample, got {seq_mode!r}')
    return PrefillBatch(dataset=dataset, seq_mode=seq_mode, seqs=seqs)


def trace_mean(dataset: str) -> float:
    """Actual mean of the trace file, for checking DATASET_MEAN_SEQ."""
    lengths = load_input_lengths(dataset)
    return sum(lengths) / len(lengths)
