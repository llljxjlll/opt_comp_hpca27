"""Dispatch to the right workload and search for the best parallel plan."""

from __future__ import annotations

from dataclasses import dataclass

from . import dense_prefill, moe_prefill
from .blocks import PrefillResult
from .hardware import SystemSpec
from .models import ModelView
from .strategy import Feasibility, ParallelPlan, enumerate_plans
from .workload import PrefillBatch


def run_prefill(model: ModelView, system: SystemSpec, batch: PrefillBatch,
                plan: ParallelPlan, roofline_mode: str = 'max',
                load_imbalance: float = moe_prefill.DEFAULT_LOAD_IMBALANCE
                ) -> PrefillResult:
    if model.is_moe:
        return moe_prefill.run(model, system, batch, plan, roofline_mode,
                               load_imbalance)
    return dense_prefill.run(model, system, batch, plan, roofline_mode)


@dataclass
class Candidate:
    plan: ParallelPlan
    feasibility: Feasibility
    result: PrefillResult | None
    error: str = ''


@dataclass
class Search:
    best: PrefillResult
    candidates: list[Candidate]

    @property
    def n_feasible(self) -> int:
        return sum(1 for c in self.candidates if c.result is not None)


def select_best(model: ModelView, system: SystemSpec, batch: PrefillBatch,
                roofline_mode: str = 'max',
                load_imbalance: float = moe_prefill.DEFAULT_LOAD_IMBALANCE,
                max_pp: int | None = None) -> Search:
    """Evaluate every feasible plan and keep the fastest (min TTFT)."""
    candidates: list[Candidate] = []
    best: PrefillResult | None = None

    for plan, feas in enumerate_plans(model, system, batch.batch_size,
                                      batch.total_tokens, max_pp):
        if not feas.ok:
            candidates.append(Candidate(plan, feas, None,
                                        '; '.join(feas.notes)))
            continue
        try:
            res = run_prefill(model, system, batch, plan, roofline_mode,
                              load_imbalance)
        except (ValueError, KeyError) as exc:
            candidates.append(Candidate(plan, feas, None, str(exc)))
            continue
        candidates.append(Candidate(plan, feas, res))
        if best is None or res.ttft_ns < best.ttft_ns:
            best = res

    if best is None:
        reasons = {c.error for c in candidates if c.error}
        raise RuntimeError(
            f'no feasible plan for {model.name} on {system.name} '
            f'(batch {batch.batch_size}, {batch.dataset}): {"; ".join(sorted(reasons))}')

    return Search(best=best, candidates=candidates)
