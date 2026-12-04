"""Parallel plans and their feasibility, in the vLLM sense.

A plan is (tp, dp, pp) with tp*dp*pp == n_chips, plus an expert-parallel switch
for MoE models.  `dp` means different things for the two workload types, which
is exactly how inference engines treat it:

    dense model          -- dp replicates the whole model; each replica gets
                            1/dp of the requests and needs no cross-dp traffic.
    MoE + expert_parallel -- dp is DP-attention: each rank owns 1/dp of the
                            requests through attention, then all tp*dp ranks
                            join one expert-parallel group (ep = tp*dp) for the
                            MoE FFN, so the dispatch all-to-all is what couples
                            them.  This is `--enable-expert-parallel` in vLLM.
    MoE without it       -- dp replicates, experts are TP-sharded.

Nothing here computes time; `evaluate.select_best` runs the cost model over
every feasible plan and keeps the fastest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .units import bytes_to_gb

# fraction of HBM available for weights + KV cache (rest: activations, runtime)
MEMORY_HEADROOM = 0.9


@dataclass(frozen=True)
class ParallelPlan:
    tp: int = 1
    dp: int = 1
    pp: int = 1
    expert_parallel: bool = False
    n_microbatches: int = 1

    @property
    def world(self) -> int:
        return self.tp * self.dp * self.pp

    @property
    def ep(self) -> int:
        """Expert-parallel group size (1 = experts replicated/TP-sharded)."""
        return self.tp * self.dp if self.expert_parallel else 1

    @property
    def label(self) -> str:
        s = f'tp{self.tp}dp{self.dp}pp{self.pp}'
        if self.expert_parallel:
            s += f'ep{self.ep}'
        if self.pp > 1:
            s += f'mb{self.n_microbatches}'
        return s

    def replace(self, **kw) -> 'ParallelPlan':
        from dataclasses import replace as _replace
        return _replace(self, **kw)


@dataclass
class Feasibility:
    ok: bool
    per_chip_gb: float
    notes: list[str] = field(default_factory=list)


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def per_chip_memory_bytes(model: ModelView, system: SystemSpec,
                          plan: ParallelPlan, total_tokens: int) -> float:
    """Weights + KV cache resident on one chip under `plan`."""
    # Capacity accounting remains the configured resident model/KV format.
    # ``chip.hbm_precision`` controls transferred bytes in the roofline model;
    # changing an access width must not silently change model residency.
    b = dtype_bytes(system.gemm_precision)
    layer_shards = plan.tp * plan.pp

    non_expert = (model.layers * model.attn_params_per_layer
                  + 2 * model.vocab * model.hidden
                  + model.dense_layers * model.dense_ffn_params_per_layer)
    weights = non_expert / layer_shards

    if model.is_moe:
        expert_params = model.sparse_layers * model.moe_ffn_params_per_layer
        expert_shards = plan.ep * plan.pp if plan.expert_parallel else layer_shards
        weights += expert_params / expert_shards
    else:
        weights += (model.sparse_layers * model.dense_ffn_params_per_layer
                    / layer_shards)

    # KV cache: each dp group holds its own slice of the requests, sharded over
    # tp (kv heads) and pp (layers)
    from .blocks import shard_attention
    sh = shard_attention(model, plan.tp)
    tokens_per_group = total_tokens / plan.dp
    layers_per_stage = model.layers / plan.pp
    kv = 2 * tokens_per_group * layers_per_stage * sh.kv_dim_local * b

    return weights * b + kv


def check(model: ModelView, system: SystemSpec, plan: ParallelPlan,
          total_tokens: int) -> Feasibility:
    notes: list[str] = []
    ok = True

    if plan.world != system.n_chips:
        return Feasibility(False, 0.0,
                           [f'world {plan.world} != {system.n_chips} chips'])

    if model.heads % plan.tp:
        ok = False
        notes.append(f'heads {model.heads} not divisible by tp {plan.tp}')
    if model.layers % plan.pp:
        ok = False
        notes.append(f'layers {model.layers} not divisible by pp {plan.pp}')

    ffn_dim = model.moe_inter if model.is_moe and not model.dense_layers else model.inter
    if plan.expert_parallel:
        # experts are whole on a rank; only the dense/shared FFN is TP-sharded
        if model.routed_experts % plan.ep:
            ok = False
            notes.append(f'experts {model.routed_experts} not divisible '
                         f'by ep {plan.ep}')
    elif ffn_dim % plan.tp:
        ok = False
        notes.append(f'ffn dim {ffn_dim} not divisible by tp {plan.tp}')

    if model.kv_heads % plan.tp and model.kv_heads >= plan.tp:
        notes.append(f'kv_heads {model.kv_heads} not divisible by tp {plan.tp}')
        ok = False
    elif model.kv_heads < plan.tp:
        notes.append(f'kv heads replicated ({model.kv_heads} kv < tp {plan.tp})')

    # Memory accounting calls shard_attention(), which intentionally rejects
    # invalid head geometry.  Such plans are ordinary rejected search
    # candidates, not fatal errors for the whole sweep.
    if model.heads % plan.tp:
        return Feasibility(False, 0.0, notes)

    per_chip = per_chip_memory_bytes(model, system, plan, total_tokens)
    budget = system.chip.hbm_cap_gb * MEMORY_HEADROOM
    per_chip_gb = bytes_to_gb(per_chip)
    if per_chip_gb > budget:
        ok = False
        notes.append(f'needs {per_chip_gb:.1f} GB/chip > {budget:.1f} GB budget')

    return Feasibility(ok, per_chip_gb, notes)


def enumerate_plans(model: ModelView, system: SystemSpec, batch_size: int,
                    total_tokens: int, max_pp: int | None = None
                    ) -> list[tuple[ParallelPlan, Feasibility]]:
    """Every (tp, dp, pp[, ep]) split of the system, with feasibility attached.

    Dense models use DP=2 for batch 16 and DP=1 for batch 128; TP and PP are
    searched around that constraint.  MoE always enables expert parallelism:
    DP is vLLM-style DP-attention and every candidate has EP = TP * DP.  The
    ordinary feasibility check (including per-chip HBM capacity) decides which
    plans survive.
    """
    n = system.n_chips
    out: list[tuple[ParallelPlan, Feasibility]] = []
    dense_dp = {16: 2, 128: 1}.get(batch_size)
    if not model.is_moe and dense_dp is None:
        raise ValueError(
            f'dense DP constraint is only defined for batch 16/128, got '
            f'{batch_size}')
    # MoE DP means vLLM DP-attention in this experiment. Experts are always
    # distributed over the TP*DP ranks; replicated/non-EP MoE is not searched.
    ep_options = (True,) if model.is_moe else (False,)
    if max_pp is None:
        # engines use pp to cross a slow link and tp inside a fast domain, so a
        # uniform fabric (flat NVLink, wafer mesh) gets pp=1 and the two-node
        # DGX H100 gets pp<=2.  Without this cap pp wins every search: it is the
        # only strategy with no collectives, which is not how vLLM is deployed.
        max_pp = system.topology.n_slow_groups

    for tp in _divisors(n):
        for pp in _divisors(n // tp):
            if pp > max_pp:
                continue
            dp = n // (tp * pp)
            if batch_size % dp:
                continue                      # requests must split evenly
            if not model.is_moe and dp != dense_dp:
                continue                      # experiment constraint by batch
            # one microbatch per request in a dp group keeps the PP bubble small
            n_mb = 1 if pp == 1 else max(1, batch_size // dp)
            for ep in ep_options:
                plan = ParallelPlan(tp=tp, dp=dp, pp=pp, expert_parallel=ep,
                                    n_microbatches=n_mb)
                out.append((plan, check(model, system, plan, total_tokens)))
    return out


def feasible_plans(model: ModelView, system: SystemSpec, batch_size: int,
                   total_tokens: int, **kw) -> list[ParallelPlan]:
    return [p for p, f in enumerate_plans(model, system, batch_size,
                                          total_tokens, **kw) if f.ok]
