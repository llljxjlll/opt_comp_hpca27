# opt_comp_exp_hpca27 — distributed inference prefill across five configurations

Analytical prefill cost model comparing five multi-chip configurations on dense and
MoE LLM prefill, reporting TTFT / throughput with a compute-vs-communication
breakdown.

```bash
python -m unittest discover tests      # sanity + calibration tests
python run_experiment.py               # full sweep -> output/*.csv + summary table
python run_experiment.py --list        # what systems and models exist
python run_experiment.py --gemm-collective-overlap on \
  --overlap-scenario conservative      # paper-calibrated TP overlap projection
python run_experiment.py --overlap-preset all  # lightening: opt-elec + TP overlap
python -m hpca27.generate_prefill_trace         # GPT-3 175B bs16 overlap traces
./scripts/run_all.sh                   # main sweep + overlap ablations
```

Only dependency beyond the standard library is **PyYAML**.

`PLAN.md` is the design document this was built from.

---

## Systems

| name | chips | interconnect |
|---|---|---|
| `dgx_h100_2x8` | 16× H100 SXM | NVLink 900 GB/s bidir inside a node, InfiniBand 100 GB/s bidir per GPU between the two nodes |
| `dgx_b200_1x8` | **8×** B200 | one DGX node, flat NVLink domain, 1.8 TB/s bidir per GPU |
| `dgx_b200_4tb` | **8×** B200 | bandwidth-only control for `dgx_b200_1x8`, 4 TB/s bidir per GPU |
| `wafer_b200_8` | **8×** B200 dies on wafer | 2×4 mesh, D2D 4 TB/s bidir per link |
| `wafer_lightening_16` | 16× lightening | 4×4 mesh, D2D 4 TB/s bidir per link |
| `wafer_lightening_16_no_overlap` | 16× lightening | ablation: optical-electronic overlap disabled |

Chip counts differ on purpose: `dgx_b200_1x8` is a single DGX node (8 GPUs) and
`wafer_b200_8` is the area/cost-matched wafer point (8 dies). Only the H100 and
lightening systems have 16 chips, so aggregate compute is not constant across
the comparison — see "Reading the results".

### Chip parameters

| | H100 SXM | B200 | lightening |
|---|---|---|---|
| INT8 dense | 1979 TOPS | 4500 TOPS | 2520 TFLOPS (optical die) |
| FP16 | 989.5 TFLOPS | 2250 TFLOPS | — |
| FP32 GEMM | 67 TFLOPS CUDA-core / 495 TFLOPS TF32 | — | 495 TFLOPS (electronic die) |
| HBM | 80 GB / 3.35 TB/s | 180 GB / 8 TB/s | 180 GB / 8 TB/s |
| optical↔electronic | — | — | 16 TB/s hybrid bonding |

All of it lives in `configs/systems.yaml`; anything not given in the
requirements is tagged `ASSUMPTION` there. The ones to know about:

- **lightening's electronic die is 495 TFLOPS** — the H100 FP32 GEMM rate as
  specified, read as TF32 dense tensor cores. This is the model's most sensitive
  parameter: QK^T is O(S²) and runs there, so it decides whether the optical
  pipeline can hide the electronic path. Setting `electronic_tflops: 67.0` (the
  FP32 CUDA-core rate) costs lightening 20–150% more TTFT — see "Reading the
  results" below.
- lightening's HBM (180 GB / 8 TB/s) and hybrid-bonding bandwidth (16 TB/s,
  from `opt_comp_exp2/dse_config.yaml`) were not specified.

### Precision

INT8 arithmetic for all bulk GEMMs, while all modeled HBM reads/writes use
FP16-sized elements (2 bytes). Per the requirement, **GPUs compute QK^T in
FP16**, i.e. at half the INT8 rate; on lightening, QK^T and softmax run on the
electronic die instead. TP/PP collectives and MoE dispatch/combine move 8-bit
activations (`comm_precision: fp8`, `ep_comm_precision: fp8`).

## Models

| registry name | source | shape |
|---|---|---|
| `Llama2_7B` | `model_config.Llama_7B` | H=4096, L=32, 32 heads (MHA), I=11008 |
| `Llama2_70B` | `model_config.Llama2_70B` | H=8192, L=80, 64 heads / 8 KV (GQA), I=28672 |
| `Qwen3_30B_A3B` | `model_config.Qwen3_30B` | H=2048, L=48, 32 heads / 4 KV, head_dim=128, 128 experts top-8, moe_inter=768 |

Parameter counts come out at 6.74 B / 68.98 B / 30.52 B, which matches the real
models.

## Datasets

`dataset/AzureLLMInferenceTrace_{code,conv}.tsv`. Two modes:

- `mean` (default) — every request is the trace mean: **code 2048**, **conv
  1155** tokens. Matches `opt_comp_exp2`'s `DATASET_SEQ`, and the test suite
  checks these constants against the trace files.
- `sample` — draw `batch_size` real `input_toks` values with a fixed seed, so
  the batch is variable-length. `run_experiment.py --seq-mode sample`.

Batch sizes 16 and 128.

## Dense operator semantics

The dense logical workload is locked to `Dense_Model_Operator_Alignment/`.
Llama uses RMSNorm, RoPE, separate Q/K/V projections and a three-matrix SwiGLU
FFN; GPT uses LayerNorm, learned-position embedding addition, fused QKV and a
two-matrix GELU FFN. The graph also includes exact causal QK/PV work,
scale+softmax, activations, residual adds, final norm, and a last-token-only LM
head. B=128 is the linear batch extension of the B=16 reference.

The alignment package does not define vector-operator HBM traffic, so these
operators are compute-only in the latency model. Existing hardware peaks, MFU,
HBM, communication, parallel-plan and overlap assumptions are unchanged.

## Parallel strategy

`hpca27/strategy.py` enumerates every `(tp, dp, pp[, ep])` split of the machine,
filters infeasible ones (head/expert/layer divisibility, per-chip HBM), and
`evaluate.select_best` keeps the minimum-TTFT plan. Every candidate is written
to `output/plan_search.csv` so the chosen plan can be justified.

Two search constraints make the result match what inference engines actually
deploy rather than what a pure roofline prefers:

- **`max_pp` is derived from the topology** (`Topology.n_slow_groups`): 2 for
  the two-node DGX H100, 1 for a flat NVLink domain or a wafer mesh. Pipeline
  parallelism is the only strategy with no collectives, so without this cap
  `pp=16` wins everything — which is not how vLLM is run. PP is for crossing
  slow links.
- **Dense DP depends on batch size:** `DP=2` at batch 16 and `DP=1` at batch
  128. The search explores TP and PP subject to `TP × DP × PP = chips`. For
  MoE, expert parallelism is mandatory: DP means vLLM DP-attention and every
  candidate has `EP=TP×DP`; replicated non-EP MoE plans are not searched.
  Plans are retained only when their weights and KV-cache slice fit the
  per-chip HBM budget.

For MoE with `expert_parallel=True`, `dp>1` means each rank owns a slice of the requests
through attention and all `tp*dp` ranks form one expert-parallel group
(`ep = tp*dp`), which is vLLM's `--enable-expert-parallel`. It still pays the
dispatch/combine all-to-all.

The chosen plan depends on model memory footprint and batch size. Small dense
models generally choose full replica DP; larger dense and MoE models choose a
mixed TP/DP/PP or DP-attention plan. The exact winner is recorded per workload
in `output/plan_search.csv`.

## Cost model

Analytical, no discrete-event simulation.

- **`hpca27/ops.py`** — GEMMs use
  `t = max(2mkn/rate, bytes/HBM_BW)`; nonlinear/vector operators use the
  alignment trace's equivalent-op counts without inferred HBM traffic. Dense
  attention uses the exact `P = sum_i S_i(S_i+1)/2` causal-pair count and
  explicit flash-attention-style HBM element counts.
- **`hpca27/topology.py`** — `SwitchDomain` / `Hierarchical` / `Mesh2D`, each
  with `allreduce` / `reduce_scatter` / `allgather` / `all2all` / `p2p`.
  Every fabric has a configurable sustained-bandwidth utilization factor, so
  communication uses effective bandwidth rather than advertised peak.
  `subgroup(ranks)` is what makes a TP=8 group on the DGX H100 resolve to one
  node's NVLink domain instead of being charged the InfiniBand rate. Mesh
  all-to-all is bisection-bandwidth bound, which replaces the hand-tuned
  `EP_COMM_MULTIPLIER = {4:4, 16:48, 64:448}` table in
  `opt_comp_exp2/moe_inference.py` with something derivable.
- **`hpca27/overlap.py`** — optical-electronic parallelism as a two-resource
  makespan bound: `t = max(t_optical, (t_q+t_k)/N + t_elec + t_transfer + t_sv/N)`.
  N-chunking shrinks the pipeline fill/drain. This replaces the explicit
  fill/steady/drain sum in `opt_comp_exp2/inference.py:115-205`, which
  accumulated only N−1 of the N SV chunks and so could return less than the
  pure optical work.
- **GEMM-collective overlap** — the TP `o_proj/ffn_down + AllReduce` pairs can
  be evaluated as an N-chunk producer/consumer pipeline.  H100 uses published
  GEMM+AR points; B200 uses B200 GEMM+RS corrected by the H100 AR/RS ratio;
  wafer systems transfer only the bounded overlap efficiency and recompute
  communication with their own mesh topology.  It is disabled by default and
  supports `conservative`, `optimistic`, and `ideal` scenarios.  See
  `plans/overlap.md` for evidence boundaries and formulas.
- **`hpca27/breakdown.py`** — every result asserts
  `sum(fields) − overlap_saved == ttft`. A breakdown can never silently drift
  from the total.

## Reading the results

The sweep is 6 models × 2 datasets × 2 batch sizes = **24 workload cases**, each
evaluated on the **5 hardware configurations** with its own best parallel plan —
120 rows. Rows are ordered so the five configurations of a workload case are
adjacent, and a `case` column (`<model>/<dataset>/bs<N>`) labels the group.

Three files in `output/`:

| file | what it is |
|---|---|
| `summary_table.txt` | the deliverable: grouped fixed-width table, best TTFT per case marked `*`, column legend at the top |
| `summary_table.md` | same content as Markdown, for pasting into a document |
| `prefill_results.csv` | all columns, for plotting |
| `prefill_breakdown.csv` | six mutually exclusive TTFT display categories; PP fill/drain is distributed using the stage breakdown |
| `plan_search.csv` | every parallel plan considered, with why the infeasible ones were rejected |
| `op_comp_breakdown.csv` | per-chip operator FLOPs for each selected row in the summary table |

`prefill_results.csv` columns:

| column group | meaning |
|---|---|
| `case` | workload case label; the five configurations of a case are adjacent |
| `ttft_ms`, `throughput_tok_per_s`, `throughput_req_per_s` | headline numbers |
| `compute_ms`, `comm_ms`, `hbm_ms`, `hbm_total_ms` | top-level breakdown; `hbm_ms` is exposed stall and `hbm_total_ms` is full raw HBM service time |
| `compute_gpu_ms`, `compute_gpu_linear_ms`, `compute_gpu_nonlinear_ms` | GPU compute and its GEMM/linear versus vector/nonlinear split; the two split columns sum to `compute_gpu_ms` |
| `compute_optical_ms`, `compute_electronic_ms`, `compute_electronic_exposed_ms` | lightening full optical compute, full electronic compute, and exposed electronic work: ordinary electronic ops plus the attention electronic-side critical-path residue not hidden by the optical pipeline |
| `comm_tp_ms`, `comm_ep_ms`, `comm_pp_ms`, `comm_dp_ms` | which collective |
| `opt_elec_transfer_ms` | optical↔electronic die traffic |
| `pp_bubble_ms` | pipeline fill/drain |
| `opt_elec_overlap_saved_ms` | electronic + transfer time hidden by the optical pipeline |
| `tp_overlap_saved_ms` | TP GEMM+AllReduce time hidden by the tile pipeline |
| `overlap_overhead_ms` | resource/control overhead introduced by fusion |
| `overlap_saved_ms` | total time hidden by all overlap mechanisms |

Two conventions to keep in mind:

- `hbm_ns` is the **exposed** memory stall: a compute-bound op charges nothing
  to it. `hbm_total_ns` is the sum of every modelled operator's raw HBM service
  time before roofline overlap. It is diagnostic and is not added to TTFT a
  second time; this keeps the breakdown identity exact.
- for lightening, `compute_electronic_ms` and `opt_elec_transfer_ms` are the
  **full** costs and `overlap_saved_ms` credits back what was hidden. So the
  fractions can sum above 100%; read `overlap_saved_ms` alongside them.
- `compute_electronic_exposed_ms` is a diagnostic critical-path quantity. The
  optical/electronic overlap model schedules electronic compute and die-to-die
  transfer as one dependency path, so its exposed residue includes the effect
  of that transfer; `compute_electronic_ms` and `opt_elec_transfer_ms` retain
  the two full, unambiguous service-time components.

`prefill_breakdown.csv` uses the exact display identity

```text
ttft_ms = compute_gpu_linear_ms + compute_gpu_nonlinear_ms
          + comm_exposed_ms + hbm_exposed_ms
          + compute_optical_ms + compute_electronic_exposed_ms
```

where

```text
comm_exposed_ms = comm_ms - tp_overlap_saved_ms
                  - ep_overlap_saved_ms + overlap_overhead_ms
```

For PP plans, each stage category is multiplied by
`n_microbatches + pp - 1`, while once-only work is added once. The original
`pp_bubble_ms` remains in the file as a diagnostic but is not a seventh
additive category.

### What the model says

The wafer systems have the lowest communication share — 4 TB/s per D2D link
against 0.9–1.8 TB/s of per-GPU NVLink egress. That is the expected result and
the test suite asserts it. Dense models are dominated by the TP all-reduce; the
MoE model by the expert all-to-all.

On TTFT, `wafer_lightening_16` now wins **all twelve cases**. Aggregate INT8
compute is what drives this, since prefill is compute-bound and perfectly
divisible:

| system | chips | aggregate INT8 |
|---|---|---|
| `wafer_lightening_16` | 16 | 40.3 POPS |
| `wafer_b200_8` | 8 | 36.0 POPS |
| `dgx_b200_1x8` | 8 | 36.0 POPS |
| `dgx_b200_4tb` | 8 | 36.0 POPS |
| `dgx_h100_2x8` | 16 | 31.7 POPS |

`wafer_lightening_16` beats `wafer_b200_8` by 2–6% on dense: 12% more compute,
partly given back by the 16-chip mesh's extra ring hops (~7% more
communication). Break-even is around 2290 TFLOPS of optical rate; 2520 wins
comfortably.

The two 8-chip B200 systems have *identical* compute, so their gap is pure
interconnect — and it is large: 2655 vs 1916 ms on `Llama2_70B/code/bs128`,
38% in the wafer's favour. NVLink gives 0.9 TB/s of egress per GPU against
2 TB/s per wafer D2D link, and TP all-reduce is over half of the DGX's TTFT.
This is the cleanest apples-to-apples interconnect comparison in the sweep.

MoE narrows the gap sharply but does not close it. With DP-attention + EP the
communication is 100% expert all-to-all, and a mesh is *bad* at all-to-all: a
4×4 cut severs only 4 links (8 TB/s of bisection) while a flat 8-GPU NVLink
domain has 7.2 TB/s — comparable, unlike the all-reduce case. Dense is the
opposite: 100% TP all-reduce, a ring over neighbours, which plays to the mesh's
strength. So on `Qwen3_30B_A3B/code/bs128` lightening leads 91 vs 118 ms (23%)
rather than the 38% it manages on dense.

**The electronic die rate is the parameter to watch.** QK^T is O(S²) and runs
there, so it sets how much of the electronic path the optical pipeline can hide.
At the configured 495 TFLOPS the overlap hides most of it; at 67 TFLOPS
(`electronic_tflops: 67.0`, the FP32 CUDA-core reading of the same spec)
lightening's TTFT degrades by ~20% on dense and ~2.4× on MoE — enough to lose
the MoE cases outright. Nothing else in the model is anywhere near as
sensitive. `output/overlap_ablation/` quantifies the overlap itself:
`overlap_saved_ms` is always positive and grows with sequence length, as it
should for an O(S²) term.

## Layout

```
configs/systems.yaml       systems + chip specs; all ASSUMPTIONs live here
configs/experiment.yaml    sweep matrix, cost-model and strategy knobs
dataset/                   Azure LLM inference traces (code, conv)
model_config.py            model definitions (shared lineage with opt_comp_exp2)
hpca27/units.py            the only place unit conversion happens
hpca27/hardware.py         ChipSpec / SystemSpec, yaml loading
hpca27/topology.py         collective cost models per topology
hpca27/models.py           uniform ModelView over dense_model / moe_model
hpca27/ops.py              GEMM roofline
hpca27/overlap.py          optical-electronic + GEMM-collective pipelines
hpca27/overlap_calibration.py  paper calibration + architecture transfer
configs/overlap.yaml       published points and explicit transfer assumptions
hpca27/workload.py         dataset -> sequence lengths
hpca27/blocks.py           attention block, dense FFN, TP all-reduce, results
hpca27/dense_prefill.py    LLaMA2 7B / 70B
hpca27/moe_prefill.py      Qwen3 30B A3B, expert parallel
hpca27/strategy.py         parallel plans + feasibility
hpca27/evaluate.py         dispatch + min-TTFT plan search
hpca27/breakdown.py        breakdown with an enforced identity
hpca27/report.py           CSV + terminal tables
run_experiment.py          driver
tests/test_sanity.py       25 tests
```
