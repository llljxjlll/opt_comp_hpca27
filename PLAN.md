# opt_comp_exp_hpca27 — 分布式推理 prefill 跨拓扑对比实验

## Context

HPCA'27 投稿需要一组 **推理 prefill** 实验，比较四种 16 卡级（含一个 8 芯片对照）系统在不同模型 / batch / dataset 下的 TTFT，并能拆出 compute vs communication breakdown。

现有资产：
- `opt_comp_exp2/` 是一套成熟但耦合很深的 DSE 模拟器（`hardware_model.py` → `intra_tile.py` → `inter_tile.py` → `inference.py`/`moe_inference.py`）。它把 8×8 chip array、`tile_side`、TP=`(8//tile_side)**2` 等硬编码进 cost model，且有若干已知问题（`gemm_inter_tile` 返回 `total_time - t_comm`；`EP_COMPUTE_SCALE` 对 latency 实际失效；`c2c` 有效带宽在三层里三种口径）。**不适合直接承载本实验**（本实验的自变量是拓扑与并行策略，不是光器件 DSE）。
- `opt_comp_exp_hpca27/` 目前只有 `model_config.py`（与 opt_comp_exp2 逐字节相同，已含 `Llama_7B` / `Llama2_70B` / `Qwen3_30B`）和 `dataset/AzureLLMInferenceTrace_{code,conv}.tsv` + `get_avg_seq.py`。

**决定（已与用户确认）**：新写一套干净的统一模型 —— 硬件抽象为 `(peak TOPS by precision, HBM BW/容量, link BW, 拓扑)`，配拓扑感知的集合通信代价模型；只从 `opt_comp_exp2/inference.py:115-205` 移植光电并行流水公式，复用现有 `model_config.py` 与 dataset。

产出：`output/*.csv` + 终端汇总表，每行一个 `(system, model, batch, dataset)` 配置，含 TTFT、吞吐、以及 compute / memory / comm 的 breakdown。

## 已确认的需求与假设

| 项 | 取值 |
|---|---|
| 系统 1 `dgx_h100_2x8` | 16× H100，节点内 NVLink 900 GB/s 双向，节点间 IB **每 GPU 100 GB/s 双向**（整机 800 GB/s） |
| 系统 2 `dgx_b200_1x8` | **8×** B200，单个 DGX B200 节点，NVLink 1.8 TB/s 双向全互连（用户后续更正：只有一个 DGX B200，不是两个）|
| 系统 3 `wafer_b200_8` | **8×** B200 die on wafer，4×2 2D mesh，D2D 4 TB/s 双向（用户确认按 8 个，等效面积/成本对齐） |
| 系统 4 `wafer_lightening_16` | 16× lightening，4×4 2D mesh，D2D 4 TB/s 双向 |
| 模型 | `Llama_7B`, `Llama2_70B`, `Qwen3_30B`（MoE，A3B） |
| batch size | 16, 128 |
| dataset | `code`, `conv`；`seq_mode = mean`（默认，`code=2048 / conv=1155`）或 `sample`（从 tsv 采样 B 条真实 `input_toks`） |
| 负载 | 仅 prefill；dense 与 MoE 分开成两个文件 |
| 精度 | GEMM 走 INT8（W8A8）；**GPU 的 QK^T 用 FP16（≈INT8 算力一半）**；lightening 的 QK^T 走电域 |
| lightening 电域算力 | = H100 FP32 GEMM 算力 **67 TFLOPS**（用户确认；CUDA-core FP32。若指 TF32 tensor 495 TFLOPS，改 `systems.yaml` 一个数即可） |
| 并行策略 | 自动枚举 + 选 min-TTFT（"vLLM 最优切分"），MoE 必须含 EP；也支持 yaml 显式覆盖 |

单卡参数（来自用户提供的表 + 需求）：

| | H100 SXM | B200 | lightening |
|---|---|---|---|
| INT8 dense | 1979 TOPS | 4500 TOPS | 2100 TFLOPS（光域）|
| FP16 | 989.5 TFLOPS | 2250 TFLOPS | — |
| FP32 GEMM | 67 TFLOPS | — | 67 TFLOPS（电域）|
| HBM | 80 GB / 3.35 TB/s | 180 GB / 8 TB/s | 180 GB / 8 TB/s ⚠️假设 |
| link | NVL 900 GB/s bidir, IB 100 GB/s bidir | NVL 1.8 TB/s bidir, IB 100 GB/s bidir ⚠️(表中被遮挡) | D2D 4 TB/s bidir |

⚠️ 标记的项集中写在 `configs/systems.yaml` 里并带 `# TODO/ASSUMPTION` 注释，便于用户一处修改。

## 文件结构

```
opt_comp_exp_hpca27/
├── PLAN.md                      # 本设计文档的副本（随项目一起交付）
├── README.md                    # 硬件/模型/策略假设表 + 如何跑 + 输出列含义
├── model_config.py              # 已存在，复用；仅校正 Llama_7B/Llama2_70B/Qwen3_30B 的 dim 与 GQA 字段
├── configs/
│   ├── systems.yaml             # 4 个系统：chip spec + topology + 精度映射（所有 ASSUMPTION 集中于此）
│   └── experiment.yaml          # 扫描矩阵 + seq_mode + 策略覆盖（可选）
├── dataset/                     # 已存在：两个 Azure trace tsv + get_avg_seq.py
├── hpca27/
│   ├── __init__.py
│   ├── units.py                 # TB/s→B/ns、TFLOPS→FLOP/ns 等换算；单位只在此处出现
│   ├── hardware.py              # ChipSpec / LinkSpec / SystemSpec + load_systems(yaml)
│   ├── topology.py              # Topology 基类 + SwitchDomain / Hierarchical / Mesh2D
│   ├── ops.py                   # GemmOp / AttnOp + roofline eval → OpResult
│   ├── overlap.py               # 光电并行流水（移植 opt_comp_exp2/inference.py:115-205）
│   ├── workload.py              # dataset → 序列长度（mean|sample），Batch 描述
│   ├── strategy.py              # ParallelPlan、枚举、可行性检查、min-TTFT 选优
│   ├── dense_prefill.py         # dense prefill 负载（LLaMA2 7B / 70B）
│   ├── moe_prefill.py           # MoE prefill 负载（Qwen3 30B A3B，含 EP dispatch/combine）
│   ├── breakdown.py             # Breakdown 累加 + 恒等式断言
│   └── report.py                # CSV writer + 终端汇总表
├── run_experiment.py            # 主驱动
├── scripts/run_all.sh
├── output/                      # 结果 csv（gitignore 之外，保留）
└── tests/test_sanity.py
```

## 各模块内容

### `hpca27/units.py`
`TBPS_TO_B_PER_NS = 1e3`、`TFLOPS_TO_FLOP_PER_NS = 1e3`、`ns_to_ms`。**全项目只有这里做单位换算**，避免 opt_comp_exp2 里 `*1e3` 散落各处的问题。

### `hpca27/hardware.py`
```python
@dataclass(frozen=True)
class ChipSpec:
    name: str
    peak_tflops: dict[str, float]      # {'int8':1979, 'fp16':989.5, 'fp32':67}
    optical_tflops: float | None       # lightening 光域 INT8；GPU 为 None
    electronic_tflops: float | None    # lightening 电域（QK/softmax）
    hbm_bw_tbps: float; hbm_cap_gb: float
    hybrid_bonding_bw_tbps: float | None   # 光↔电 die 间带宽，仅 lightening
    mfu: dict[str, float]              # 每种精度的达成率，默认 gemm 0.8 / attn 0.6

@dataclass(frozen=True)
class SystemSpec:
    name: str; chip: ChipSpec; n_chips: int
    topology: Topology
    is_optical: bool
```
`load_systems('configs/systems.yaml') -> dict[str, SystemSpec]`。

### `hpca27/topology.py`
`Topology` 抽象接口，四个方法都返回 **ns**，并把 message size 与参与 rank 数作为参数（不假设全局 rank 数）：
```python
def allreduce_ns(self, bytes_per_rank, ranks) -> float
def allgather_ns(self, bytes_per_rank, ranks) -> float
def all2all_ns(self, bytes_out_per_rank, ranks) -> float
def p2p_ns(self, nbytes, src_group, dst_group) -> float
```
三个实现：
- **`SwitchDomain(n, link_bw_tbps_bidir)`** — NVLink 全互连域。ring allreduce：`2*(n-1)/n * B / bw_unidir`；all2all：`bytes_out / bw_unidir`。
- **`Hierarchical(intra: SwitchDomain, inter_bw_per_chip_tbps, n_groups)`** — DGX H100 两节点经 IB。allreduce 三段式：intra reduce-scatter → inter allreduce（`2*(g-1)/g * B/n_intra / inter_bw`）→ intra allgather。all2all 拆成 intra 部分与跨节点部分取 max。
- **`Mesh2D(rows, cols, link_bw_tbps_bidir)`** — wafer。allreduce 按维度做 ring（先行后列），`Σ_d 2*(n_d-1)/n_d * B_d / bw`；all2all 用 **bisection 模型**：`bytes_crossing_bisection / bisection_bw`，其中 `bisection_bw = min(rows,cols) * bw_unidir`。这是 mesh 上 all2all 的可辩护上界，替代 opt_comp_exp2 里手调的 `EP_COMM_MULTIPLIER = {4:4, 16:48, 64:448}` 魔数（旧值也在注释中保留作对比）。

每个方法额外返回/接受固定延迟项 `link_latency_us`（yaml 可配，默认按 NVLink 2 µs / IB 5 µs / D2D 0.5 µs）。

### `hpca27/ops.py`
```python
@dataclass
class GemmOp: name:str; m:int; k:int; n:int; precision:str; domain:str  # 'optical'|'electronic'|'gpu'
@dataclass
class AttnOp: name:str; batch:int; heads:int; seq:int; head_dim:int; precision:str
@dataclass
class OpResult: op; t_compute_ns; t_hbm_ns; t_ns; flops; bytes_moved
```
`eval_gemm(op, chip, plan) -> OpResult`：`t_compute = 2mkn / (peak[precision]*mfu)`，`t_hbm = (读权重+读入+写出) / hbm_bw`，`t = max(compute, hbm)`（`roofline_mode: max|sum` 可配）。精度解析：`domain=='gpu'` 时 QK^T 强制 `fp16`；`domain=='electronic'` 用 `electronic_tflops`；`domain=='optical'` 用 `optical_tflops`。
QK/SV 的 FLOPs 由 `AttnOp` 展开成两个 GEMM：`QK: (B*Hn*S, hd, S)`、`SV: (B*Hn*S, S, hd)`，causal 时乘 0.5（`causal: true` 默认，对 prefill 是必需的）。

### `hpca27/overlap.py`
移植 `opt_comp_exp2/inference.py:115-205` 的三种模式（serial / 2-chunk / N-chunk 流水），签名改成显式传参而非 `HardwareConfig`：
```python
def qkvsv_time_ns(t_q, t_k, t_v, t_sv, t_elec_qk, t_to_elec, t_from_elec,
                  n_chunks, mode) -> tuple[float, OverlapStats]
```
`t_to_elec / t_from_elec = bytes / (hybrid_bonding_bw_tbps * TBPS_TO_B_PER_NS)`。`OverlapStats` 记录 `t_exposed_electronic_ns`（未被隐藏的电域时间）以便 breakdown 里单列。GPU 系统走 `mode='serial'`（QK 也在同一颗卡上，只是精度不同），因此同一份代码覆盖两类系统。

### `hpca27/workload.py`
```python
DATASET_MEAN_SEQ = {'code': 2048, 'conv': 1155}   # 与 opt_comp_exp2 对齐
def resolve_seqs(dataset, batch, seq_mode, seed) -> list[int]
```
`mean` → `[mean]*batch`；`sample` → 用固定 seed 从对应 tsv 的 `input_toks` 列采样 batch 条（`random.Random(seed)`，可复现）。
`Batch` 暴露 `total_tokens = Σ S`（驱动所有 projection/FFN GEMM 的 m）与 `attn_token_pairs = Σ S²`（驱动 attention，causal 再 ×0.5），这样变长 batch 天然正确，`mean` 模式退化为旧行为。

### `hpca27/strategy.py`
```python
@dataclass(frozen=True)
class ParallelPlan:
    tp:int; dp:int; pp:int          # dp = 请求级数据并行（复制模型）
    ep:int = 1                      # MoE expert parallel
    attn_tp:int|None = None         # MoE 可用 attn TP < ep（DP-attention 风格）
    n_microbatches:int = 1          # PP 用
```
`enumerate_plans(model, system)`：在 `tp*pp*dp == n_chips` 的因子组合上枚举，过滤不可行者——
- `heads % tp == 0`、GQA 时 `kv_heads % tp == 0`（否则 KV 需复制，记 flag）；
- MoE：`routed_experts % ep == 0`、`ep | n_chips`；
- 权重+KV cache 显存 `<= hbm_cap_gb * 0.9`（INT8 权重 1 B/param）；
- `dgx_h100_2x8` 上 `tp > 8` 记为跨节点 TP（允许但通信走 `Hierarchical`）。

`select_best(model, system, batch, dataset)` 对每个候选跑一遍完整 cost model 取 min TTFT，返回 `(plan, result, all_candidates)`。`experiment.yaml` 里可用 `plan_override` 钉死策略。所有候选也写进 `output/plan_search.csv`，正文可用来论证"这就是最优切分"。

预期落点（供 sanity check，非硬编码）：LLaMA2 7B → TP=8×DP=2 或 TP=4×DP=4；LLaMA2 70B → H100 上 TP=8×PP=2，B200 NVL16 上 TP=16；Qwen3 30B A3B → attn TP=4~16 + EP=16（wafer-B200-8 上 EP=8）。

### `hpca27/dense_prefill.py`
每层 op 图（8 个 GEMM，与 opt_comp_exp2 一致）：`Q/K/V_proj → QK → SV → O_proj → FFN1(gate+up) → FFN2`。`m` 用 `total_tokens/dp`，`n/k` 按 `tp` 切。集合通信：`O_proj` 后与 `FFN2` 后各一次 AllReduce，`bytes_per_rank = tokens*H*dtype_bytes`；`pp>1` 时每个 stage 边界一次 `p2p`，并加 bubble `(pp-1)/n_microbatches * stage_time`。lightening 走 `overlap.qkvsv_time_ns` 的 N-chunk 模式。
返回 `PrefillResult(ttft_ns, throughput_tok_per_s, Breakdown, plan)`。

### `hpca27/moe_prefill.py`
Attention 部分复用 `dense_prefill` 的 attention 子函数（提取成 `attention_block()` 供两者共用，避免重复）。FFN 部分：
- routed experts：`tokens_per_rank = ceil(total_tokens * topk / ep * (1+load_imbalance))`，`load_imbalance` 默认 0.1 可配；两个 GEMM `(tokens_per_rank, H, moe_inter)` 与 `(tokens_per_rank, moe_inter, H)`；
- dispatch/combine：各一次 `topology.all2all_ns(bytes_out_per_rank = total_tokens/ep * topk/ep * H * dtype)`；
- shared experts / dense 层走 dense FFN（TP）；
- 层数聚合：`dense_layers * t_dense + (layers - dense_layers) * t_sparse`。

### `hpca27/breakdown.py`
```python
@dataclass
class Breakdown:
    compute_optical_ns; compute_electronic_ns; compute_gpu_ns
    hbm_ns                  # compute/HBM overlap 后暴露在关键路径上的时间
    hbm_total_ns            # overlap 前全部 HBM 服务时间；仅诊断，不重复计入 TTFT
    comm_tp_allreduce_ns; comm_ep_all2all_ns; comm_pp_p2p_ns; comm_dp_ns
    opt_elec_transfer_ns
    overlap_saved_ns          # 被隐藏掉的时间（负贡献）
    pp_bubble_ns
```
`+` 运算符支持累加；`assert_consistent(ttft_ns)` 断言 `Σ(各项) - overlap_saved == ttft`（容差 1e-6），照抄 `opt_comp_exp2/rebuttal/energy_breakdown.py` 的恒等式检查思路——这是防止 breakdown 与总时间脱节的关键护栏。
派生属性：`compute_ns`、`comm_ns`、`compute_frac`、`comm_frac`。

### `hpca27/report.py`
- `write_csv(rows, path)`：列 = `system, model, batch, dataset, seq_mode, plan(tp/dp/pp/ep), ttft_ms, throughput_tok_s, compute_ms, comm_ms, hbm_ms, comm_tp_ms, comm_ep_ms, comm_pp_ms, opt_elec_transfer_ms, overlap_saved_ms, compute_frac, comm_frac, feasible, notes`。
- `print_table(rows)`：按 model×batch 分组，横向对比 4 个系统的 TTFT 与 comm 占比。

### `run_experiment.py`
```
python run_experiment.py --config configs/experiment.yaml \
    [--systems ...] [--models ...] [--batch 16,128] [--dataset code,conv] \
    [--seq-mode mean|sample] [--out output/]
```
笛卡尔积 = 4 systems × 3 models × 2 batch × 2 dataset = **48 行**（×2 若同时跑 sample 模式）。dense 与 MoE 分派到 `dense_prefill` / `moe_prefill`。写 `output/prefill_results.csv` + `output/plan_search.csv` + `output/breakdown.csv`，并打印汇总表。

### `tests/test_sanity.py`
纯 stdlib `unittest`（项目除 PyYAML 外无第三方依赖，与现有仓库一致）：
1. 手算一个小 GEMM 的 roofline 时间与 `eval_gemm` 对齐；
2. 每个结果的 `Breakdown.assert_consistent`；
3. `Mesh2D` / `SwitchDomain` / `Hierarchical` 的 allreduce 在 ranks=1 时为 0、单调随 bytes 增长；
4. `enumerate_plans` 对 `Llama2_70B` 在 80 GB H100 上排除 `tp=1`（放不下）；
5. `seq_mode='mean'` 与 `batch*[mean]` 的 `sample` 结果一致；
6. 关掉光电并行（`mode='serial'`）时 lightening TTFT ≥ 开启时。

## 执行顺序

1. `hpca27/units.py`, `hardware.py`, `topology.py` + `configs/systems.yaml`（四个系统落地）
2. `ops.py`, `overlap.py`, `workload.py`, `breakdown.py`
3. `dense_prefill.py`（先跑通 LLaMA2 7B on `dgx_h100_2x8`，固定 plan）
4. `strategy.py`（接上枚举选优）
5. `moe_prefill.py`（Qwen3 30B A3B + EP）
6. `report.py`, `run_experiment.py`, `configs/experiment.yaml`, `scripts/run_all.sh`
7. `tests/test_sanity.py`, `README.md`

## Verification

```bash
cd /home/ljx/work/opt_comp_exp_hpca27
python -m unittest discover tests -v                       # 单元 + 恒等式断言
python run_experiment.py --systems dgx_h100_2x8 --models Llama_7B \
    --batch 16 --dataset code                              # 冒烟：单点
python run_experiment.py --config configs/experiment.yaml   # 全量 48 行
```

正确性检查（人工过一遍）：
- **绝对量级**：LLaMA2 70B、B=16、S=2048 → 约 `2 * 70e9 * 16*2048 ≈ 4.6 PFLOP`；16× H100 @1979 TOPS ×0.8 MFU ≈ 25.3 POPS → 理想 ≈ **182 ms**。模拟出的 TTFT 应在 200–400 ms（含 comm 与 attention）。若差一个数量级说明单位换算错了。
- **拓扑趋势**：`dgx_b200_1x8`（单节点 NVLink）的 comm 占比应低于 `dgx_h100_2x8`（IB 跨节点）；`wafer_lightening_16` 的 D2D 4 TB/s 应让 comm 占比最低。`dgx_b200_1x8` 与 `wafer_b200_8` 芯片数与算力完全相同，两者之差即纯互连之差。
- **光电并行有效性**：`wafer_lightening_16` 在 `mode='serial'` vs N-chunk 流水下 TTFT 的差值应为正且随 S 增大而增大（QK 是 O(S²)）。
- **EP 合理性**：Qwen3 30B A3B 在 batch=128 时 `comm_ep_all2all_ns` 应显著大于 batch=16（token 数线性增长）。
- **策略选优**：`output/plan_search.csv` 中最优 plan 应落在上面"预期落点"附近；若 70B 在 H100 上选出 `tp=16` 而非 `tp=8,pp=2`，检查 `Hierarchical.allreduce_ns` 是否正确惩罚了跨节点 IB。
