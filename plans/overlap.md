# GEMM–Collective Overlap 开发方案

## 1. 目标与适用范围

本方案为当前 prefill 解析模型加入 GEMM–collective 的 tile 级通信计算重叠评估，支持以下四个主配置：

- `dgx_h100_2x8`
- `dgx_b200_1x8`
- `wafer_b200_8`
- `wafer_lightening_16`

参考资料为：

- `overlap_ref/ParallelKittens_论文详细总结.docx`
- `overlap_ref/CUTLASS_Blackwell与NVSHMEM_GEMM_AllReduce总结.docx`

两份资料共同支持的核心机制是：GEMM 的一个输出 tile 完成后，立即发起该 tile 的 collective；通信 tile `i` 与后续计算 tile `i+1` 重叠。它不是“当前层通信与下一层任意计算取最大值”，也不是把完整模型的 compute 和 communication 直接取 `max`。

第一阶段只实现证据最充分、也最符合当前负载的 TP GEMM+AllReduce：

- Attention：`o_proj GEMM + TP AllReduce`
- Dense FFN：`ffn_down GEMM + TP AllReduce`
- MoE 的 dense/shared expert：`down GEMM + TP AllReduce`
- TP-sharded expert：`moe_down GEMM + TP AllReduce`

MoE `dispatch All-to-All + expert_up GEMM` 可在第二阶段接入。ParallelKittens 对该方向有实验，但它与 TP AllReduce 的依赖方向、数据不规则性和校准数据均不同，不能与第一阶段共用同一组参数。PP P2P 不属于本阶段范围。

本方案输出的是 **model-based projection（基于模型的预测）**。除论文明确覆盖的 H100 配置外，其余结果必须标明“论文间接校准”或“架构类推”，不能表述为目标系统实测。

---

## 2. 统一延时模型

### 2.1 基本量

对每个可融合算子对定义：

- `G`：当前项目 roofline 模型得到的 producer GEMM 延时；
- `C`：当前拓扑模型得到的完整 collective 延时；
- `N`：有效流水块数，而不是物理输出 tile 的总数；默认取 8；
- `s_g >= 1`：为通信资源预留、tile 化或占用通信 SM 后的 GEMM 降速因子；
- `s_c > 0`：融合 collective 相对当前完整 collective 模型的时间因子；第一版固定为 1，避免在没有独立证据时混入算法加速；
- `eta in [0,1]`：流水线对“理论可隐藏部分”的利用率；
- `O`：tile 通知、同步、mesh 多跳控制、缓冲区管理等不可重叠开销。

先定义：

```text
G' = s_g * G
C' = s_c * C

T_serial' = G' + C'
T_ideal   = max(G', C') + min(G', C') / N
H         = T_serial' - T_ideal
          = (1 - 1/N) * min(G', C')
```

重叠开启后的算子对延时为：

```text
T_overlap = T_serial' - eta * H + O
```

性质：

- `N=1` 或 `eta=0` 时退化为串行；
- `eta=1, O=0` 时等于理想 tile pipeline；
- 模型只隐藏 `min(G', C')` 中的一部分，不会把所有通信无条件消除；
- `O` 和 `s_g` 允许重叠开启后反而变慢，这符合实际资源争用情况。

`N` 使用“有效流水块数”而不是物理 tile 数，是因为当前 `Topology` 中的 latency 是完整 collective 的解析参数，不能把它当成 device-side tile 通知延迟并重复成百上千次。后续若获得 tile 级同步延迟，再改成显式事件模型。

### 2.2 延时与 breakdown 记账

每个融合算子对仍记录完整 `G` 和 `C`，另行记录：

```text
compute_resource_overhead = (s_g - 1) * G
collective_adjustment     = (s_c - 1) * C
overlap_saved             = eta * H
tile_overhead             = O
```

最终满足：

```text
T_overlap = G + C
            + compute_resource_overhead
            + collective_adjustment
            + tile_overhead
            - overlap_saved
```

不得把 overlap 后的 collective 直接改成“暴露通信时间”后又减一次 overlap，否则会重复扣减。

---

## 3. 四种配置的开关与模式

### 3.1 实验级开关

在 `configs/experiment.yaml` 增加：

```yaml
cost_model:
  gemm_collective_overlap: off     # off | on
  overlap_scenario: conservative   # conservative | optimistic | ideal
```

命令行增加等价覆盖项：

```text
--gemm-collective-overlap off|on
--overlap-scenario conservative|optimistic|ideal
```

含义：

- `off`：所有 GEMM+collective 保持当前串行实现，`T=G+C`；
- `on/conservative`：使用论文校准后的效率以及保守的架构迁移系数；
- `on/optimistic`：完整迁移论文校准出的 tile pipeline 效率，但仍使用目标拓扑自己的 `C`；
- `on/ideal`：`eta=1, s_g=s_c=1, O=0`，只作为理论上限。

lightening 现有的光域–电域 Attention overlap 与新开关相互独立。建议将现有配置字段逐步重命名为 `opt_elec_overlap_mode/chunks`，新功能统一使用 `gemm_collective_overlap_*`，避免两个 overlap 混淆。

为方便完整消融，运行脚本应支持四组预设：

| 预设 | 光电 Attention overlap | GEMM–collective overlap |
|---|---:|---:|
| `none` | off | off |
| `opt_elec_only` | on | off |
| `comm_only` | off | on |
| `all` | on | on |

前三个 GPU/B200 配置没有光电 overlap，因此 `opt_elec_only` 与 `none` 等价；该四组预设主要用于 lightening 消融。

### 3.2 系统级校准配置

新增 `configs/overlap.yaml`，保存论文原始数据、校准方法和迁移系数，不把论文数字硬编码到 workload 中。建议结构：

```yaml
defaults:
  effective_chunks: 8
  gemm_slowdown: 1.0
  collective_factor: 1.0
  tile_overhead_ns: 0.0

systems:
  dgx_h100_2x8:
    method: h100_ar_direct
    conservative_transfer: 0.75
    optimistic_transfer: 1.0

  dgx_b200_1x8:
    method: b200_ar_from_rs
    conservative_transfer: 0.75
    optimistic_transfer: 1.0

  wafer_b200_8:
    method: wafer_b200_from_b200_ar
    mesh_transfer_conservative: 0.5
    mesh_transfer_optimistic: 1.0

  wafer_lightening_16:
    method: lightening_from_wafer_b200
    mesh_transfer_conservative: 0.5
    mesh_transfer_optimistic: 1.0
    optical_tile_factor_conservative: 0.5
    optical_tile_factor_optimistic: 1.0
```

这些 transfer 值是明确暴露的建模假设，不是论文测量值。主表默认使用 `conservative`，同时输出 `optimistic` 和 `ideal` 供敏感性分析。

四个系统在 `on` 状态下的计算路径如下：

| 系统 | overlap-on 方法 | 证据等级 |
|---|---|---|
| `dgx_h100_2x8` | H100 GEMM+AR 论文数据直接校准；跨节点 TP 需降级为外推 | 8×H100 节点内直接证据 |
| `dgx_b200_1x8` | B200 GEMM+RS + H100 AR/RS 修正，间接得到 B200 AR | 间接校准 |
| `wafer_b200_8` | 迁移 B200 AR 的 overlap 效率，重新计算 mesh AllReduce | 拓扑类推 |
| `wafer_lightening_16` | 迁移 wafer B200 效率，再乘光 GEMM tile 输出系数 | 架构类推 |

---

## 4. H100 的论文校准方法

### 4.1 论文数据

ParallelKittens 在 8×H100、BF16、局部 GEMM `(M,N,K)=(L,L,L/8)` 上给出的 GEMM+AllReduce 数据为：

| L | local K | 串行 TFLOP/s | fused TFLOP/s | 加速 `R_AR` |
|---:|---:|---:|---:|---:|
| 2048 | 256 | 20 | 29 | 1.450 |
| 4096 | 512 | 73 | 107 | 1.466 |
| 8192 | 1024 | 179 | 250 | 1.397 |
| 16384 | 2048 | 310 | 476 | 1.535 |
| 32768 | 4096 | 451 | 624 | 1.384 |

数值来自论文图中已经四舍五入的柱状标签。若需要恢复论文绝对延时：

```text
FLOPs(L) = 2 * L * L * (L/8)
T = FLOPs / (throughput_TFLOPS * 1e12)
```

项目校准优先使用加速比 `R_AR`，因为当前 roofline 与论文实机的绝对 GEMM 吞吐未必一致。

### 4.2 反推 eta

对每个论文点，用当前模型构造同等参考配置：

- chip：H100；
- precision：BF16/FP16，不使用项目默认 INT8；
- TP：8；
- topology：单个 8-GPU NVLink/NVSwitch 域；
- message：`L * L * 2` bytes；
- GEMM：`(L,L,L/8)`。

得到 `G_ref`、`C_ref` 后：

```text
T_serial_model = G_ref + C_ref
T_target       = T_serial_model / R_AR
H_ref          = (1 - 1/N) * min(G_ref, C_ref)

eta_raw = (T_serial_model + O_ref - T_target) / H_ref
eta_h100 = clamp(eta_raw, 0, 1)
```

如果 `eta_raw > 1`，说明论文 fused 收益还包含 collective 算法改变、kernel launch 减少、布局变化或当前模型误差。实现中必须：

1. 将可迁移的物理 overlap 效率截断为 1；
2. 把超出部分记录为 `non_overlap_residual`；
3. 不把该 residual 迁移到 B200 或 wafer。

### 4.3 映射到实际负载

每个实际 producer GEMM 根据本地 `K` 在上述五个校准点之间按 `log2(K)` 插值 `eta_h100`。同时输出 shape-distance 标志：

- `in_domain`：`K` 在 256–4096 内，且矩阵长宽比接近论文形状；
- `extrapolated_shape`：`K` 超出范围或矩形形状差异较大。

对于 `extrapolated_shape`：

- conservative：乘配置中的 `conservative_transfer`；
- optimistic：保留完整插值效率；
- ideal：忽略校准，直接取 1。

`dgx_h100_2x8` 还需检查 TP communicator：

- `tp <= 8` 且位于单个 NVLink 域：可使用直接校准；
- `tp = 16` 跨 InfiniBand：只能使用 extrapolated 标记，`C` 必须由 `Hierarchical` 拓扑重新计算，不能继续称为论文直接校准。

项目主 GEMM 为 INT8。迁移时保留论文校准出的 `eta`，但 `G` 必须重新使用当前 INT8 roofline 计算。INT8 计算更快后，`min(G,C)` 会自动变小，从而减少可隐藏通信，不能继续直接套用论文的 1.38–1.54×。

---

## 5. B200 的论文校准与 AR 类推

### 5.1 已有证据边界

- ParallelKittens 给出 8×B200 GEMM+ReduceScatter 数据；
- CUTLASS+NVSHMEM 给出 B200 GEMM+AllReduce 的 tile 融合实现机制，但没有标准加速比；
- 因此 B200 GEMM+AR 只能由论文数据间接校准，不能标成直接测量。

### 5.2 用 H100 的 AR/RS 关系修正 B200 RS

H100 GEMM+RS 加速比由论文标签计算：

| L | H100 RS 加速 | H100 AR 加速 | `Q=AR/RS` |
|---:|---:|---:|---:|
| 2048 | 52/33 = 1.576 | 29/20 = 1.450 | 0.920 |
| 4096 | 140/114 = 1.228 | 107/73 = 1.466 | 1.194 |
| 8192 | 310/239 = 1.297 | 250/179 = 1.397 | 1.077 |
| 16384 | 575/389 = 1.478 | 476/310 = 1.535 | 1.039 |
| 32768 | 744/510 = 1.459 | 624/451 = 1.384 | 0.948 |

B200 GEMM+RS 数据及 AR 推测为：

```text
R_B200_AR_est(L) = R_B200_RS(L) * Q_H100(L)
```

| L | B200 RS 加速 | 推测 B200 AR 加速 |
|---:|---:|---:|
| 2048 | 31/24 = 1.292 | 1.19 |
| 4096 | 223/137 = 1.628 | 1.94 |
| 8192 | 578/424 = 1.363 | 1.47 |
| 16384 | 1101/729 = 1.510 | 1.57 |
| 32768 | 1409/960 = 1.468 | 1.39 |

该 ratio-of-ratios 方法假设：从 RS 调整到 AR 的相对影响能够从 H100 迁移到 B200。它是论文数据类推，不是 B200 AR 实测。

### 5.3 在 B200 参考系统上反推 eta

用 `dgx_b200_1x8` 的 B200 计算能力与 8-GPU NVLink topology，构造与论文相同的 BF16 GEMM 和 FP16/BF16 输出通信：

```text
T_serial_model = G_b200_ref + C_b200_ar_ref
T_target       = T_serial_model / R_B200_AR_est
H_ref          = (1 - 1/N) * min(G_b200_ref, C_b200_ar_ref)

eta_raw        = (T_serial_model + O_ref - T_target) / H_ref
eta_b200_ar    = clamp(eta_raw, 0, 1)
```

与 H100 一样，`eta_raw > 1` 的部分作为 NVLink/NVLS 特定 residual 保存但不向 wafer 迁移。实际 INT8 workload 使用 `eta_b200_ar`，重新计算自己的 `G`、`C` 和 hideable time。

最终 B200 算子对使用：

```text
T_b200 = G_b200 + C_nvlink
         - eta_effective * (1 - 1/N) * min(G_b200, C_nvlink)
         + O_b200
```

其中 conservative/optimistic 分别乘对应 transfer factor；ideal 直接取 `eta=1`。

---

## 6. wafer_b200_8：论文校准后迁移到 mesh

### 6.1 迁移内容

wafer B200 只迁移上一节得到的 `eta_b200_ar`，因为它描述 tile producer/consumer 流水线利用率。以下内容不得迁移：

- NVSwitch/NVLS 特定 residual；
- DGX B200 的完整 AR 加速比；
- NVLink collective 的绝对延时。

目标系统重新计算：

```text
G_wafer = 当前 B200 INT8 GEMM roofline 延时
C_mesh  = Mesh2D.allreduce_ns(output_bytes, tp)
```

输出数据量仍为：

```text
output_bytes = tokens_on_rank * hidden * dtype_bytes(comm_precision)
```

### 6.2 mesh 迁移公式

```text
eta_wafer_b200 = eta_b200_ar * q_mesh

T_wafer_b200 = G_wafer + C_mesh
                - eta_wafer_b200
                  * (1 - 1/N) * min(G_wafer, C_mesh)
                + O_mesh
```

场景参数：

- off：`q_mesh=0`；
- conservative：`q_mesh=0.5`；
- optimistic：`q_mesh=1.0`；
- ideal：直接令 `eta=1, O_mesh=0`。

`q_mesh=1` 只表示“tile 调度效率完整迁移”，并不假设 mesh 与 NVLink 一样快；绝对通信差异已经由 `C_mesh` 表达。

第一版 `O_mesh` 可以为显式配置的固定每算子对开销：

```text
O_mesh = (N - 1) * mesh_tile_sync_ns
```

若没有 tile sync 数据，主结果必须同时给出 `mesh_tile_sync_ns=0` 的上界和非零敏感性扫描，不能把 0 描述成硬件事实。

结果标签使用：

```text
calibration_method = b200_rs_h100_ratio_to_ar_then_mesh
evidence_level     = topology_extrapolation
```

---

## 7. wafer_lightening_16：mesh 迁移后再加入光计算 producer 假设

### 7.1 两级迁移

lightening 没有 CUDA SM、CUTLASS/NVSHMEM kernel 或实测 GEMM+AR 数据，不能直接继承 GPU 实现。只复用抽象流水线：光 GEMM 逐 tile 产生结果，D2D 网络消费已完成 tile。

先取得 wafer B200 的通信侧效率，再乘光计算 producer 的 tile 输出能力：

```text
eta_lightening = eta_b200_ar * q_mesh * q_optical
```

其中：

- `q_mesh`：从 NVLink tile pipeline 到 4×4 mesh 的迁移系数；
- `q_optical`：光 GEMM 是否能逐 tile 发布、被 D2D 立即消费的系数。

建议场景：

| 模式 | `q_mesh` | `q_optical` | 含义 |
|---|---:|---:|---|
| off | 0 | 0 | 完全串行 |
| conservative | 0.5 | 0.5 | mesh 和光 tile producer 均只保留一半效率 |
| optimistic | 1.0 | 1.0 | 完整迁移 B200 校准效率 |
| ideal | — | — | 直接令最终 `eta=1` |

### 7.2 延时公式

```text
G_opt   = optical GEMM 延时
C_mesh  = 4x4 Mesh2D AllReduce 延时

T_lightening = G_opt + C_mesh
               - eta_lightening
                 * (1 - 1/N) * min(G_opt, C_mesh)
               + O_optical_mesh
```

`O_optical_mesh` 至少预留以下可配置项：

- `optical_tile_publish_ns`：光 GEMM tile 发布/写入可通信缓冲区；
- `mesh_tile_sync_ns`：跨 chip ready/signal/wait；
- `hbm_contention_factor`：光 GEMM 与 D2D 同时访问 HBM 的资源竞争；
- `interface_transfer_ns`：若 D2D 必须经过电子 die 或 hybrid bonding，则计入额外传输。

只有在体系结构明确说明 D2D 不能直接消费统一 HBM 中的光 GEMM 输出时，才加入：

```text
interface_transfer_ns = communicated_bytes / hybrid_bonding_bandwidth
```

否则不得重复计算项目现有的光电传输。

现有光域–电域 Attention overlap 与本节的 GEMM–collective overlap 分别记账：前者发生在 Q/K/V–QK–SV 流水，后者发生在 `o_proj/down` 输出阶段。二者不能共用一个无来源说明的 `overlap_saved` 字段。

结果标签使用：

```text
calibration_method = b200_rs_h100_ratio_to_ar_then_mesh_then_optical
evidence_level     = architecture_extrapolation
```

---

## 8. 具体开发内容

### 8.1 新增校准数据与加载器

新增：

```text
configs/overlap.yaml
hpca27/overlap_calibration.py
```

`overlap_calibration.py` 负责：

1. 读取并校验论文原始吞吐数据；
2. 计算 H100 AR、H100 RS、B200 RS 加速比；
3. 计算 `R_B200_AR_est`；
4. 在参考硬件/拓扑上反推每个 local-K 点的 `eta`；
5. 对 `log2(K)` 做分段线性插值；
6. 返回 calibration source、shape-domain 和 residual；
7. 严格限制最终可迁移 `eta` 在 `[0,1]`。

建议数据结构：

```python
@dataclass(frozen=True)
class CalibrationPoint:
    local_k: int
    speedup: float
    eta_raw: float
    eta_overlap: float
    non_overlap_residual_ns: float

@dataclass(frozen=True)
class OverlapProfile:
    method: str
    scenario: str
    effective_chunks: int
    eta: float
    gemm_slowdown: float
    collective_factor: float
    tile_overhead_ns: float
    evidence_level: str
```

### 8.2 扩展 overlap 计算模块

在 `hpca27/overlap.py` 中保留现有 `attention_overlap`，新增独立函数：

```python
def gemm_collective_overlap(
    t_gemm_ns: float,
    t_collective_ns: float,
    profile: OverlapProfile,
) -> CommOverlapStats:
    ...
```

返回值至少包含：

```text
t_total_ns
t_serial_ns
t_ideal_ns
t_gemm_effective_ns
t_collective_effective_ns
t_hidden_ns
t_overhead_ns
eta
chunks
method
evidence_level
```

该函数只做两阶段流水线代数，不读取模型、硬件或 topology，方便单元测试。

### 8.3 在 LayerCost 中加入融合算子对

在 `hpca27/blocks.py` 增加统一 helper，例如：

```python
def add_gemm_collective_pair(
    cost: LayerCost,
    gemm: OpResult,
    collective_ns: float,
    comm_bucket: str,
    profile: OverlapProfile,
) -> CommOverlapStats:
    ...
```

处理顺序：

1. `charge_op` 记录完整 GEMM compute/HBM；
2. 对应 `comm_bucket` 记录完整 collective；
3. 记录 compute/collective/tile overhead；
4. 记录对应类型的 overlap saved；
5. `cost.t_ns` 只增加 `T_overlap`。

不得先 `cost.add_op(gemm)`、再 `cost.add_time(collective)`、最后额外加入 `T_overlap`，否则会重复计时。

### 8.4 重构 workload 中的算子边界

当前 `attention_block` 已经把 `o_proj` 加入总时间，而调用者随后单独添加 TP AllReduce。需要重构为一个明确的 producer/collective pair：

```text
Q/K/V -> QK -> SV -> [o_proj + TP AllReduce]
```

`dense_ffn_block` 重构为：

```text
ffn_up -> [ffn_down + TP AllReduce]
```

随后从以下位置删除原有的独立 TP AllReduce 累加：

- `hpca27/dense_prefill.py`
- `hpca27/moe_prefill.py`

当 `tp=1` 或开关为 `off` 时，helper 自动退化为原来的串行/零 collective 行为。

MoE 第一阶段仅处理其中的 TP AllReduce。第二阶段若实现 EP overlap：

```text
[dispatch All-to-All + moe_up] -> moe_down -> combine All-to-All
```

必须使用单独的 `ep_overlap_profile`，不能套用 AR 的 `eta`。在没有 EP 校准实现前，combine 保持串行。

### 8.5 SystemSpec、实验驱动与策略搜索

扩展 `SystemSpec` 或新增独立 runtime cost-model 配置，传递：

```text
comm_overlap_enabled
comm_overlap_scenario
comm_overlap_method
effective_chunks
```

推荐把论文与实验参数放在 cost-model context 中，而不是视为不可变硬件规格；同一系统需要在一次 sweep 中运行 off/conservative/optimistic/ideal。

`evaluate.select_best` 必须对每个 overlap 模式重新搜索并行计划。不能先用非重叠模型选出一个 plan，再只对最终结果做后处理，因为 overlap 可能改变 TP/DP/PP 最优点。

### 8.6 Breakdown 与输出字段

将当前单一 `overlap_saved_ns` 拆成：

```text
opt_elec_overlap_saved_ns
tp_overlap_saved_ns
ep_overlap_saved_ns
overlap_overhead_ns
```

第一版将 `compute_resource_overhead`、非负的 `collective_adjustment` 和
`tile_overhead` 汇总进 `overlap_overhead_ns`；它们在
`overlap_detail.csv` 中仍应分别保留，方便判断收益是否被资源争用抵消。
由于第一版固定 `s_c=1`，暂不处理负的 collective adjustment；后续若要
表达融合算法本身降低通信时间，应新增独立的 signed adjustment 字段，
不能混进 `overlap_saved_ns`。

提供派生属性：

```text
overlap_saved_ns = opt_elec + tp + ep
```

一致性公式改为：

```text
TTFT = positive breakdown fields
       + overlap_overhead
       - opt_elec_overlap_saved
       - tp_overlap_saved
       - ep_overlap_saved
```

`prefill_results.csv` 增加：

```text
gemm_collective_overlap
overlap_scenario
calibration_method
evidence_level
effective_chunks
tp_overlap_saved_ms
ep_overlap_saved_ms
overlap_overhead_ms
shape_extrapolated
```

另新增 `output/overlap_detail.csv`，每个被融合的算子对一行：

```text
case,system,plan,op,M,N,K,tp,G_ms,C_ms,eta,chunks,
T_serial_ms,T_ideal_ms,T_overlap_ms,overlap_saved_ms,
overhead_ms,calibration_method,evidence_level
```

该明细是检查“整模型加速来自哪些 GEMM+collective”的主要依据。

### 8.7 输出目录与消融

建议生成：

```text
output/overlap/serial/
output/overlap/conservative/
output/overlap/optimistic/
output/overlap/ideal/
```

主论文表至少同时给出 serial、conservative 和 ideal；H100/B200 可额外给出 paper-calibrated/indirect-calibrated 标签，wafer 必须使用 extrapolated 标签。

---

## 9. 测试与验收标准

### 9.1 单元测试

为统一 overlap 函数增加：

1. `N=1` 时 `T_overlap = G'+C'+O`；
2. `eta=0` 时等于串行；
3. `eta=1, O=0` 时等于 `max(G',C')+min(G',C')/N`；
4. 在其他参数不变时，增加 `eta` 不会增加延时；
5. 在其他参数不变时，增加 `s_g` 或 `O` 不会降低延时；
6. `eta` 超出 `[0,1]` 时拒绝或在校准层显式截断，不能静默传播；
7. `tp=1` 时 collective 和 TP overlap saved 均为 0；
8. off 模式的全部现有测试结果在容差内保持不变。

### 9.2 校准测试

1. 从论文吞吐标签重新计算出的 H100 AR、H100 RS、B200 RS ratio 与表中一致；
2. B200 AR ratio-of-ratios 结果与本方案表格一致；
3. 校准得到的 transferable `eta` 全部位于 `[0,1]`；
4. 超出 1 的 residual 被记录且没有迁移到 wafer；
5. H100 TP=16 被标记为跨节点外推，而不是直接校准。

### 9.3 端到端测试

1. 所有模式都满足 breakdown 恒等式；
2. serial 模式与修改前结果一致；
3. ideal 模式不低于数学下界；
4. 有非零 TP collective 的负载应产生 `tp_overlap_saved_ms`；
5. `tp=1` 的负载不能凭空获得 TP overlap 收益；
6. lightening 的光电 overlap 与 GEMM–collective overlap 分栏记录；
7. 每个 overlap 模式重新运行 plan search，并允许最优 plan 改变；
8. `overlap_detail.csv` 的算子对延时之和与总 breakdown 一致。

### 9.4 结果解释要求

报告中必须明确：

- H100 8-GPU 节点内结果：论文直接校准后的模型预测；
- B200：由 B200 RS 和 H100 AR/RS 关系间接校准；
- wafer B200：B200 overlap 效率向 mesh 的拓扑类推；
- lightening：进一步加入光 GEMM tile producer 假设的架构类推；
- 所有结果均非本项目的目标硬件实测。

不得将 B200 RS 的 1.29–1.63×、推测 B200 AR 的 1.19–1.94×或 H100 AR 的 1.38–1.54×直接乘到完整模型 TTFT。它们只用于校准对应 GEMM+collective 算子对的流水效率。

---

## 10. 推荐开发顺序

1. 增加 `configs/overlap.yaml`、论文数据解析和校准单元测试；
2. 在 `overlap.py` 实现纯函数形式的统一 GEMM–collective 模型；
3. 扩展 breakdown 和 CSV schema；
4. 重构 `o_proj + AR` 与 `ffn_down + AR` 的算子边界；
5. 接入 H100 direct calibration 与 B200 indirect calibration；
6. 接入 wafer B200 mesh transfer；
7. 接入 lightening optical producer transfer，并验证与现有光电 overlap 不重复；
8. 重新运行全部 plan search、sanity tests 和四档 overlap ablation；
9. 最后再评估是否加入 MoE dispatch+expert GEMM overlap。

完成第一阶段后，项目应能对四种系统分别输出可复现的 serial、conservative、optimistic 和 ideal TTFT，并能追溯每一项 overlap 收益来自哪个 GEMM+collective、哪组论文数据以及哪一级类推假设。
