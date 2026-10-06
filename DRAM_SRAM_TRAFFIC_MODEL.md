# DRAM–SRAM 等效读写量建模

本文整理 TORCH 端到端 LLM 预填充分析中，考虑每芯片 512 MB SRAM 容量约束的 DRAM 读写量计算方法。以下是建议采用的分析模型，不代表当前模拟器已经实现了这些容量约束和分块策略。

## 1. 定义与建模边界

**DRAM 等效读写量是算子执行期间，实际跨越 DRAM–SRAM 边界的累计字节数。** 同一数据重复加载时重复计数；只在 SRAM 内被重复使用时，不增加 DRAM 流量。

对所有传输的数据块求和：

\[
D_{\mathrm{DRAM}}
=\sum_x \operatorname{Bytes}(x)
\left(N_{\mathrm{read},x}+N_{\mathrm{write},x}\right).
\]

其中，传输次数由实际采用的分块、循环顺序和数据驻留策略决定，不能仅根据总工作集与 SRAM 容量的比值推算。

本文首先假设单个算子的输入最初位于 DRAM，输出最终写回 DRAM；不考虑跨算子融合带来的流量减少。所有矩阵尺寸都是经过 TP、DP、EP 等并行划分后，单芯片实际处理的局部尺寸。计数采用有效数据字节数；若存在事务对齐、填充或额外元数据，应另行计入，或明确由有效带宽反映相关效率损失，避免重复惩罚。

## 2. GEMM 的最低读写量

考虑：

\[
C_{m\times n}=A_{m\times k}B_{k\times n}.
\]

设输入激活、权重、最终输出的每元素字节数分别为 \(b_A,b_B,b_C\)，累加器每元素字节数为 \(b_{\mathrm{acc}}\)。累加器精度可能高于输入和输出精度，不能默认都按 INT8 计容量。

如果每个输入元素只读取一次，最终输出只写回一次，且不需要读取旧的 \(C\)，则：

\[
\boxed{D_0=mkb_A+knb_B+mnb_C.}
\]

当三种数据使用相同字节数 \(b\) 时，退化为当前普通 GEMM 采用的形式：

\[
D_0=(mk+kn+mn)b.
\]

若算子包含对旧输出的读取，例如 \(C=AB+\beta C\) 且 \(\beta\ne0\)，则还需计入读取旧 \(C\) 的流量。量化参数等辅助数据同样应按实际访问计入。

## 3. 输出 tile 驻留的分块方案

选择 tile 尺寸 \(m_t,k_t,n_t\)，分块数量为：

\[
I=\left\lceil\frac{m}{m_t}\right\rceil,\qquad
J=\left\lceil\frac{n}{n_t}\right\rceil,\qquad
L=\left\lceil\frac{k}{k_t}\right\rceil.
\]

每次将一个输出 tile 留在 SRAM 中，沿完整的 \(k\) 维累加后再写回：

```text
for each row tile i:
    for each column tile j:
        initialize C[i,j] in SRAM
        for each reduction tile l:
            load A[i,l] and B[l,j] from DRAM
            accumulate A[i,l] × B[l,j] into C[i,j]
        write final C[i,j] to DRAM
```

假设不同输出 tile 之间不保留输入数据，并且边界 tile 只搬运有效元素，则：

| 数据 | DRAM 访问次数 | 累计字节数 |
|---|---|---|
| A | 每个元素为不同输出列块读取 \(J\) 次 | \(Jmkb_A\) |
| B | 每个元素为不同输出行块读取 \(I\) 次 | \(Iknb_B\) |
| C | 每个元素最终写回一次 | \(mnb_C\) |

因此：

\[
\boxed{D_{\mathrm{actual}}=Jmkb_A+Iknb_B+mnb_C.}
\]

相对于最低流量，重复读取为：

\[
D_{\mathrm{reload}}=(J-1)mkb_A+(I-1)knb_B.
\]

这里不再乘 \(L\)：沿 \(k\) 维的所有小块合计已经覆盖完整 \(k\) 维。只要输出 tile 始终驻留 SRAM，沿 \(k\) 分块本身不会产生部分和的 DRAM 写回。

以上是该特定调度的流量公式，不是所有 GEMM 实现的通用流量。如果能够跨输出 tile 保留 A 或 B，应按实际复用扣除避免的读取。

## 4. 512 MB SRAM 的容量约束

对于上述方案，若 A 和 B 都采用双缓冲，一个简化的容量约束是：

\[
\boxed{
2m_tk_tb_A+2k_tn_tb_B+m_tn_tb_{\mathrm{acc}}
+S_{\mathrm{out}}+S_{\mathrm{other}}
\le S_{\mathrm{chip}}.
}
\]

各项含义如下：

- 前两项：当前 tile 与下一 tile 的输入缓冲空间。
- 第三项：输出 tile 的驻留累加器空间。
- \(S_{\mathrm{out}}\)：异步写回所需的额外输出缓冲空间。
- \(S_{\mathrm{other}}\)：其他同时驻留的数据、工作空间等。
- \(S_{\mathrm{chip}}\)：每芯片 SRAM 总容量，本文设为 512 MB。

实现时应明确容量单位：512 MB 为 \(512\times10^6\) 字节，512 MiB 为 \(512\times2^{20}\) 字节。如果 SRAM 分散在多个计算单元且不能统一访问，还需检查局部容量与映射约束，不能仅按总容量判断可行性。

如果多个 tile 并发执行，需要合计其缓冲区占用；共享驻留数据按实际共享方式计数。双缓冲的系数 2 影响 SRAM 占用，不意味着 DRAM 流量自动翻倍。

## 5. 其他驻留策略及其流量

### 5.1 完整权重驻留

即使 A、B、C 的总大小超过 SRAM，若完整权重 B 可以驻留，仍然可能实现最低流量：

```text
load full B into SRAM and retain it
for each row tile i:
    load A[i,:]
    compute C[i,:] using resident B
    write C[i,:] to DRAM
```

一个相应的容量条件为：

\[
knb_B+2m_tkb_A+m_tnb_{\mathrm{acc}}
+S_{\mathrm{out}}+S_{\mathrm{other}}
\le S_{\mathrm{chip}}.
\]

此时：

\[
\boxed{D_{\mathrm{actual}}=mkb_A+knb_B+mnb_C=D_0.}
\]

因此，工作集超过 512 MB 并不必然增加 DRAM 流量。关键是可驻留的数据能否支持所需复用，不能将最低流量简单乘以 \(\lceil\text{工作集大小}/\text{SRAM 容量}\rceil\)。

### 5.2 权重列块驻留

如果完整权重无法驻留，可以保留覆盖完整 \(k\) 维的权重列块 \(B[:,j]\)，并用该块遍历全部输入行块：

```text
for each column tile j:
    load B[:,j] into SRAM and retain it
    for each row tile i:
        load A[i,:]
        compute C[i,j]
        write C[i,j] to DRAM
```

权重每个元素只读一次，A 则为每个列块读取一次：

\[
\boxed{D_{\mathrm{actual}}=Jmkb_A+knb_B+mnb_C.}
\]

对应容量检查至少应覆盖驻留权重列块、输入双缓冲、输出累加器和其他空间：

\[
kn_tb_B+2m_tkb_A+m_tn_tb_{\mathrm{acc}}
+S_{\mathrm{out}}+S_{\mathrm{other}}
\le S_{\mathrm{chip}}.
\]

如果还需要提前加载下一权重列块，必须增加其缓冲空间；否则列块切换时的加载可能形成启动开销。

## 6. 中间结果溢出流量

若某调度不能让输出累加器跨全部 \(L\) 个归约块驻留，而是在每个非最终归约块之后将部分和写回 DRAM、下一次更新前重新读取，那么额外流量为：

\[
\boxed{D_{\mathrm{spill}}=2(L-1)mnb_{\mathrm{acc}}.}
\]

系数 2 表示一次写出和一次读回。最终输出写回的 \(mnb_C\) 已包含在 \(D_0\) 中，不应再次计入。

该公式针对串行归约过程中部分和反复写回的方案，不直接适用于所有 split-K 或并行归约实现。若只有部分输出溢出，应只统计对应元素。

容量不足也不必然引起部分和溢出：缩小输出 tile、使累加器驻留，可能更划算。重复读取和溢出必须来自同一个实际调度，不能把互斥方案的开销叠加。

在本文算子边界假设下，可统一写为：

\[
\boxed{D_{\mathrm{actual}}=D_0+D_{\mathrm{reload}}+D_{\mathrm{spill}}.}
\]

如果采用跨算子融合并在 SRAM 保留中间张量，还需去掉实际避免的写回和读取，不能继续无条件使用独立算子的 \(D_0\) 之和。

## 7. 接入现有 Roofline 时间模型

假设 DRAM 读写共享有效带宽，则：

\[
T_{\mathrm{DRAM}}=\frac{D_{\mathrm{actual}}}{BW_{\mathrm{DRAM,eff}}}.
\]

在异步搬运与计算重叠、SRAM 带宽足够，并且忽略流水线启动和收尾开销的稳态近似下：

\[
\boxed{
T_{\mathrm{op}}\approx
\max\left(\frac{2mkn}{P_{\mathrm{eff}}},
\frac{D_{\mathrm{actual}}}{BW_{\mathrm{DRAM,eff}}}\right).
}
\]

暴露访存时间继续按下式计算：

\[
T_{\mathrm{exposed}}
=\max\left(0,T_{\mathrm{DRAM}}-T_{\mathrm{compute}}\right).
\]

DRAM–SRAM 搬运已经包含在上述 DRAM 读写中，不应再把相同搬运作为另一个串行时间项重复加入。双缓冲只影响能否重叠及所需容量，不减少实际传输字节数。

容量约束下选出的分块还必须能支撑采用的有效计算吞吐率。如果 tile 太小而降低计算利用率，需要相应调整 \(P_{\mathrm{eff}}\)。有限 tile 数量、阶段不均衡、初始驻留数据加载和最终写回可能使完整执行时间高于该稳态近似，应评估其影响。

端到端分析应将更新后的算子时间接入现有层级、通信和重叠调度。不能将所有算子的字节数直接合并后只做一次全模型的 \(\max\)，也不能把所有芯片累计字节数除以单芯片带宽作为端到端时间。

## 8. Attention 的处理边界

Attention 应按实际执行方式独立统计读写量，不能直接将普通 GEMM 默认的矩阵流量套到融合 Attention 上。

不将完整 attention score matrix 写回 DRAM，并不意味着 Q、K、V 都只读取一次。其重复读取、输出累加器和 softmax 状态的驻留情况，取决于具体分块及 SRAM 容量。对光电混合执行，还应区分 DRAM–SRAM 流量与光域/电域之间的传输，按实际数据路径分别计费。

当前代码对 QK/SV 使用显式读写元素数，但尚未据 512 MB SRAM 容量推导重复加载量。引入容量模型时，需要单独检查这部分假设。

## 9. 建议报告的指标与计算流程

定义 DRAM 流量放大倍数：

\[
\boxed{\alpha_{\mathrm{IO}}=\frac{D_{\mathrm{actual}}}{D_0}.}
\]

在本文独立算子边界下，\(\alpha_{\mathrm{IO}}=1\) 表示容量约束没有增加流量；大于 1 表示存在重复加载或中间结果溢出。

建议的计算流程为：

1. 根据并行策略确定单芯片算子形状与实际数据精度。
2. 确定可用 SRAM、局部可访问性及同时驻留的数据。
3. 为候选驻留策略和 tile 尺寸检查容量与执行可行性。
4. 按同一调度统计每个数据块的 DRAM 读写次数，得到实际流量。
5. 将流量代入 Roofline 模型，并检查计算利用率和启动/收尾近似。
6. 沿原端到端执行模型汇总，报告 TTFT、暴露访存占比及流量放大倍数。

若比较多个候选调度，应根据预计执行时间选择，而不是仅最小化字节数；不同调度可能具有不同计算利用率和流水线开销。

## 10. 可直接用于方法说明的简写

DRAM 等效读写量按数据实际跨越 DRAM–SRAM 边界的累计字节数计算，包括输入和权重的读取、输出写回，以及 SRAM 容量约束导致的重复加载和中间结果溢出。对每个数据块，将其大小乘以分块调度下的实际传输次数，再对所有数据块求和；SRAM 内部的数据复用不计入 DRAM 流量。若输入和权重均只读取一次、输出只写回一次，则 GEMM 的读写量为 \(mkb_A+knb_B+mnb_C\)，否则在此基础上增加重复传输的字节数。

## 参考资料与现有代码

- [NVIDIA CUTLASS：Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：分块、数据复用及双缓冲的实现背景。本文的具体流量公式是根据所列调度推导的，不代表所有 CUTLASS 内核。
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：Attention 的 SRAM 容量与 HBM 访问量分析。
- [hpca27/ops.py](hpca27/ops.py)：当前 GEMM 读写元素数及 Roofline 时间计算。
- [hpca27/blocks.py](hpca27/blocks.py)：当前暴露访存计费和 Attention 显式读写量。
