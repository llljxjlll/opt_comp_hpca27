# DeepSeek V2 236B MHA-40等效模型Prefill逐算子对齐

B=16，Conversation和Code；单列首层Dense block、典型MoE block及全模型累计。采用项目定义的40-head标准MHA替代原MLA，FFN/MoE保持一致；这是性能分析替代配置，不是官方模型，也不宣称输出或精度数学等价。

## 1. 统一口径

- Conversation：S=1155，M=BS=18480，T=S(S+1)/2=667590；Code：S=2048，M=32768，T=2098176。
- GEMM `[m,k] x [k,n]`计为2mkn ops，即1 MAC=2 ops，1 GOp=10^9 ops。
- Q×K及P×V按逻辑causal下三角计数：2BHTd_h=2BTd；不计实际tile填充。两者使用同一128维head，逻辑计算量相同。
- RMSNorm按6 equivalent vector ops/element；RoPE按3/rotated scalar；SiLU+multiply按8/active element；scale+softmax按10/valid score。
- Dense首层repeat=1，MoE层repeat=59；final RMSNorm和last-token LM head各once。全模型不是典型MoE层×60。
- 纯计算统计不包含HBM、mesh、embedding lookup、训练/反向或auxiliary loss。独立MoE dispatch为纯通信，计算量0，不列入计算CSV。

## 2. 光GEMM、电GEMM与Vector算力

| 路径 | 每chip峰值 | 16-chip Tile峰值 | 利用率 | 当前beta | 映射 |
|---|---:|---:|---:|---|---|
| 光GEMM | 4575.6 TOPS | 73,209.67 TOPS | 100% | beta_optical=1；beta_optical_moe_ffn=1 | 除Q×K外的GEMM，包含router和P×V |
| 电GEMM | 200 TFLOPS | 3,200 TFLOPS | 100% | beta_electrical_gemm=1 | Q×K |
| Vector | 67.5 FP32 TFLOPS | 1,080 TFLOPS | 100% | beta_electrical_nonlinear=1 | Norm、RoPE、softmax/Top-k、SiLU及逐元素/归并 |

首层Dense FFN、attention、router及LM head用常规beta_optical；仅59个MoE层的专家gate/up/down（含shared）用beta_optical_moe_ffn。采用基础对齐配置，不套用naive的1/0.8、1/0.72或gamma依赖。
CSV计算时间=beta×ops/(peak×utilization)，只用于compute-only预算。Vector是H100 FP32峰值代理；equivalent ops不等于真实exp/rsqrt/Top-k吞吐或完整FlashAttention指令数，未加入访存、SFU、同步和跨chip归约时间。

## 3. 模型结构与激活专家口径

| 参数 | MHA-40分析配置 |
|---|---:|
| Transformer层数 / Dense首层 / MoE层 | 60 / 1 / 59 |
| hidden d / query及KV heads / head_dim | 5120 / 40 / 128 |
| QKV输出宽度 / O输入宽度 | 15360 / 5120 |
| QK / V head dimension | 128 / 128 |
| RoPE | Q/K完整128维，项目替代模型假设 |
| Dense FFN / expert FFN width | 12288 / 1536 |
| Routed候选专家E / top-k / shared专家 | 160 / 6 / 2 |
| Routed group数 / 保留group数 | 8 / 3 |
| 有效FFN宽度f_active | (6+2)×1536=12288 |
| Vocabulary | 102400 |

不含MLA的Query/KV down/up投影、latent RMSNorm或共享64维RoPE路径。母模型236B标签保留，但替换attention后不保证仍有精确236B参数。

路由专家token assignment满足ΣM_e=kM=6M，共享分支处理全部M个token，合计宽度2f_e。每个MoE FFN GEMM的计算量为2M(k+2)df_e=2Mdf_active，而不是2M×160df_e。f_active是总工作量等效，不是一张固定通用dense专家矩阵。假设无capacity padding、无token dropping。

shared分支可视为合并宽度3072的FFN，输出已归并；routed六路每hidden scalar需要6次乘、5次加，再加一次shared输出，当前归并预算为12Md。

## 4. 单层与全模型计算量

| Dataset | 范围 | 光GEMM GOp | 电GEMM GOp | Vector等效GOp | 合计GOp |
|---|---|---:|---:|---:|---:|
| Conversation | Dense首层，单层 | 10960.881254 | 109.377946 | 7.981586 | **11078.240786** |
| Conversation | 典型MoE，单层 | 10991.158886 | 109.377946 | 9.147009 | **11109.683841** |
| Conversation | MoE全部59层 | 648478.374298 | 6453.298790 | 539.673510 | **655471.346598** |
| Conversation | Output once | 16.777216 | 0.000000 | 0.567706 | **17.344922** |
| Conversation | 全模型，含once | 659456.032768 | 6562.676736 | 548.222801 | **666566.932305** |
| Code | Dense首层，单层 | 19585.218642 | 343.765156 | 20.004995 | **19948.988793** |
| Code | 典型MoE，单层 | 19638.905733 | 343.765156 | 22.071476 | **20004.742365** |
| Code | MoE全部59层 | 1158695.438254 | 20282.144195 | 1302.217097 | **1180279.799546** |
| Code | Output once | 16.777216 | 0.000000 | 1.006633 | **17.783849** |
| Code | 全模型，含once | 1178297.434112 | 20625.909350 | 1323.228725 | **1200246.572188** |

全模型累计=1×Dense首层+59×MoE层+final RMSNorm+last-token LM head。单层三类算力GOp相加是混合运算预算，不称为严格同精度FLOPs。

## 5. 逐算子明细

### Conversation S=1155

#### Dense首层，repeat=1

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 1 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 2 | Fused QKV projection (MHA-40) | Optical GEMM | `2*M*d*(3*d) = 6*M*d^2` | 2906.652672 | 1 | 2906.652672 |
| 3 | Q/K RoPE (MHA-40) | Electrical nonlinear/vector | `3*M*(d+d) = 6*M*d` | 0.567706 | 1 | 0.567706 |
| 4 | Q×Kᵀ (40-head MHA) | Electrical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 109.377946 | 1 | 109.377946 |
| 5 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 4.272576 | 1 | 4.272576 |
| 6 | Attention probability × V | Optical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 109.377946 | 1 | 109.377946 |
| 7 | Attention output projection | Optical GEMM | `2*M*d*d` | 968.884224 | 1 | 968.884224 |
| 8 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 1 | 0.094618 |
| 9 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 10 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_dense` | 2325.322138 | 1 | 2325.322138 |
| 11 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_dense` | 2325.322138 | 1 | 2325.322138 |
| 12 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_dense` | 1.816658 | 1 | 1.816658 |
| 13 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_dense*d` | 2325.322138 | 1 | 2325.322138 |
| 14 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 1 | 0.094618 |

#### MoE层，repeat=59

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 15 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 59 | 33.494630 |
| 16 | Fused QKV projection (MHA-40) | Optical GEMM | `2*M*d*(3*d) = 6*M*d^2` | 2906.652672 | 59 | 171492.507648 |
| 17 | Q/K RoPE (MHA-40) | Electrical nonlinear/vector | `3*M*(d+d) = 6*M*d` | 0.567706 | 59 | 33.494630 |
| 18 | Q×Kᵀ (40-head MHA) | Electrical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 109.377946 | 59 | 6453.298790 |
| 19 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 4.272576 | 59 | 252.081984 |
| 20 | Attention probability × V | Optical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 109.377946 | 59 | 6453.298790 |
| 21 | Attention output projection | Optical GEMM | `2*M*d*d` | 968.884224 | 59 | 57164.169216 |
| 22 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 59 | 5.582438 |
| 23 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 59 | 33.494630 |
| 24 | MoE gate/router linear | Optical GEMM | `2*M*d*E` | 30.277632 | 59 | 1786.380288 |
| 25 | Grouped router softmax + Top-k | Electrical nonlinear/vector | `10*M*E + 4*M*k` | 0.030012 | 59 | 1.770680 |
| 26 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_active` | 2325.322138 | 59 | 137194.006118 |
| 27 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_active` | 2325.322138 | 59 | 137194.006118 |
| 28 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_active` | 1.816658 | 59 | 107.182817 |
| 29 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_active*d` | 2325.322138 | 59 | 137194.006118 |
| 30 | Gate-weight reduce + shared-expert add | Electrical nonlinear/vector | `(2*k-1+1)*M*d = 12*M*d` | 1.135411 | 59 | 66.989261 |
| 31 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 59 | 5.582438 |

#### Output once

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 32 | Final RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 33 | LM head (last token/sequence) | Optical GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

### Code S=2048

#### Dense首层，repeat=1

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 1 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 2 | Fused QKV projection (MHA-40) | Optical GEMM | `2*M*d*(3*d) = 6*M*d^2` | 5153.960755 | 1 | 5153.960755 |
| 3 | Q/K RoPE (MHA-40) | Electrical nonlinear/vector | `3*M*(d+d) = 6*M*d` | 1.006633 | 1 | 1.006633 |
| 4 | Q×Kᵀ (40-head MHA) | Electrical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 343.765156 | 1 | 343.765156 |
| 5 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 13.428326 | 1 | 13.428326 |
| 6 | Attention probability × V | Optical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 343.765156 | 1 | 343.765156 |
| 7 | Attention output projection | Optical GEMM | `2*M*d*d` | 1717.986918 | 1 | 1717.986918 |
| 8 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 1 | 0.167772 |
| 9 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 10 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_dense` | 4123.168604 | 1 | 4123.168604 |
| 11 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_dense` | 4123.168604 | 1 | 4123.168604 |
| 12 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_dense` | 3.221225 | 1 | 3.221225 |
| 13 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_dense*d` | 4123.168604 | 1 | 4123.168604 |
| 14 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 1 | 0.167772 |

#### MoE层，repeat=59

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 15 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 59 | 59.391345 |
| 16 | Fused QKV projection (MHA-40) | Optical GEMM | `2*M*d*(3*d) = 6*M*d^2` | 5153.960755 | 59 | 304083.684557 |
| 17 | Q/K RoPE (MHA-40) | Electrical nonlinear/vector | `3*M*(d+d) = 6*M*d` | 1.006633 | 59 | 59.391345 |
| 18 | Q×Kᵀ (40-head MHA) | Electrical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 343.765156 | 59 | 20282.144195 |
| 19 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 13.428326 | 59 | 792.271258 |
| 20 | Attention probability × V | Optical GEMM | `2*B*H*T*d_h = 2*B*T*d` | 343.765156 | 59 | 20282.144195 |
| 21 | Attention output projection | Optical GEMM | `2*M*d*d` | 1717.986918 | 59 | 101361.228186 |
| 22 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 59 | 9.898557 |
| 23 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 59 | 59.391345 |
| 24 | MoE gate/router linear | Optical GEMM | `2*M*d*E` | 53.687091 | 59 | 3167.538381 |
| 25 | Grouped router softmax + Top-k | Electrical nonlinear/vector | `10*M*E + 4*M*k` | 0.053215 | 59 | 3.139699 |
| 26 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_active` | 4123.168604 | 59 | 243266.947645 |
| 27 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_active` | 4123.168604 | 59 | 243266.947645 |
| 28 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_active` | 3.221225 | 59 | 190.052303 |
| 29 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_active*d` | 4123.168604 | 59 | 243266.947645 |
| 30 | Gate-weight reduce + shared-expert add | Electrical nonlinear/vector | `(2*k-1+1)*M*d = 12*M*d` | 2.013266 | 59 | 118.782689 |
| 31 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 59 | 9.898557 |

#### Output once

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 32 | Final RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 33 | LM head (last token/sequence) | Optical GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

## 6. 对齐注意事项

- MHA40的H×d_h=d=5120，Q×K与P×V都为2BTd。不能混入原128-head MLA的192维QK或16384维O输入。
- 首层Dense FFN宽度与MoE有效宽度恰好均为12288，三个FFN GEMM量相同；MoE额外增加router及归并。Router的2MdE确实依赖全部160个候选；专家FFN只按每token激活的6+2计数。
- Grouped router的10ME+4Mk是当前主trace预算，group selection/Top-k具体比较、扫描和掩码成本没有逐指令展开。非线性预算不是精确GPU运行时间。
- LM head只处理B个末token，不是BS个prompt token；数学GEMM ops需除2才是MAC。不要用236B完整权重参数乘所有tokens来代替激活计算量。
- 主项目中HBM权重读仍统计完整专家池，和本包的激活计算口径不同。权重INT8、KV FP16不会直接改变本表逻辑ops。
- 对齐依据为项目MHA40参数基线及主trace，未修改其计算量、通信或排程。本包不复制naive、overlap、8-block/4-sub或gamma时序。

机器可读明细：`moe_operator_compute_b16_ds_mha40.csv`。参数来源：`../LLM_Prefill_Model_Parameter_Baseline.md`；逐项对照：`../Prefill_Compute_Trace_B16_DS_MHA40.csv`。
