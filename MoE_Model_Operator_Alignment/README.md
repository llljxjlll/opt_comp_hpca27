# DeepSeek V2 236B MoE模型Prefill逐算子计算量对齐

本次40-head MHA等效模型资料见[DS V2 MHA40算子对齐](DS_V2_MHA40_Operator_Alignment.md)，机器可读明细为[对应CSV](moe_operator_compute_b16_ds_mha40.csv)。覆盖B=16、Conversation/Code，单列首层Dense、典型MoE及全模型累计。

以下内容保留原128-head MLA参考，和上述MHA40资料分开，不能混用attention公式。

B=16，覆盖Conversation与Code。采用当前项目的原128-head展开式MLA prefill路径，区分首层dense block与其余59层MoE block；不使用MHA40等效模型或naive排程。

## 1. 统一口径

- Conversation：S=1155，M=B×S=18480，T=S(S+1)/2=667590。Code：S=2048，M=32768，T=2098176。
- GEMM `[m,k] x [k,n]`为2mkn ops，即1 MAC=2 ops；1 GOp=10^9 ops。Attention按逻辑causal下三角计数，不计实际tile填充。
- RMSNorm为6 equivalent ops/element，RoPE为3/rotated scalar，SiLU+multiply为8/active element，scale+softmax为10/valid score。路由与专家归并沿用主trace的equivalent-op预算。
- `GOp/次`是单层一次调用或once调用；累计GOp=GOp/次×repeat。Dense首层repeat=1，MoE层repeat=59；final norm及last-token LM head各执行一次。
- 不计HBM、mesh、embedding lookup流量或独立MoE dispatch；dispatch是纯通信、计算量为0，不放入纯计算明细。无训练、反向和auxiliary loss。

## 2. 算力与计算路径

| 路径 | 每chip | 16-chip Tile | 利用率 | beta | 算子映射 |
|---|---:|---:|---:|---|---|
| 光GEMM | 4575.6 TOPS | 73,209.67 TOPS | 100% | beta_optical=1; beta_optical_moe_ffn=1 | 除Q×K外的所有GEMM，包括router、P×V |
| 电GEMM | 200 TFLOPS | 3,200 TFLOPS | 100% | beta_electrical_gemm=1 | 仅Q×K |
| Vector | 67.5 FP32 TFLOPS | 1,080 TFLOPS | 100% | beta_electrical_nonlinear=1 | RMSNorm、RoPE、softmax/Top-k、SiLU及逐元素/归并 |

仅MoE ×59中的专家gate/up/down使用beta_optical_moe_ffn；首层dense FFN、MLA投影、router和LM head使用常规beta_optical。CSV时间=beta×ops/(peak×utilization)，是compute-only预算，不是端到端latency。

Vector采用H100 FP32峰值代理，不代表exp、rsqrt、reduction或Top-k具有相同真实吞吐；未加入非线性实际访存、SFU限制、启动或跨chip归约时间。权重INT8与KV FP16是项目性能假设，不改变本表数学运算量。

## 3. 模型参数

结构参数对应[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json)。236B为总参数档位、约21B为每token激活参数，参见[DeepSeek-V2论文](https://arxiv.org/abs/2405.04434)。

| 参数 | 值 |
|---|---:|
| Layers / dense首层 / MoE层 | 60 / 1 / 59 |
| d / Query heads | 5120 / 128 |
| Query rank / KV rank | 1536 / 512 |
| QK non-RoPE / RoPE / 合计维度 | 128 / 64 / 192 |
| V head dimension | 128 |
| Q up宽度 / KV down宽度 / KV up宽度 | 24576 / 576 / 32768 |
| O projection输入宽度 | 16384 |
| Dense FFN width / Expert FFN width | 12288 / 1536 |
| Routed专家 / 每token Top-k / Shared专家 | 160 / 6 / 2 |
| 分组数 / 选取group数 | 8 / 3 |
| 每token有效FFN宽度 f_active | (6+2)×1536=12288 |
| Vocabulary | 102400 |

符号：d_qk=192，d_v=128，d_nope=128，d_rope=64，r_q=1536，r_kv=512，f_dense=12288，f_e=1536，E=160，k=6，f_active=12288，V=102400。

路由专家输入为`[M_e,d]`，所有路由专家的token assignment满足ΣM_e=6M；共享专家处理全部M个token，合计宽度2f_e。每个FFN GEMM总工作量=2M×(6+2)×d×f_e，不乘160；f_active仅是工作量等效，不是一张固定dense矩阵。假设无capacity padding、无token dropping。

## 4. 单层与全模型计算量

| Dataset | 范围 | 光GEMM GOp | 电GEMM GOp | Vector等效GOp | 合计GOp |
|---|---|---:|---:|---:|---:|
| Conversation | 首层dense，单层 | 12841.349284 | 525.014139 | 17.498342 | **13383.861765** |
| Conversation | 典型MoE，单层 | 12871.626916 | 525.014139 | 18.663765 | **13415.304820** |
| Conversation | MoE全部59层 | 759425.988035 | 30975.834194 | 1101.162142 | **791502.984371** |
| Conversation | Output once | 16.777216 | 0.000000 | 0.567706 | **17.344922** |
| Conversation | 全模型，含once | 772284.114534 | 31500.848333 | 1119.228190 | **804904.191057** |
| Code | 首层dense，单层 | 23249.194844 | 1650.072748 | 49.754931 | **24949.022523** |
| Code | 典型MoE，单层 | 23302.881935 | 1650.072748 | 51.821412 | **25004.776096** |
| Code | MoE全部59层 | 1374870.034186 | 97354.292134 | 3057.463329 | **1475281.789649** |
| Code | Output once | 16.777216 | 0.000000 | 1.006633 | **17.783849** |
| Code | 全模型，含once | 1398136.006246 | 99004.364882 | 3108.224893 | **1500248.596021** |

全模型累计=1×dense block + 59×MoE block + final RMSNorm + last-token LM head。不能把典型MoE层直接乘60。

## 5. 逐算子明细

### Conversation S=1155

#### Dense block 0，repeat=1

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 1 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 2 | Query down projection | Optical GEMM | `2*M*d*r_q` | 290.665267 | 1 | 290.665267 |
| 3 | Query latent RMSNorm | Electrical nonlinear/vector | `6*M*r_q` | 0.170312 | 1 | 0.170312 |
| 4 | Query up projection | Optical GEMM | `2*M*r_q*H*d_qk` | 1395.193283 | 1 | 1395.193283 |
| 5 | KV down projection | Optical GEMM | `2*M*d*(r_kv+d_rope)` | 108.999475 | 1 | 108.999475 |
| 6 | KV latent RMSNorm | Electrical nonlinear/vector | `6*M*r_kv` | 0.056771 | 1 | 0.056771 |
| 7 | KV up projection | Optical GEMM | `2*M*r_kv*H*(d_nope+d_v)` | 620.085903 | 1 | 620.085903 |
| 8 | Decoupled Q/K RoPE | Electrical nonlinear/vector | `3*M*(H*d_rope+d_rope)` | 0.457713 | 1 | 0.457713 |
| 9 | Q×Kᵀ (192-dim MLA) | Electrical GEMM | `2*B*H*T*d_qk` | 525.014139 | 1 | 525.014139 |
| 10 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 13.672243 | 1 | 13.672243 |
| 11 | Attention probability × V | Optical GEMM | `2*B*H*T*d_v` | 350.009426 | 1 | 350.009426 |
| 12 | Attention output projection | Optical GEMM | `2*M*(H*d_v)*d` | 3100.429517 | 1 | 3100.429517 |
| 13 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 1 | 0.094618 |
| 14 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 15 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_dense` | 2325.322138 | 1 | 2325.322138 |
| 16 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_dense` | 2325.322138 | 1 | 2325.322138 |
| 17 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_dense` | 1.816658 | 1 | 1.816658 |
| 18 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_dense*d` | 2325.322138 | 1 | 2325.322138 |
| 19 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 1 | 0.094618 |

#### MoE block，repeat=59

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 20 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 59 | 33.494630 |
| 21 | Query down projection | Optical GEMM | `2*M*d*r_q` | 290.665267 | 59 | 17149.250765 |
| 22 | Query latent RMSNorm | Electrical nonlinear/vector | `6*M*r_q` | 0.170312 | 59 | 10.048389 |
| 23 | Query up projection | Optical GEMM | `2*M*r_q*H*d_qk` | 1395.193283 | 59 | 82316.403671 |
| 24 | KV down projection | Optical GEMM | `2*M*d*(r_kv+d_rope)` | 108.999475 | 59 | 6430.969037 |
| 25 | KV latent RMSNorm | Electrical nonlinear/vector | `6*M*r_kv` | 0.056771 | 59 | 3.349463 |
| 26 | KV up projection | Optical GEMM | `2*M*r_kv*H*(d_nope+d_v)` | 620.085903 | 59 | 36585.068298 |
| 27 | Decoupled Q/K RoPE | Electrical nonlinear/vector | `3*M*(H*d_rope+d_rope)` | 0.457713 | 59 | 27.005046 |
| 28 | Q×Kᵀ (192-dim MLA) | Electrical GEMM | `2*B*H*T*d_qk` | 525.014139 | 59 | 30975.834194 |
| 29 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 13.672243 | 59 | 806.662349 |
| 30 | Attention probability × V | Optical GEMM | `2*B*H*T*d_v` | 350.009426 | 59 | 20650.556129 |
| 31 | Attention output projection | Optical GEMM | `2*M*(H*d_v)*d` | 3100.429517 | 59 | 182925.341491 |
| 32 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 59 | 5.582438 |
| 33 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 59 | 33.494630 |
| 34 | MoE gate/router linear | Optical GEMM | `2*M*d*E` | 30.277632 | 59 | 1786.380288 |
| 35 | Grouped router softmax + Top-k | Electrical nonlinear/vector | `10*M*E + 4*M*k` | 0.030012 | 59 | 1.770680 |
| 36 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_active` | 2325.322138 | 59 | 137194.006118 |
| 37 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_active` | 2325.322138 | 59 | 137194.006118 |
| 38 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_active` | 1.816658 | 59 | 107.182817 |
| 39 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_active*d` | 2325.322138 | 59 | 137194.006118 |
| 40 | Gate-weight reduce + shared-expert add | Electrical nonlinear/vector | `(2*k-1+1)*M*d = 12*M*d` | 1.135411 | 59 | 66.989261 |
| 41 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.094618 | 59 | 5.582438 |

#### Output once

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 42 | Final RMSNorm | Electrical nonlinear/vector | `6*M*d` | 0.567706 | 1 | 0.567706 |
| 43 | LM head (last token/sequence) | Optical GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

### Code S=2048

#### Dense block 0，repeat=1

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 1 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 2 | Query down projection | Optical GEMM | `2*M*d*r_q` | 515.396076 | 1 | 515.396076 |
| 3 | Query latent RMSNorm | Electrical nonlinear/vector | `6*M*r_q` | 0.301990 | 1 | 0.301990 |
| 4 | Query up projection | Optical GEMM | `2*M*r_q*H*d_qk` | 2473.901162 | 1 | 2473.901162 |
| 5 | KV down projection | Optical GEMM | `2*M*d*(r_kv+d_rope)` | 193.273528 | 1 | 193.273528 |
| 6 | KV latent RMSNorm | Electrical nonlinear/vector | `6*M*r_kv` | 0.100663 | 1 | 0.100663 |
| 7 | KV up projection | Optical GEMM | `2*M*r_kv*H*(d_nope+d_v)` | 1099.511628 | 1 | 1099.511628 |
| 8 | Decoupled Q/K RoPE | Electrical nonlinear/vector | `3*M*(H*d_rope+d_rope)` | 0.811598 | 1 | 0.811598 |
| 9 | Q×Kᵀ (192-dim MLA) | Electrical GEMM | `2*B*H*T*d_qk` | 1650.072748 | 1 | 1650.072748 |
| 10 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 42.970644 | 1 | 42.970644 |
| 11 | Attention probability × V | Optical GEMM | `2*B*H*T*d_v` | 1100.048499 | 1 | 1100.048499 |
| 12 | Attention output projection | Optical GEMM | `2*M*(H*d_v)*d` | 5497.558139 | 1 | 5497.558139 |
| 13 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 1 | 0.167772 |
| 14 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 15 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_dense` | 4123.168604 | 1 | 4123.168604 |
| 16 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_dense` | 4123.168604 | 1 | 4123.168604 |
| 17 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_dense` | 3.221225 | 1 | 3.221225 |
| 18 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_dense*d` | 4123.168604 | 1 | 4123.168604 |
| 19 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 1 | 0.167772 |

#### MoE block，repeat=59

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 20 | Attention RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 59 | 59.391345 |
| 21 | Query down projection | Optical GEMM | `2*M*d*r_q` | 515.396076 | 59 | 30408.368456 |
| 22 | Query latent RMSNorm | Electrical nonlinear/vector | `6*M*r_q` | 0.301990 | 59 | 17.817403 |
| 23 | Query up projection | Optical GEMM | `2*M*r_q*H*d_qk` | 2473.901162 | 59 | 145960.168587 |
| 24 | KV down projection | Optical GEMM | `2*M*d*(r_kv+d_rope)` | 193.273528 | 59 | 11403.138171 |
| 25 | KV latent RMSNorm | Electrical nonlinear/vector | `6*M*r_kv` | 0.100663 | 59 | 5.939134 |
| 26 | KV up projection | Optical GEMM | `2*M*r_kv*H*(d_nope+d_v)` | 1099.511628 | 59 | 64871.186039 |
| 27 | Decoupled Q/K RoPE | Electrical nonlinear/vector | `3*M*(H*d_rope+d_rope)` | 0.811598 | 59 | 47.884272 |
| 28 | Q×Kᵀ (192-dim MLA) | Electrical GEMM | `2*B*H*T*d_qk` | 1650.072748 | 59 | 97354.292134 |
| 29 | Scale + causal softmax | Electrical nonlinear/vector | `10*B*H*T` | 42.970644 | 59 | 2535.268024 |
| 30 | Attention probability × V | Optical GEMM | `2*B*H*T*d_v` | 1100.048499 | 59 | 64902.861423 |
| 31 | Attention output projection | Optical GEMM | `2*M*(H*d_v)*d` | 5497.558139 | 59 | 324355.930194 |
| 32 | Attention residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 59 | 9.898557 |
| 33 | FFN/MoE RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 59 | 59.391345 |
| 34 | MoE gate/router linear | Optical GEMM | `2*M*d*E` | 53.687091 | 59 | 3167.538381 |
| 35 | Grouped router softmax + Top-k | Electrical nonlinear/vector | `10*M*E + 4*M*k` | 0.053215 | 59 | 3.139699 |
| 36 | SwiGLU gate projection(s) | Optical GEMM | `2*M*d*f_active` | 4123.168604 | 59 | 243266.947645 |
| 37 | SwiGLU up projection(s) | Optical GEMM | `2*M*d*f_active` | 4123.168604 | 59 | 243266.947645 |
| 38 | SiLU + element-wise multiply | Electrical nonlinear/vector | `8*M*f_active` | 3.221225 | 59 | 190.052303 |
| 39 | SwiGLU down projection(s) | Optical GEMM | `2*M*f_active*d` | 4123.168604 | 59 | 243266.947645 |
| 40 | Gate-weight reduce + shared-expert add | Electrical nonlinear/vector | `(2*k-1+1)*M*d = 12*M*d` | 2.013266 | 59 | 118.782689 |
| 41 | FFN residual add | Electrical nonlinear/vector | `M*d` | 0.167772 | 59 | 9.898557 |

#### Output once

| # | Operator | 路径 | 计算量公式 | GOp/次 | repeat | 累计GOp |
|---:|---|---|---|---:|---:|---:|
| 42 | Final RMSNorm | Electrical nonlinear/vector | `6*M*d` | 1.006633 | 1 | 1.006633 |
| 43 | LM head (last token/sequence) | Optical GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

## 6. 对齐注意事项

- MLA中H×d_qk=24576、H×d_v=16384，都不等于hidden d=5120。Q×K=2BHT×192，P×V=2BHT×128；前者是后者1.5倍，不能套Dense模型的2BTd。
- Query/KV latent投影、latent RMSNorm和共享RoPE均保留；KV latent cache小，不等于prefill的Query头数减少。
- 每个专家为SwiGLU，包含gate/up/down三个GEMM。首层dense FFN宽度与MoE有效宽度恰好同为12288，所以三项GEMM量相同；MoE另外增加router与归并开销。
- Grouped router预算10ME+4Mk、归并预算12Md为主trace简化计数。官方group-limited routing的具体扫描/比较、YaRN及实现特定指令不逐条展开；非线性数值不是严格FLOPs。
- LM head仅处理B个末token；不计所有M个prompt token的logits。不把辅助路由训练损失或236B完整权重全部视为每token参与计算。
- 本包只提供计算量及compute-only算力口径，不复制naive、overlap、gamma依赖或HBM排程。机器可读明细见`moe_operator_compute_b16.csv`，采用与Dense包相同的基本字段并补充MLA/MoE参数。
