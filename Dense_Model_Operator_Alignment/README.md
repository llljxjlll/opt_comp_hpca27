# Dense模型Prefill逐算子计算量对齐（B=16）

> 对齐范围：Llama 2 7B、GPT-like 76.1B、GPT-3 175B。Qwen3-30B-A3B与DeepSeek-V2 236B是MoE模型，不包含在本文件。

## 1. 统一口径

- Batch：`B=16`。Conversation：`S=1155`、`M=B*S=18,480`；Code：`S=2048`、`M=32,768`。
- Causal有效位置数：`T=S*(S+1)/2`；Conversation为667,590，Code为2,098,176。
- GEMM：`[m,k] x [k,n]`计为`2*m*k*n ops`，即1 MAC = 2 ops。
- QxK与probability x V均只计算causal下三角：`2*B*H*T*d_h = 2*B*T*d`。
- LayerNorm按8 equivalent vector ops/element；RMSNorm按6；RoPE按3/rotated scalar；GELU和SiLU+multiply按8/element；scale+causal softmax按10/valid score。
- `GOp/次`：单层算子的一次计算量；`累计GOp`：乘以层数后的全模型累计量。`once`算子只执行一次。
- LM head只计算每个sequence最后一个token，即输入token数为B，不计算所有prompt token的logits。

## 2. 使用的三类峰值算力

| 计算路径 | 单chip峰值 | 16-chip Tile峰值 | 利用率 | 当前映射 |
|---|---:|---:|---:|---|
| 光GEMM | 4,575.6 TOPS | **73,209.67 TOPS** | 100% | 除QxK外的GEMM，包括probability x V |
| 电GEMM | 200 TFLOPS | **3,200 TFLOPS** | 100% | QxK |
| 电非线性/vector | 67.5 TFLOPS | **1,080 TFLOPS** | 100% | Norm、RoPE、softmax、激活和逐元素算子 |

> 注意：非线性计算量是equivalent vector ops，其峰值采用H100 FP32吞吐代理；这不是在声称exp、rsqrt、Top-k等复杂指令都能达到相同真实吞吐。表内计算量不包含HBM、mesh通信或访存量。

## 3. 模型结构参数

| 模型 | L | d | H | d_h | FFN f | Vocab | FFN类型 |
|---|---:|---:|---:|---:|---:|---:|---|
| Llama 2 7B | 32 | 4,096 | 32 | 128 | 11,008 | 32,000 | SwiGLU |
| GPT-like 76.1B | 60 | 10,240 | 80 | 128 | 40,960 | 51,200 | GELU MLP |
| GPT-3 175B | 96 | 12,288 | 96 | 128 | 49,152 | 51,200 | GELU MLP |

## 4. 单层计算量总览

| 数据集 | 模型 | 光GEMM/层 (GOp) | 电GEMM/层 (GOp) | 电非线性/层 (GOp) | 单层总计 (GOp) |
|---|---|---:|---:|---:|---:|
| Conversation (S=1155) | Llama 2 7B | 7567.288566 | 87.502356 | 6.559365 | 7661.350287 |
| Conversation (S=1155) | GPT-like 76.1B | 46725.198643 | 218.755891 | 18.006912 | 46961.961446 |
| Conversation (S=1155) | GPT-3 175B | 67231.784632 | 262.507069 | 21.608294 | 67515.899996 |
| Code (S=2048) | Llama 2 7B | 13537.871135 | 275.012125 | 16.312697 | 13829.195956 |
| Code (S=2048) | GPT-like 76.1B | 83150.902395 | 687.530312 | 43.633869 | 83882.066575 |
| Code (S=2048) | GPT-3 175B | 119572.292174 | 825.036374 | 52.360643 | 120449.689190 |

## 5. 逐算子计算量

### 5.1 Conversation（S=1155）

#### Llama 2 7B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| per_layer | Attention RMSNorm | 电非线性 | `6*M*d` | 0.454164 | 32 | 14.533263 |
| per_layer | Query projection | 光GEMM | `2*M*d*d` | 620.085903 | 32 | 19842.748908 |
| per_layer | Key projection | 光GEMM | `2*M*d*d` | 620.085903 | 32 | 19842.748908 |
| per_layer | Value projection | 光GEMM | `2*M*d*d` | 620.085903 | 32 | 19842.748908 |
| per_layer | Q/K RoPE | 电非线性 | `3*M*(d+d)=6*M*d` | 0.454164 | 32 | 14.533263 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 87.502356 | 32 | 2800.075407 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 3.418061 | 32 | 109.377946 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 87.502356 | 32 | 2800.075407 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 620.085903 | 32 | 19842.748908 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.075694 | 32 | 2.422211 |
| per_layer | FFN RMSNorm | 电非线性 | `6*M*d` | 0.454164 | 32 | 14.533263 |
| per_layer | SwiGLU gate projection | 光GEMM | `2*M*d*f` | 1666.480865 | 32 | 53327.387689 |
| per_layer | SwiGLU up projection | 光GEMM | `2*M*d*f` | 1666.480865 | 32 | 53327.387689 |
| per_layer | SiLU + element-wise multiply | 电非线性 | `8*M*f` | 1.627423 | 32 | 52.077527 |
| per_layer | SwiGLU down projection | 光GEMM | `2*M*f*d` | 1666.480865 | 32 | 53327.387689 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.075694 | 32 | 2.422211 |
| once | Final RMSNorm | 电非线性 | `6*M*d` | 0.454164 | 1 | 0.454164 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 4.194304 | 1 | 4.194304 |

单层合计：**7661.350287 GOp**（光GEMM 7567.288566，电GEMM 87.502356，电非线性 6.559365）；含全部层及once算子的模型累计：**245167.857664 GOp**。

#### GPT-like 76.1B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| once | Token + position embedding add | 电非线性 | `M*d` | 0.189235 | 1 | 0.189235 |
| per_layer | Attention LayerNorm | 电非线性 | `8*M*d` | 1.513882 | 60 | 90.832896 |
| per_layer | Fused QKV projection | 光GEMM | `2*M*d*(3d)=6*M*d^2` | 11626.610688 | 60 | 697596.641280 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 218.755891 | 60 | 13125.353472 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 8.545152 | 60 | 512.709120 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 218.755891 | 60 | 13125.353472 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 3875.536896 | 60 | 232532.213760 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.189235 | 60 | 11.354112 |
| per_layer | FFN LayerNorm | 电非线性 | `8*M*d` | 1.513882 | 60 | 90.832896 |
| per_layer | FFN up projection | 光GEMM | `2*M*d*(4d)=8*M*d^2` | 15502.147584 | 60 | 930128.855040 |
| per_layer | GELU | 电非线性 | `8*M*(4d)=32*M*d` | 6.055526 | 60 | 363.331584 |
| per_layer | FFN down projection | 光GEMM | `2*M*(4d)*d=8*M*d^2` | 15502.147584 | 60 | 930128.855040 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.189235 | 60 | 11.354112 |
| once | Final LayerNorm | 电非线性 | `8*M*d` | 1.513882 | 1 | 1.513882 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

单层合计：**46961.961446 GOp**（光GEMM 46725.198643，电GEMM 218.755891，电非线性 18.006912）；含全部层及once算子的模型累计：**2817736.167117 GOp**。

#### GPT-3 175B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| once | Token + position embedding add | 电非线性 | `M*d` | 0.227082 | 1 | 0.227082 |
| per_layer | Attention LayerNorm | 电非线性 | `8*M*d` | 1.816658 | 96 | 174.399160 |
| per_layer | Fused QKV projection | 光GEMM | `2*M*d*(3d)=6*M*d^2` | 16742.319391 | 96 | 1607262.661509 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 262.507069 | 96 | 25200.678666 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 10.254182 | 96 | 984.401510 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 262.507069 | 96 | 25200.678666 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 5580.773130 | 96 | 535754.220503 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.227082 | 96 | 21.799895 |
| per_layer | FFN LayerNorm | 电非线性 | `8*M*d` | 1.816658 | 96 | 174.399160 |
| per_layer | FFN up projection | 光GEMM | `2*M*d*(4d)=8*M*d^2` | 22323.092521 | 96 | 2143016.882012 |
| per_layer | GELU | 电非线性 | `8*M*(4d)=32*M*d` | 7.266632 | 96 | 697.596641 |
| per_layer | FFN down projection | 光GEMM | `2*M*(4d)*d=8*M*d^2` | 22323.092521 | 96 | 2143016.882012 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.227082 | 96 | 21.799895 |
| once | Final LayerNorm | 电非线性 | `8*M*d` | 1.816658 | 1 | 1.816658 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 20.132659 | 1 | 20.132659 |

单层合计：**67515.899996 GOp**（光GEMM 67231.784632，电GEMM 262.507069，电非线性 21.608294）；含全部层及once算子的模型累计：**6481548.576031 GOp**。

### 5.2 Code（S=2048）

#### Llama 2 7B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| per_layer | Attention RMSNorm | 电非线性 | `6*M*d` | 0.805306 | 32 | 25.769804 |
| per_layer | Query projection | 光GEMM | `2*M*d*d` | 1099.511628 | 32 | 35184.372089 |
| per_layer | Key projection | 光GEMM | `2*M*d*d` | 1099.511628 | 32 | 35184.372089 |
| per_layer | Value projection | 光GEMM | `2*M*d*d` | 1099.511628 | 32 | 35184.372089 |
| per_layer | Q/K RoPE | 电非线性 | `3*M*(d+d)=6*M*d` | 0.805306 | 32 | 25.769804 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 275.012125 | 32 | 8800.387990 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 10.742661 | 32 | 343.765156 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 275.012125 | 32 | 8800.387990 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 1099.511628 | 32 | 35184.372089 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.134218 | 32 | 4.294967 |
| per_layer | FFN RMSNorm | 电非线性 | `6*M*d` | 0.805306 | 32 | 25.769804 |
| per_layer | SwiGLU gate projection | 光GEMM | `2*M*d*f` | 2954.937500 | 32 | 94557.999989 |
| per_layer | SwiGLU up projection | 光GEMM | `2*M*d*f` | 2954.937500 | 32 | 94557.999989 |
| per_layer | SiLU + element-wise multiply | 电非线性 | `8*M*f` | 2.885681 | 32 | 92.341797 |
| per_layer | SwiGLU down projection | 光GEMM | `2*M*f*d` | 2954.937500 | 32 | 94557.999989 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.134218 | 32 | 4.294967 |
| once | Final RMSNorm | 电非线性 | `6*M*d` | 0.805306 | 1 | 0.805306 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 4.194304 | 1 | 4.194304 |

单层合计：**13829.195956 GOp**（光GEMM 13537.871135，电GEMM 275.012125，电非线性 16.312697）；含全部层及once算子的模型累计：**442539.270210 GOp**。

#### GPT-like 76.1B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| once | Token + position embedding add | 电非线性 | `M*d` | 0.335544 | 1 | 0.335544 |
| per_layer | Attention LayerNorm | 电非线性 | `8*M*d` | 2.684355 | 60 | 161.061274 |
| per_layer | Fused QKV projection | 光GEMM | `2*M*d*(3d)=6*M*d^2` | 20615.843021 | 60 | 1236950.581248 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 687.530312 | 60 | 41251.818701 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 26.856653 | 60 | 1611.399168 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 687.530312 | 60 | 41251.818701 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 6871.947674 | 60 | 412316.860416 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.335544 | 60 | 20.132659 |
| per_layer | FFN LayerNorm | 电非线性 | `8*M*d` | 2.684355 | 60 | 161.061274 |
| per_layer | FFN up projection | 光GEMM | `2*M*d*(4d)=8*M*d^2` | 27487.790694 | 60 | 1649267.441664 |
| per_layer | GELU | 电非线性 | `8*M*(4d)=32*M*d` | 10.737418 | 60 | 644.245094 |
| per_layer | FFN down projection | 光GEMM | `2*M*(4d)*d=8*M*d^2` | 27487.790694 | 60 | 1649267.441664 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.335544 | 60 | 20.132659 |
| once | Final LayerNorm | 电非线性 | `8*M*d` | 2.684355 | 1 | 2.684355 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 16.777216 | 1 | 16.777216 |

单层合计：**83882.066575 GOp**（光GEMM 83150.902395，电GEMM 687.530312，电非线性 43.633869）；含全部层及once算子的模型累计：**5032943.791636 GOp**。

#### GPT-3 175B

| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |
|---|---|---|---|---:|---:|---:|
| once | Token + position embedding add | 电非线性 | `M*d` | 0.402653 | 1 | 0.402653 |
| per_layer | Attention LayerNorm | 电非线性 | `8*M*d` | 3.221225 | 96 | 309.237645 |
| per_layer | Fused QKV projection | 光GEMM | `2*M*d*(3d)=6*M*d^2` | 29686.813950 | 96 | 2849934.139195 |
| per_layer | QxK^T | 电GEMM | `2*B*H*T*d_h = 2*B*T*d` | 825.036374 | 96 | 79203.491906 |
| per_layer | Scale + causal softmax | 电非线性 | `10*B*H*T` | 32.227983 | 96 | 3093.886403 |
| per_layer | Attention probability x V (SxV/PV) | 光GEMM | `2*B*H*T*d_h = 2*B*T*d` | 825.036374 | 96 | 79203.491906 |
| per_layer | Attention output projection | 光GEMM | `2*M*d*d` | 9895.604650 | 96 | 949978.046398 |
| per_layer | Attention residual add | 电非线性 | `M*d` | 0.402653 | 96 | 38.654706 |
| per_layer | FFN LayerNorm | 电非线性 | `8*M*d` | 3.221225 | 96 | 309.237645 |
| per_layer | FFN up projection | 光GEMM | `2*M*d*(4d)=8*M*d^2` | 39582.418600 | 96 | 3799912.185594 |
| per_layer | GELU | 电非线性 | `8*M*(4d)=32*M*d` | 12.884902 | 96 | 1236.950581 |
| per_layer | FFN down projection | 光GEMM | `2*M*(4d)*d=8*M*d^2` | 39582.418600 | 96 | 3799912.185594 |
| per_layer | FFN residual add | 电非线性 | `M*d` | 0.402653 | 96 | 38.654706 |
| once | Final LayerNorm | 电非线性 | `8*M*d` | 3.221225 | 1 | 3.221225 |
| once | LM head (last token/sequence) | 光GEMM | `2*B*d*V` | 20.132659 | 1 | 20.132659 |

单层合计：**120449.689190 GOp**（光GEMM 119572.292174，电GEMM 825.036374，电非线性 52.360643）；含全部层及once算子的模型累计：**11563193.918816 GOp**。

## 6. 对齐时最容易混淆的点

1. 本文`ops`不是MAC数；若对方给MAC，应将本文GEMM数值除以2再比较。
2. Attention使用causal有效下三角。如果实现仍计算完整`S*S`矩阵，QxK、softmax和probability x V会接近本文的2倍。
3. 非线性数值是建模用equivalent ops，不宜直接称为严格FLOPs。
4. GPT的QKV是融合GEMM；Llama在当前trace中拆成Q、K、V三个GEMM，但三者总量与同维度融合QKV相同。
5. 表中的全模型累计包含final norm和last-token LM head，但不包含权重加载、KV写回、通信和embedding lookup流量。

机器可读明细见`dense_operator_compute_b16.csv`。
