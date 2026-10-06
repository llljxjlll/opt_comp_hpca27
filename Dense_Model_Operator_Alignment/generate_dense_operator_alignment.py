#!/usr/bin/env python3
"""Generate the dense-model B=16 prefill operator-compute alignment package.

This is intentionally self-contained.  Its formulas and operation-counting
conventions match ../generate_prefill_trace.py as of 2026-10-06.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


BATCH = 16
DATASETS = {"Conversation": 1155, "Code": 2048}

PEAK_OPS_S = {
    "Optical GEMM": 73_209.67e12,
    "Electrical GEMM": 3_200e12,
    "Electrical nonlinear/vector": 1_080e12,
}


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    d: int
    heads: int
    ffn: int
    vocab: int
    norm: str


@dataclass(frozen=True)
class Op:
    order: int
    scope: str
    operator: str
    kind: str
    domain: str
    formula: str
    ops: int
    repeat: int
    note: str = ""


MODELS = (
    Model("Llama 2 7B", 32, 4096, 32, 11008, 32000, "RMSNorm"),
    Model("GPT-like 76.1B", 60, 10240, 80, 40960, 51200, "LayerNorm"),
    Model("GPT-3 175B", 96, 12288, 96, 49152, 51200, "LayerNorm"),
)


def causal_pairs(s: int) -> int:
    return s * (s + 1) // 2


def add_op(
    rows: list[Op], scope: str, operator: str, kind: str, domain: str,
    formula: str, ops: int, repeat: int, note: str = ""
) -> None:
    rows.append(Op(len(rows) + 1, scope, operator, kind, domain, formula, ops, repeat, note))


def llama_ops(model: Model, s: int) -> list[Op]:
    m = BATCH * s
    t = causal_pairs(s)
    d, h, f = model.d, model.heads, model.ffn
    rows: list[Op] = []
    add_op(rows, "per_layer", "Attention RMSNorm", "Nonlinear", "Electrical nonlinear/vector", "6*M*d", 6*m*d, model.layers)
    add_op(rows, "per_layer", "Query projection", "GEMM", "Optical GEMM", "2*M*d*d", 2*m*d*d, model.layers)
    add_op(rows, "per_layer", "Key projection", "GEMM", "Optical GEMM", "2*M*d*d", 2*m*d*d, model.layers)
    add_op(rows, "per_layer", "Value projection", "GEMM", "Optical GEMM", "2*M*d*d", 2*m*d*d, model.layers)
    add_op(rows, "per_layer", "Q/K RoPE", "Nonlinear", "Electrical nonlinear/vector", "3*M*(d+d)=6*M*d", 6*m*d, model.layers, "3 equivalent ops per rotated scalar")
    add_op(rows, "per_layer", "QxK^T", "GEMM", "Electrical GEMM", "2*B*H*T*d_h = 2*B*T*d", 2*BATCH*t*d, model.layers, "causal lower triangle")
    add_op(rows, "per_layer", "Scale + causal softmax", "Nonlinear", "Electrical nonlinear/vector", "10*B*H*T", 10*BATCH*h*t, model.layers, "10 equivalent ops per valid score")
    add_op(rows, "per_layer", "Attention probability x V (SxV/PV)", "GEMM", "Optical GEMM", "2*B*H*T*d_h = 2*B*T*d", 2*BATCH*t*d, model.layers, "causal lower triangle")
    add_op(rows, "per_layer", "Attention output projection", "GEMM", "Optical GEMM", "2*M*d*d", 2*m*d*d, model.layers)
    add_op(rows, "per_layer", "Attention residual add", "Elementwise", "Electrical nonlinear/vector", "M*d", m*d, model.layers)
    add_op(rows, "per_layer", "FFN RMSNorm", "Nonlinear", "Electrical nonlinear/vector", "6*M*d", 6*m*d, model.layers)
    add_op(rows, "per_layer", "SwiGLU gate projection", "GEMM", "Optical GEMM", "2*M*d*f", 2*m*d*f, model.layers)
    add_op(rows, "per_layer", "SwiGLU up projection", "GEMM", "Optical GEMM", "2*M*d*f", 2*m*d*f, model.layers)
    add_op(rows, "per_layer", "SiLU + element-wise multiply", "Nonlinear", "Electrical nonlinear/vector", "8*M*f", 8*m*f, model.layers, "8 equivalent ops per element")
    add_op(rows, "per_layer", "SwiGLU down projection", "GEMM", "Optical GEMM", "2*M*f*d", 2*m*f*d, model.layers)
    add_op(rows, "per_layer", "FFN residual add", "Elementwise", "Electrical nonlinear/vector", "M*d", m*d, model.layers)
    add_op(rows, "once", "Final RMSNorm", "Nonlinear", "Electrical nonlinear/vector", "6*M*d", 6*m*d, 1)
    add_op(rows, "once", "LM head (last token/sequence)", "GEMM", "Optical GEMM", "2*B*d*V", 2*BATCH*d*model.vocab, 1, "only the last token of each sequence")
    return rows


def gpt_ops(model: Model, s: int) -> list[Op]:
    m = BATCH * s
    t = causal_pairs(s)
    d, h = model.d, model.heads
    rows: list[Op] = []
    add_op(rows, "once", "Token + position embedding add", "Elementwise", "Electrical nonlinear/vector", "M*d", m*d, 1, "embedding lookup traffic excluded")
    add_op(rows, "per_layer", "Attention LayerNorm", "Nonlinear", "Electrical nonlinear/vector", "8*M*d", 8*m*d, model.layers)
    add_op(rows, "per_layer", "Fused QKV projection", "GEMM", "Optical GEMM", "2*M*d*(3d)=6*M*d^2", 6*m*d*d, model.layers)
    add_op(rows, "per_layer", "QxK^T", "GEMM", "Electrical GEMM", "2*B*H*T*d_h = 2*B*T*d", 2*BATCH*t*d, model.layers, "causal lower triangle")
    add_op(rows, "per_layer", "Scale + causal softmax", "Nonlinear", "Electrical nonlinear/vector", "10*B*H*T", 10*BATCH*h*t, model.layers, "10 equivalent ops per valid score")
    add_op(rows, "per_layer", "Attention probability x V (SxV/PV)", "GEMM", "Optical GEMM", "2*B*H*T*d_h = 2*B*T*d", 2*BATCH*t*d, model.layers, "causal lower triangle")
    add_op(rows, "per_layer", "Attention output projection", "GEMM", "Optical GEMM", "2*M*d*d", 2*m*d*d, model.layers)
    add_op(rows, "per_layer", "Attention residual add", "Elementwise", "Electrical nonlinear/vector", "M*d", m*d, model.layers)
    add_op(rows, "per_layer", "FFN LayerNorm", "Nonlinear", "Electrical nonlinear/vector", "8*M*d", 8*m*d, model.layers)
    add_op(rows, "per_layer", "FFN up projection", "GEMM", "Optical GEMM", "2*M*d*(4d)=8*M*d^2", 8*m*d*d, model.layers)
    add_op(rows, "per_layer", "GELU", "Nonlinear", "Electrical nonlinear/vector", "8*M*(4d)=32*M*d", 32*m*d, model.layers, "8 equivalent ops per element")
    add_op(rows, "per_layer", "FFN down projection", "GEMM", "Optical GEMM", "2*M*(4d)*d=8*M*d^2", 8*m*d*d, model.layers)
    add_op(rows, "per_layer", "FFN residual add", "Elementwise", "Electrical nonlinear/vector", "M*d", m*d, model.layers)
    add_op(rows, "once", "Final LayerNorm", "Nonlinear", "Electrical nonlinear/vector", "8*M*d", 8*m*d, 1)
    add_op(rows, "once", "LM head (last token/sequence)", "GEMM", "Optical GEMM", "2*B*d*V", 2*BATCH*d*model.vocab, 1, "only the last token of each sequence")
    return rows


def model_ops(model: Model, s: int) -> list[Op]:
    return llama_ops(model, s) if model.name == "Llama 2 7B" else gpt_ops(model, s)


def fmt_gop(value: int) -> str:
    return f"{value / 1e9:.6f}"


def write_csv(path: Path) -> None:
    fields = [
        "model", "dataset", "batch", "sequence", "tokens_M", "causal_pairs_T",
        "layers", "hidden_d", "heads_H", "head_dim", "ffn_dim", "vocab",
        "order", "scope", "operator", "kind", "compute_domain", "formula",
        "repeat", "ops_per_invocation", "GOp_per_invocation", "total_ops",
        "total_GOp", "ideal_time_per_invocation_us", "ideal_total_time_us", "note",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for dataset, s in DATASETS.items():
            m, t = BATCH*s, causal_pairs(s)
            for model in MODELS:
                for op in model_ops(model, s):
                    peak = PEAK_OPS_S[op.domain]
                    writer.writerow({
                        "model": model.name,
                        "dataset": dataset,
                        "batch": BATCH,
                        "sequence": s,
                        "tokens_M": m,
                        "causal_pairs_T": t,
                        "layers": model.layers,
                        "hidden_d": model.d,
                        "heads_H": model.heads,
                        "head_dim": model.d // model.heads,
                        "ffn_dim": model.ffn,
                        "vocab": model.vocab,
                        "order": op.order,
                        "scope": op.scope,
                        "operator": op.operator,
                        "kind": op.kind,
                        "compute_domain": op.domain,
                        "formula": op.formula,
                        "repeat": op.repeat,
                        "ops_per_invocation": op.ops,
                        "GOp_per_invocation": fmt_gop(op.ops),
                        "total_ops": op.ops * op.repeat,
                        "total_GOp": fmt_gop(op.ops * op.repeat),
                        "ideal_time_per_invocation_us": f"{op.ops / peak * 1e6:.9f}",
                        "ideal_total_time_us": f"{op.ops * op.repeat / peak * 1e6:.9f}",
                        "note": op.note,
                    })


def write_markdown(path: Path) -> None:
    out = [
        "# Dense模型Prefill逐算子计算量对齐（B=16）",
        "",
        "> 对齐范围：Llama 2 7B、GPT-like 76.1B、GPT-3 175B。Qwen3-30B-A3B与DeepSeek-V2 236B是MoE模型，不包含在本文件。",
        "",
        "## 1. 统一口径",
        "",
        f"- Batch：`B={BATCH}`。Conversation：`S=1155`、`M=B*S=18,480`；Code：`S=2048`、`M=32,768`。",
        "- Causal有效位置数：`T=S*(S+1)/2`；Conversation为667,590，Code为2,098,176。",
        "- GEMM：`[m,k] x [k,n]`计为`2*m*k*n ops`，即1 MAC = 2 ops。",
        "- QxK与probability x V均只计算causal下三角：`2*B*H*T*d_h = 2*B*T*d`。",
        "- LayerNorm按8 equivalent vector ops/element；RMSNorm按6；RoPE按3/rotated scalar；GELU和SiLU+multiply按8/element；scale+causal softmax按10/valid score。",
        "- `GOp/次`：单层算子的一次计算量；`累计GOp`：乘以层数后的全模型累计量。`once`算子只执行一次。",
        "- LM head只计算每个sequence最后一个token，即输入token数为B，不计算所有prompt token的logits。",
        "",
        "## 2. 使用的三类峰值算力",
        "",
        "| 计算路径 | 单chip峰值 | 16-chip Tile峰值 | 利用率 | 当前映射 |",
        "|---|---:|---:|---:|---|",
        "| 光GEMM | 4,575.6 TOPS | **73,209.67 TOPS** | 100% | 除QxK外的GEMM，包括probability x V |",
        "| 电GEMM | 200 TFLOPS | **3,200 TFLOPS** | 100% | QxK |",
        "| 电非线性/vector | 67.5 TFLOPS | **1,080 TFLOPS** | 100% | Norm、RoPE、softmax、激活和逐元素算子 |",
        "",
        "> 注意：非线性计算量是equivalent vector ops，其峰值采用H100 FP32吞吐代理；这不是在声称exp、rsqrt、Top-k等复杂指令都能达到相同真实吞吐。表内计算量不包含HBM、mesh通信或访存量。",
        "",
        "## 3. 模型结构参数",
        "",
        "| 模型 | L | d | H | d_h | FFN f | Vocab | FFN类型 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model in MODELS:
        out.append(f"| {model.name} | {model.layers} | {model.d:,} | {model.heads} | {model.d // model.heads} | {model.ffn:,} | {model.vocab:,} | {'SwiGLU' if model.name == 'Llama 2 7B' else 'GELU MLP'} |")

    out += [
        "",
        "## 4. 单层计算量总览",
        "",
        "| 数据集 | 模型 | 光GEMM/层 (GOp) | 电GEMM/层 (GOp) | 电非线性/层 (GOp) | 单层总计 (GOp) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset, s in DATASETS.items():
        for model in MODELS:
            layer_rows = [op for op in model_ops(model, s) if op.scope == "per_layer"]
            optical = sum(op.ops for op in layer_rows if op.domain == "Optical GEMM")
            electrical = sum(op.ops for op in layer_rows if op.domain == "Electrical GEMM")
            vector = sum(op.ops for op in layer_rows if op.domain == "Electrical nonlinear/vector")
            out.append(f"| {dataset} (S={s}) | {model.name} | {fmt_gop(optical)} | {fmt_gop(electrical)} | {fmt_gop(vector)} | {fmt_gop(optical+electrical+vector)} |")

    out += ["", "## 5. 逐算子计算量", ""]
    for dataset, s in DATASETS.items():
        out += [f"### 5.{1 if dataset == 'Conversation' else 2} {dataset}（S={s}）", ""]
        for model in MODELS:
            out += [f"#### {model.name}", "", "| Scope | 算子 | 路径 | 公式 | GOp/次 | Repeat | 累计GOp |", "|---|---|---|---|---:|---:|---:|"]
            rows = model_ops(model, s)
            for op in rows:
                domain = {"Optical GEMM": "光GEMM", "Electrical GEMM": "电GEMM", "Electrical nonlinear/vector": "电非线性"}[op.domain]
                out.append(f"| {op.scope} | {op.operator} | {domain} | `{op.formula}` | {fmt_gop(op.ops)} | {op.repeat} | {fmt_gop(op.ops*op.repeat)} |")
            layer_rows = [op for op in rows if op.scope == "per_layer"]
            layer_total = sum(op.ops for op in layer_rows)
            optical = sum(op.ops for op in layer_rows if op.domain == "Optical GEMM")
            electrical = sum(op.ops for op in layer_rows if op.domain == "Electrical GEMM")
            vector = sum(op.ops for op in layer_rows if op.domain == "Electrical nonlinear/vector")
            all_total = sum(op.ops * op.repeat for op in rows)
            out += [
                "",
                f"单层合计：**{fmt_gop(layer_total)} GOp**（光GEMM {fmt_gop(optical)}，电GEMM {fmt_gop(electrical)}，电非线性 {fmt_gop(vector)}）；含全部层及once算子的模型累计：**{fmt_gop(all_total)} GOp**。",
                "",
            ]

    out += [
        "## 6. 对齐时最容易混淆的点",
        "",
        "1. 本文`ops`不是MAC数；若对方给MAC，应将本文GEMM数值除以2再比较。",
        "2. Attention使用causal有效下三角。如果实现仍计算完整`S*S`矩阵，QxK、softmax和probability x V会接近本文的2倍。",
        "3. 非线性数值是建模用equivalent ops，不宜直接称为严格FLOPs。",
        "4. GPT的QKV是融合GEMM；Llama在当前trace中拆成Q、K、V三个GEMM，但三者总量与同维度融合QKV相同。",
        "5. 表中的全模型累计包含final norm和last-token LM head，但不包含权重加载、KV写回、通信和embedding lookup流量。",
        "",
        "机器可读明细见`dense_operator_compute_b16.csv`。",
    ]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    write_csv(root / "dense_operator_compute_b16.csv")
    write_markdown(root / "README.md")


if __name__ == "__main__":
    main()
