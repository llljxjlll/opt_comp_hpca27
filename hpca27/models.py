"""Uniform view over model_config.py's dense_model / moe_model.

The workload builders should not care which dataclass a model came from, so
everything they need is normalised into a single `ModelView`: dimensions,
GQA/head geometry, MoE fields, plus parameter and KV-cache accounting used by
the strategy feasibility checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import model_config as mc

# Models in the HPCA'27 prefill sweep.
MODEL_REGISTRY = {
    'Llama2_7B': mc.Llama_7B,
    'Llama2_70B': mc.Llama2_70B,
    'Qwen3_30B_A3B': mc.Qwen3_30B,
    'GPT3_76B': mc.GPT3_76B,
    'GPT3_175B': mc.GPT3_175B,
    'Deepseek_V2_236B': mc.Deepseek_V2_236B,
}


@dataclass(frozen=True)
class ModelView:
    name: str
    hidden: int
    inter: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    ffn_type: str = 'swiglu'
    norm_type: str = 'rmsnorm'
    position_type: str = 'rope'
    qkv_fused: bool = False
    # MoE
    is_moe: bool = False
    moe_inter: int = 0
    routed_experts: int = 0
    shared_experts: int = 0
    topk: int = 0
    dense_layers: int = 0
    moe_operator_graph: str = 'legacy'

    # -- derived geometry --------------------------------------------------
    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def sparse_layers(self) -> int:
        return self.layers - self.dense_layers

    # -- parameter accounting ---------------------------------------------
    @property
    def attn_params_per_layer(self) -> int:
        return (self.hidden * self.q_dim          # q_proj
                + 2 * self.hidden * self.kv_dim   # k_proj, v_proj
                + self.q_dim * self.hidden)       # o_proj

    @property
    def dense_ffn_params_per_layer(self) -> int:
        matrices = 3 if self.ffn_type == 'swiglu' else 2
        return matrices * self.hidden * self.inter

    @property
    def norm_ops_per_element(self) -> int:
        return 6 if self.norm_type == 'rmsnorm' else 8

    @property
    def moe_ffn_params_per_layer(self) -> int:
        experts = self.routed_experts + self.shared_experts
        return experts * 3 * self.hidden * self.moe_inter

    @property
    def total_params(self) -> int:
        p = self.layers * self.attn_params_per_layer
        p += self.dense_layers * self.dense_ffn_params_per_layer
        if self.is_moe:
            p += self.sparse_layers * self.moe_ffn_params_per_layer
        else:
            p += self.sparse_layers * self.dense_ffn_params_per_layer
        p += 2 * self.vocab * self.hidden         # embedding + lm_head
        return p

    def kv_cache_bytes(self, total_tokens: int, dtype_bytes: int = 1) -> int:
        """KV cache for `total_tokens` tokens across all layers, whole model."""
        return 2 * total_tokens * self.layers * self.kv_dim * dtype_bytes

    def describe(self) -> str:
        kind = 'MoE' if self.is_moe else 'dense'
        return (f'{self.name} ({kind}): H={self.hidden} I={self.inter} '
                f'L={self.layers} heads={self.heads}/{self.kv_heads} '
                f'hd={self.head_dim} ffn={self.ffn_type} norm={self.norm_type}'
                + (f' experts={self.routed_experts}+{self.shared_experts} '
                   f'top{self.topk} moe_inter={self.moe_inter}'
                   if self.is_moe else ''))


def _head_dim(model) -> int:
    hd = getattr(model, 'head_dim', 0) or 0
    if hd:
        return hd
    if model.hidden_dim % model.heads:
        raise ValueError(f'{model.model_name}: hidden_dim {model.hidden_dim} not '
                         f'divisible by heads {model.heads}; set head_dim')
    return model.hidden_dim // model.heads


def view(model, name: str | None = None) -> ModelView:
    """Normalise a model_config dataclass into a ModelView."""
    heads = model.heads
    kv_heads = getattr(model, 'kv_heads', 0) or heads
    head_dim = _head_dim(model)
    vocab = getattr(model, 'vocabulary_size', 0) or 32000

    if isinstance(model, mc.moe_model):
        return ModelView(
            name=name or model.model_name,
            hidden=model.hidden_dim, inter=model.inter_dim,
            layers=model.layers, heads=heads, kv_heads=kv_heads,
            head_dim=head_dim, vocab=vocab,
            ffn_type=getattr(model, 'ffn_type', 'swiglu'),
            norm_type=getattr(model, 'norm_type', 'rmsnorm'),
            position_type=getattr(model, 'position_type', 'rope'),
            qkv_fused=getattr(model, 'qkv_fused', False),
            is_moe=True, moe_inter=model.moe_inter_dim,
            routed_experts=model.routed_experts,
            shared_experts=model.shared_experts,
            topk=model.activated_experts,
            dense_layers=model.dense_layers,
            moe_operator_graph=getattr(model, 'moe_operator_graph', 'legacy'))

    return ModelView(
        name=name or model.model_name,
        hidden=model.hidden_dim, inter=model.inter_dim,
        layers=model.layers, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, vocab=vocab,
        ffn_type=getattr(model, 'ffn_type', 'swiglu'),
        norm_type=getattr(model, 'norm_type', 'rmsnorm'),
        position_type=getattr(model, 'position_type', 'rope'),
        qkv_fused=getattr(model, 'qkv_fused', False),
        dense_layers=model.layers)


def get_model(name: str) -> ModelView:
    try:
        return view(MODEL_REGISTRY[name], name)
    except KeyError:
        raise KeyError(f'unknown model {name!r}; '
                       f'known: {sorted(MODEL_REGISTRY)}') from None


def all_models() -> list[str]:
    return list(MODEL_REGISTRY)
