from enum import Enum
from dataclasses import dataclass, field


class ATT_TYPE(Enum):
    MHA = 'MHA'
    MLA = 'MLA'

class MLP_TYPE(Enum):
    Dense = 'Dense'
    Sparse = 'Sparse'
    Dense_Sparse = 'Dense_Sparse'

# Templates

@dataclass()
class moe_model:
    model_name: str = None
    att_type:ATT_TYPE = None
    mlp_type:MLP_TYPE = None

    hidden_dim: int = 0
    inter_dim: int = 0
    moe_inter_dim: int = 0

    heads: int = 0
    kv_heads: int = 0
    # 0 means "hidden_dim // heads"
    head_dim: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0

    batch_size: int = 0
    sequence_length: int = 0
    vocabulary_size: int = 0

    routed_experts: int = 0
    shared_experts: int = 0
    activated_experts: int = 0
    experts_per_group: int = 0

    layers: int = 0
    dense_layers: int = 0
    sparse_layers: int = 0

    # Logical architecture used by the prefill operator graph.  These mirror
    # the dense-model fields so an MoE model can select fused projections and
    # the aligned norm/position/FFN operator families explicitly.
    ffn_type: str = 'swiglu'
    norm_type: str = 'rmsnorm'
    position_type: str = 'rope'
    qkv_fused: bool = False
    moe_operator_graph: str = 'legacy'

@dataclass()
class vision_model:
    """Vision-Language Model: ViT encoder + visual projector + LLM decoder."""
    model_name: str = None

    # ── Vision Encoder (ViT) ────────────────────────────────────────────────
    image_size: int = 0        # input resolution in pixels (square assumed)
    patch_size: int = 0        # patch size in pixels (square)
    num_images: int = 1        # images per sample
    vit_hidden_dim: int = 0    # ViT hidden dimension
    vit_inter_dim: int = 0     # ViT FFN intermediate dimension
    vit_heads: int = 0         # ViT number of attention heads
    vit_layers: int = 0        # ViT number of transformer layers
    # Spatial downsampling applied after ViT (e.g. 2 → 2×2 pool → ÷4 tokens).
    # Set to 1 if no compression (all patches passed to LLM).
    token_compression: int = 1

    # ── Visual Projector (ViT hidden → LLM hidden) ─────────────────────────
    proj_layers: int = 1       # 1 = single linear; 2 = two-layer MLP

    # ── LLM Decoder ────────────────────────────────────────────────────────
    hidden_dim: int = 0
    inter_dim: int = 0
    layers: int = 0
    heads: int = 0

    # ── Workload ────────────────────────────────────────────────────────────
    batch_size: int = 1
    text_seq_len: int = 256    # number of text prompt tokens


@dataclass()
class dense_model:
    model_name: str = None

    batch_size: int = 0
    sequence_length: int = 0
    vocabulary_size: int = 0
    hidden_dim: int = 0
    inter_dim: int = 0
    layers: int = 0
    heads: int = 0
    # GQA / MQA: number of key-value heads. 0 means "same as heads" (plain MHA).
    kv_heads: int = 0
    # 0 means "hidden_dim // heads"; set explicitly when the model's q/k/v
    # projections are not square with respect to hidden_dim.
    head_dim: int = 0
    # Logical architecture used by the prefill operator graph.  Defaults match
    # the Llama-family dense models; GPT-like models override these fields.
    ffn_type: str = 'swiglu'          # swiglu | gelu
    norm_type: str = 'rmsnorm'        # rmsnorm | layernorm
    position_type: str = 'rope'       # rope | learned
    qkv_fused: bool = False

# Specific models configurations

Qwen3_235B = moe_model(
    model_name='Qwen3_235B',
    att_type=ATT_TYPE.MHA,
    mlp_type=MLP_TYPE.Sparse,
    hidden_dim=4096,
    inter_dim=12288,
    moe_inter_dim=1536,
    heads=64,
    kv_heads=4,
    vocabulary_size = 152064,
    routed_experts=128,
    shared_experts=0,
    activated_experts=8,
    layers=96,
    dense_layers=0,
    experts_per_group=1,
    #batch_size=32,
    batch_size=15360,
    sequence_length=4096
)

Deepseek_V3_671B = moe_model(
    model_name='Deepseek_V3_671B',
    att_type=ATT_TYPE.MLA,
    mlp_type=MLP_TYPE.Dense_Sparse,
    hidden_dim=7168,
    inter_dim=18432,
    moe_inter_dim=2048,
    heads=128,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    vocabulary_size=129280,
    routed_experts=256,
    shared_experts=1,
    activated_experts=8,
    layers=61,
    dense_layers=3,
    experts_per_group=1,
    # batch_size=32,
    batch_size=15360,
    sequence_length=4096
)

# Qwen3-30B-A3B: 30.5B total / 3.3B activated. All 48 layers are MoE.
# Note head_dim=128 with hidden_dim=2048, so q_proj is 2048 -> 32*128 = 4096
# (not square) and k/v_proj are 2048 -> 4*128 = 512.
Qwen3_30B = moe_model(
    model_name='Qwen3_30B',
    att_type=ATT_TYPE.MHA,
    mlp_type=MLP_TYPE.Sparse,
    hidden_dim=2048,
    inter_dim=6144,
    moe_inter_dim=768,
    heads=32,
    kv_heads=4,
    head_dim=128,
    vocabulary_size=151936,
    routed_experts=128,
    shared_experts=0,
    activated_experts=8,
    layers=48,
    dense_layers=0,
    experts_per_group=1,
    batch_size=32,
    sequence_length=4096
)

Deepseek_V2_236B = moe_model(
    model_name='Deepseek_V2_236B',
    # MHA-40 performance surrogate used by this project.  It is deliberately
    # separate from the official 128-head MLA architecture.
    att_type=ATT_TYPE.MHA,
    mlp_type=MLP_TYPE.Dense_Sparse,
    hidden_dim=5120,
    inter_dim=12288,
    moe_inter_dim=1536,
    heads=40,
    kv_heads=40,
    head_dim=128,
    # q_lora_rank=1536,
    # kv_lora_rank=512,
    # qk_nope_head_dim=128,
    # qk_rope_head_dim=64,
    # v_head_dim=128,
    vocabulary_size=102400,
    routed_experts=160,
    shared_experts=2,
    activated_experts=6,
    layers=60,
    dense_layers=1,
    sparse_layers=59,
    qkv_fused=True,
    moe_operator_graph='deepseek_mha40',
    # experts_per_group=1,
    batch_size=32,
    sequence_length=4096
)

GPT3_76B = dense_model(
    model_name='GPT3_76B',
    batch_size = 128,
    sequence_length = 2048,
    vocabulary_size = 51200,
    hidden_dim = 10240,
    inter_dim = 40960,
    layers = 60,
    heads = 80,
    ffn_type = 'gelu',
    norm_type = 'layernorm',
    position_type = 'learned',
    qkv_fused = True,
)

OPT_175B = dense_model(
    model_name='OPT_175B',
    batch_size = 128,
    sequence_length = 4096,
    vocabulary_size = 50272,
    hidden_dim = 12288,
    inter_dim = 49152,
    layers = 96,
    heads = 96,
)

GPT3_175B = dense_model(
    model_name='GPT3_175B',
    batch_size = 32,
    #batch_size = 15360,
    sequence_length = 2048,
    vocabulary_size = 51200,
    hidden_dim = 12288,
    inter_dim= 49152,
    layers = 96,
    heads = 96,
    ffn_type = 'gelu',
    norm_type = 'layernorm',
    position_type = 'learned',
    qkv_fused = True,
)

Llama2_70B = dense_model(
    model_name='Llama2_70B',
    batch_size = 32,
    sequence_length = 4096,
    vocabulary_size = 32000,
    hidden_dim = 8192,
    inter_dim= 28672,
    layers = 80,
    heads = 64,
    kv_heads = 8,        # GQA, 8 KV heads
    head_dim = 128,
)

Llama3_8B = dense_model(
    model_name='Llama3_8B',
    # batch_size = 32,
    batch_size = 32,
    sequence_length = 4096,
    vocabulary_size = 32000,
    # hidden_dim = 4096,
    # inter_dim= 11008,
    # layers = 32,
    # heads = 32,
    hidden_dim = 4096,
    inter_dim= 14336,
    layers = 32,
    heads = 32,
)

Llama_7B = dense_model(      # LLaMA2 7B
    model_name='Llama_7B',
    batch_size = 32,
    sequence_length = 4096,
    vocabulary_size = 32000,
    hidden_dim = 4096,
    inter_dim = 11008,
    layers = 32,
    heads = 32,
    kv_heads = 32,           # plain MHA
    head_dim = 128,
)

Llama_13B = dense_model(
    model_name='Llama_13B',
    batch_size = 32,
    sequence_length = 4096,
    vocabulary_size = 32000,
    hidden_dim = 5120,
    inter_dim = 13824,
    layers = 40,
    heads = 40,
)

Qwen3_14B = dense_model(
    model_name='Qwen3_14B',
    # batch_size = 32,
    batch_size = 32,
    sequence_length = 4096,
    #vocabulary_size = 32000,
    # hidden_dim = 4096,
    # inter_dim= 11008,
    # layers = 32,
    # heads = 32,
    hidden_dim = 5120,
    inter_dim= 17408,
    layers = 40,
    heads = 40,
)

# ── Vision-Language Models ─────────────────────────────────────────────────────

# LLaVA-1.5-7B: CLIP ViT-L/14@336 + 2-layer MLP projector + Llama-2 7B
LLaVA_1_5_7B = vision_model(
    model_name='LLaVA_1_5_7B',
    image_size=336, patch_size=14, num_images=1,   # 576 patches → 576 image tokens
    vit_hidden_dim=1024, vit_inter_dim=4096, vit_heads=16, vit_layers=24,
    token_compression=1,
    proj_layers=2,
    hidden_dim=4096, inter_dim=11008, layers=32, heads=32,
    batch_size=1, text_seq_len=256,
)

# LLaVA-1.5-13B: same ViT + 2-layer MLP projector + Llama-2 13B
LLaVA_1_5_13B = vision_model(
    model_name='LLaVA_1_5_13B',
    image_size=336, patch_size=14, num_images=1,   # 576 patches → 576 image tokens
    vit_hidden_dim=1024, vit_inter_dim=4096, vit_heads=16, vit_layers=24,
    token_compression=1,
    proj_layers=2,
    hidden_dim=5120, inter_dim=13824, layers=40, heads=40,
    batch_size=1, text_seq_len=256,
)

# GPT-4V (estimated): ViT-G/14 style encoder + GPT-4 scale LLM
# Exact architecture not disclosed; parameters are community estimates.
GPT4V = vision_model(
    model_name='GPT4V',
    image_size=448, patch_size=14, num_images=1,   # 1024 patches → 1024 image tokens
    vit_hidden_dim=1664, vit_inter_dim=8192, vit_heads=16, vit_layers=48,
    token_compression=1,
    proj_layers=1,
    hidden_dim=12288, inter_dim=49152, layers=96, heads=96,  # GPT-4 scale estimate
    batch_size=1, text_seq_len=512,
)

# InternVL2-8B: InternViT-300M/448 + pixel-shuffle (÷4) + InternLM2-7B
InternVL2_8B = vision_model(
    model_name='InternVL2_8B',
    image_size=448, patch_size=14, num_images=1,   # 1024 patches → 256 image tokens (÷4)
    vit_hidden_dim=1024, vit_inter_dim=4096, vit_heads=16, vit_layers=24,
    token_compression=2,   # 2×2 pixel shuffle: 1024 → 256 tokens
    proj_layers=1,
    hidden_dim=4096, inter_dim=14336, layers=32, heads=32,
    batch_size=1, text_seq_len=256,
)

# Qwen2-VL-7B: adapted ViT + 2×2 spatial merge + Qwen2-7B
Qwen2VL_7B = vision_model(
    model_name='Qwen2VL_7B',
    image_size=448, patch_size=14, num_images=1,   # 1024 patches → 256 image tokens (÷4)
    vit_hidden_dim=1280, vit_inter_dim=5120, vit_heads=16, vit_layers=32,
    token_compression=2,   # 2×2 spatial merging: 1024 → 256 tokens
    proj_layers=1,
    hidden_dim=3584, inter_dim=18944, layers=28, heads=28,
    batch_size=1, text_seq_len=256,
)
