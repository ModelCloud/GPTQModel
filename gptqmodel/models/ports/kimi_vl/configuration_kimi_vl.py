# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Kimi-VL A3B-Instruct multimodal model."""

from __future__ import annotations

import math

import torch

from gptqmodel_torch.mla_config import LatentProjectionConfig

from ..configuration import ModelingConfig


def _positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float(name: str, value: object) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def _merge_kernel(value: object) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        height, width = value
        if (
            isinstance(height, int) and not isinstance(height, bool) and height >= 1
            and isinstance(width, int) and not isinstance(width, bool) and width >= 1
        ):
            return int(height), int(width)
    raise ValueError(f"merge_kernel_size must contain two positive integers, got {value!r}")


class KimiVLTextConfig(ModelingConfig):
    """Released Kimi-VL text decoder and DeepSeek-V3 style MoE layout."""

    model_type = "kimi_vl_text"
    attribute_map = {
        "experts": "n_routed_experts",
        "shared_experts": "n_shared_experts",
        "expert_width": "moe_intermediate_size",
        "routed_scale": "routed_scaling_factor",
    }

    vocab_size: int = 163840
    max_position_embeddings: int = 131072
    hidden_size: int = 2048
    intermediate_size: int = 11264
    moe_intermediate_size: int = 1408
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    n_shared_experts: int = 2
    n_routed_experts: int = 64
    ep_size: int = 1
    routed_scaling_factor: float = 2.446
    kv_lora_rank: int = 512
    q_lora_rank: int | None = None
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_nope_head_dim: int = 128
    topk_method: str = "noaux_tc"
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 6
    moe_layer_freq: int = 1
    first_k_dense_replace: int = 1
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    aux_loss_alpha: float = 0.001
    seq_aux: bool = True
    num_key_value_heads: int = 16
    hidden_act: str = "silu"
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    pretraining_tp: int = 1
    use_cache: bool = True
    rope_theta: float = 800000.0
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 163584
    pad_token_id: int = 163839
    eos_token_id: int = 163585
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        kwargs.pop("auto_map", None)
        vocab = _positive_int("vocab_size", self.vocab_size)
        hidden_size = _positive_int("hidden_size", self.hidden_size)
        intermediate_size = _positive_int("intermediate_size", self.intermediate_size)
        expert_width = _positive_int("moe_intermediate_size", self.moe_intermediate_size)
        layers_hidden = _positive_int("num_hidden_layers", self.num_hidden_layers)
        attention_heads = _positive_int("num_attention_heads", self.num_attention_heads)
        key_value_heads = _positive_int("num_key_value_heads", self.num_key_value_heads)
        routed_experts = _positive_int("n_routed_experts", self.n_routed_experts)
        shared_experts = _nonnegative_int("n_shared_experts", self.n_shared_experts)
        experts_per_token = _positive_int("num_experts_per_tok", self.num_experts_per_tok)
        kv_lora_rank = _positive_int("kv_lora_rank", self.kv_lora_rank)
        qk_rope_head_dim = _positive_int("qk_rope_head_dim", self.qk_rope_head_dim)
        qk_nope_head_dim = _positive_int("qk_nope_head_dim", self.qk_nope_head_dim)
        v_head_dim = _positive_int("v_head_dim", self.v_head_dim)
        first_dense = _nonnegative_int("first_k_dense_replace", self.first_k_dense_replace)
        moe_layer_freq = _positive_int("moe_layer_freq", self.moe_layer_freq)
        groups = _positive_int("n_group", self.n_group)
        topk_group = _positive_int("topk_group", self.topk_group)

        if self.q_lora_rank is not None:
            raise ValueError("Kimi-VL A3B-Instruct requires a direct q projection (q_lora_rank=None)")
        if attention_heads % key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if key_value_heads != attention_heads:
            raise ValueError("Kimi-VL MLA requires num_key_value_heads == num_attention_heads")
        if qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even")
        if experts_per_token > routed_experts:
            raise ValueError("num_experts_per_tok exceeds n_routed_experts")
        if self.topk_method != "noaux_tc" or self.scoring_func != "sigmoid":
            raise ValueError("Kimi-VL routing requires topk_method='noaux_tc' and scoring_func='sigmoid'")
        if self.n_group != 1 or self.topk_group != 1 or groups != 1 or topk_group != 1:
            raise ValueError("Kimi-VL routing uses a single expert group")
        if self.hidden_act != "silu":
            raise ValueError("Kimi-VL MLP requires hidden_act='silu'")
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": float(self.rope_theta)}
        if not isinstance(self.rope_parameters, dict):
            raise ValueError("rope_parameters must be a mapping")
        if self.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("Kimi-VL text rotary embeddings require rope_type='default'")
        self.rope_parameters = {
            "rope_type": "default",
            "rope_theta": _positive_float("rope_theta", self.rope_parameters.get("rope_theta", 0.0)),
        }

        self.vocab_size = vocab
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = expert_width
        self.num_hidden_layers = layers_hidden
        self.num_attention_heads = attention_heads
        self.num_key_value_heads = key_value_heads
        self.n_routed_experts = routed_experts
        self.n_shared_experts = shared_experts
        self.num_experts_per_tok = experts_per_token
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.first_k_dense_replace = first_dense
        self.moe_layer_freq = moe_layer_freq
        self.n_group = groups
        self.topk_group = topk_group
        self.routed_scaling_factor = _positive_float("routed_scaling_factor", self.routed_scaling_factor)
        self.rms_norm_eps = _positive_float("rms_norm_eps", self.rms_norm_eps)
        self.initializer_range = _positive_float("initializer_range", self.initializer_range)
        self.attention_dropout = float(self.attention_dropout)
        if not 0 <= self.attention_dropout <= 1:
            raise ValueError("attention_dropout must be between 0 and 1")
        super().__post_init__(**kwargs)
        if self.dtype is None:
            self.dtype = torch.bfloat16

    @property
    def latent_projection(self) -> LatentProjectionConfig:
        return LatentProjectionConfig(
            rotary_dim=self.qk_rope_head_dim,
            content_dim=self.qk_nope_head_dim,
            value_dim=self.v_head_dim,
            key_value_rank=self.kv_lora_rank,
            query_rank=self.q_lora_rank,
        )


class KimiVLVisionConfig(ModelingConfig):
    """MoonViT vision tower configuration for Kimi-VL."""

    model_type = "moonvit"

    patch_size: int = 14
    num_attention_heads: int = 16
    num_hidden_layers: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    init_pos_emb_height: int = 64
    init_pos_emb_width: int = 64
    merge_kernel_size: list[int] | tuple[int, int] = (2, 2)
    hidden_act: str = "gelu_pytorch_tanh"

    def __post_init__(self, **kwargs):
        kwargs.pop("auto_map", None)
        patch_size = _positive_int("patch_size", self.patch_size)
        attention_heads = _positive_int("num_attention_heads", self.num_attention_heads)
        layers_hidden = _positive_int("num_hidden_layers", self.num_hidden_layers)
        hidden_size = _positive_int("hidden_size", self.hidden_size)
        intermediate_size = _positive_int("intermediate_size", self.intermediate_size)
        init_pos_emb_height = _positive_int("init_pos_emb_height", self.init_pos_emb_height)
        init_pos_emb_width = _positive_int("init_pos_emb_width", self.init_pos_emb_width)
        merge_kernel_size = _merge_kernel(self.merge_kernel_size)
        if hidden_size % attention_heads:
            raise ValueError("vision hidden_size must be divisible by num_attention_heads")
        if (hidden_size // attention_heads) % 4:
            raise ValueError("Kimi-VL vision head width must be divisible by four")
        self.patch_size = patch_size
        self.num_attention_heads = attention_heads
        self.num_hidden_layers = layers_hidden
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.init_pos_emb_height = init_pos_emb_height
        self.init_pos_emb_width = init_pos_emb_width
        self.merge_kernel_size = merge_kernel_size
        super().__post_init__(**kwargs)
        if self.dtype is None:
            self.dtype = torch.bfloat16


class KimiVLConfig(ModelingConfig):
    """Composite Kimi-VL configuration."""

    model_type = "kimi_vl"
    _subconfig_type_aliases = {
        "text_config": {"deepseek_v2": "kimi_vl_text", "deepseek_v3": "kimi_vl_text"}
    }
    sub_configs_defaults = {
        "text_config": KimiVLTextConfig,
        "vision_config": KimiVLVisionConfig,
    }

    text_config: dict | KimiVLTextConfig | None = None
    vision_config: dict | KimiVLVisionConfig | None = None
    ignore_index: int = -100
    media_placeholder_token_id: int = 163605
    pad_token_id: int = 0
    vocab_size: int = 163840
    tie_word_embeddings: bool = False
    transformers_version: str = "4.50.3"
    architectures: list[str] | None = None

    def __post_init__(self, **kwargs):
        kwargs.pop("auto_map", None)
        if not isinstance(self.ignore_index, int) or isinstance(self.ignore_index, bool):
            raise ValueError("ignore_index must be an integer")
        if not isinstance(self.media_placeholder_token_id, int) or isinstance(self.media_placeholder_token_id, bool):
            raise ValueError("media_placeholder_token_id must be an integer")
        if not isinstance(self.pad_token_id, int) or isinstance(self.pad_token_id, bool):
            raise ValueError("pad_token_id must be an integer")
        super().__post_init__(**kwargs)
        if self.dtype is None:
            self.dtype = torch.bfloat16
        if self.architectures is None:
            self.architectures = ["KimiVLForConditionalGeneration"]

    def get_text_config(self, decoder=None, encoder=None):
        return self.text_config


__all__ = ["KimiVLConfig", "KimiVLTextConfig", "KimiVLVisionConfig"]
