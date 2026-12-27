# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Clover block-diffusion MoE text model."""

from __future__ import annotations

from typing import Any

from ..configuration import ModelingConfig


_DEFAULT_ROPE_PARAMETERS = {
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}

_DEFAULT_DENOISING_CONFIG = {
    "algorithm": "low_confidence",
    "threshold": 0.95,
}

_FIXED_DENOISING_SETTINGS = {
    "preview_mode": ("softmax_blocksize",),
    "preview": ("softmax_blocksize",),
    "convolution_mode": ("independent_symmetric",),
    "convolution": ("independent_symmetric",),
    "reference_width": (32,),
    "reference_block_size": (32,),
    "initial_logit_scale": (10.0,),
    "logit_scale": (10.0,),
    "initial_history_bias": (5.0,),
    "history_bias": (5.0,),
    "initial_history_c": (1.0,),
    "history_c": (1.0,),
    "attention_mode": ("causal_prefix_bidirectional_block",),
    "attention_alignment": ("same_position",),
    "position_alignment": ("same_position",),
}


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _require_number(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    return float(value)


class CloverMoeConfig(ModelingConfig):
    """Text-only Clover MoE configuration with released defaults."""

    model_type = "clover_moe"

    def __init__(
        self,
        *,
        architectures: list[str] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        attn_output_gate: bool = True,
        block_size: int = 32,
        bos_token_id: int | None = 248044,
        dtype: str | Any = "bfloat16",
        eos_token_id: int | list[int] | None = 248044,
        full_attention_interval: int = 4,
        head_dim: int = 256,
        hidden_act: str = "silu",
        hidden_size: int = 2048,
        initializer_range: float = 0.02,
        layer_types: list[str] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_value_head_dim: int = 128,
        mamba_ssm_dtype: str = "float32",
        mask_token_id: int = 151669,
        max_position_embeddings: int = 131072,
        moe_block_coreset_enabled: bool = True,
        moe_block_coreset_top_p: float = 0.9,
        moe_intermediate_size: int = 512,
        num_attention_heads: int = 16,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_hidden_layers: int = 40,
        num_key_value_heads: int = 2,
        num_shared_experts: int = 1,
        output_router_logits: bool = False,
        pad_token_id: int | None = None,
        partial_rotary_factor: float = 0.25,
        rms_norm_eps: float = 1e-6,
        rope_parameters: dict[str, Any] | None = None,
        shared_expert_intermediate_size: int = 512,
        tie_word_embeddings: bool = False,
        use_cache: bool = True,
        vocab_size: int = 248320,
        attention_backend: str = "sdpa",
        denoising_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        requested_dtype = dtype
        kwargs.pop("model_type", None)
        super().__init__(
            architectures=architectures,
            bos_token_id=bos_token_id,
            dtype=dtype,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.dtype = requested_dtype
        self.architectures = ["CloverMoeModelLM"] if architectures is None else list(architectures)
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.attn_output_gate = attn_output_gate
        self.block_size = block_size
        self.full_attention_interval = full_attention_interval
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.initializer_range = initializer_range
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_value_head_dim = linear_value_head_dim
        self.mamba_ssm_dtype = mamba_ssm_dtype
        self.mask_token_id = mask_token_id
        self.max_position_embeddings = max_position_embeddings
        self.moe_block_coreset_enabled = moe_block_coreset_enabled
        self.moe_block_coreset_top_p = moe_block_coreset_top_p
        self.moe_intermediate_size = moe_intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.num_shared_experts = num_shared_experts
        self.output_router_logits = output_router_logits
        self.partial_rotary_factor = partial_rotary_factor
        self.rms_norm_eps = rms_norm_eps
        self.rope_parameters = (
            dict(_DEFAULT_ROPE_PARAMETERS) if rope_parameters is None else dict(rope_parameters)
        )
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.vocab_size = vocab_size
        self.attention_backend = attention_backend
        self.denoising_config = (
            dict(_DEFAULT_DENOISING_CONFIG) if denoising_config is None else dict(denoising_config)
        )
        self.use_cache = use_cache
        if layer_types is None:
            self.layer_types = [
                "full_attention"
                if (index + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for index in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = list(layer_types)

        self.validate_architecture()

    def validate_architecture(self) -> None:
        super().validate_architecture()

        _require_int("num_hidden_layers", self.num_hidden_layers, minimum=1)
        _require_int("vocab_size", self.vocab_size, minimum=1)
        _require_int("hidden_size", self.hidden_size, minimum=1)
        _require_int("max_position_embeddings", self.max_position_embeddings, minimum=1)
        _require_int("block_size", self.block_size, minimum=1)
        _require_int("linear_conv_kernel_dim", self.linear_conv_kernel_dim, minimum=1)
        _require_int("head_dim", self.head_dim, minimum=1)
        _require_int("linear_key_head_dim", self.linear_key_head_dim, minimum=1)
        if not isinstance(self.linear_value_head_dim, int) or isinstance(self.linear_value_head_dim, bool):
            raise ValueError("linear_value_head_dim must be an integer")
        if self.linear_value_head_dim < 1:
            raise ValueError("linear_value_head_dim must be positive")

        _require_int("num_attention_heads", self.num_attention_heads, minimum=1)
        if not isinstance(self.num_key_value_heads, int) or isinstance(self.num_key_value_heads, bool):
            raise ValueError("num_key_value_heads must be an integer")
        if self.num_key_value_heads < 1:
            raise ValueError("num_key_value_heads must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        if not isinstance(self.linear_num_key_heads, int) or isinstance(self.linear_num_key_heads, bool):
            raise ValueError("linear_num_key_heads must be an integer")
        if not isinstance(self.linear_num_value_heads, int) or isinstance(self.linear_num_value_heads, bool):
            raise ValueError("linear_num_value_heads must be an integer")
        if self.linear_num_key_heads < 1 or self.linear_num_value_heads < 1:
            raise ValueError("linear attention head counts must be positive")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")

        if not isinstance(self.partial_rotary_factor, (int, float)) or isinstance(self.partial_rotary_factor, bool):
            raise ValueError("partial_rotary_factor must be numeric")
        if not 0.0 < float(self.partial_rotary_factor) <= 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        rotary_width = int(self.head_dim * float(self.partial_rotary_factor))
        if rotary_width <= 0 or rotary_width > self.head_dim or rotary_width % 2:
            raise ValueError("partial rotary width must be positive, even and not exceed head_dim")

        _require_int("num_experts", self.num_experts, minimum=1)
        if not isinstance(self.num_experts_per_tok, int) or isinstance(self.num_experts_per_tok, bool):
            raise ValueError("num_experts_per_tok must be an integer")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")
        if self.num_shared_experts not in (0, 1) or isinstance(self.num_shared_experts, bool):
            raise ValueError("num_shared_experts must be 0 or 1")
        _require_int("moe_intermediate_size", self.moe_intermediate_size, minimum=1)
        if self.num_shared_experts:
            _require_int("shared_expert_intermediate_size", self.shared_expert_intermediate_size, minimum=1)

        if not isinstance(self.mask_token_id, int) or isinstance(self.mask_token_id, bool):
            raise ValueError
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("mask_token_id must be inside the vocabulary")

        if not isinstance(self.moe_block_coreset_enabled, bool):
            raise ValueError
        coreset_top_p = _require_number("moe_block_coreset_top_p", self.moe_block_coreset_top_p)
        if not 0.0 < coreset_top_p <= 1.0:
            raise ValueError("moe_block_coreset_top_p must be in (0, 1]")

        if self.attention_backend not in {"eager", "sdpa"}:
            raise ValueError("attention_backend must be 'eager' or 'sdpa'")
        if not self.attn_output_gate:
            raise ValueError("attn_output_gate must be enabled")
        if self.hidden_act != "silu":
            raise ValueError("hidden_act must be 'silu'")
        if self.mamba_ssm_dtype != "float32":
            raise ValueError("mamba_ssm_dtype must be 'float32'")
        if not isinstance(self.attention_bias, bool):
            raise ValueError
        if not isinstance(self.use_cache, bool):
            raise ValueError
        if not isinstance(self.tie_word_embeddings, bool):
            raise ValueError

        if not isinstance(self.denoising_config, dict):
            raise ValueError("denoising_config must be a mapping")
        algorithm = self.denoising_config.get("algorithm")
        if algorithm != "low_confidence":
            raise ValueError("only the low_confidence denoising algorithm is supported")
        threshold = self.denoising_config.get("threshold", _DEFAULT_DENOISING_CONFIG["threshold"])
        threshold = _require_number("denoising threshold", threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("denoising threshold must be in [0, 1]")
        for key, expected in _FIXED_DENOISING_SETTINGS.items():
            if key not in self.denoising_config:
                continue
            value = self.denoising_config[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not any(abs(float(value) - float(option)) <= 1e-12 for option in expected):
                    raise ValueError(f"{key} must match the fixed preview setting")
            elif value not in expected:
                raise ValueError(f"{key} must match the fixed preview setting")

        if not isinstance(self.full_attention_interval, int) or isinstance(self.full_attention_interval, bool):
            raise ValueError
        if self.full_attention_interval < 1:
            raise ValueError("full_attention_interval must be positive")
        if not isinstance(self.layer_types, (list, tuple)):
            raise ValueError("layer_types must be a sequence")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must match num_hidden_layers")
        if any(kind not in {"linear_attention", "full_attention"} for kind in self.layer_types):
            raise ValueError("layer_types entries must be linear_attention or full_attention")

        if not isinstance(self.rope_parameters, dict):
            raise ValueError("rope_parameters must be a mapping")
        rope_type = self.rope_parameters.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError("rope_parameters.rope_type must be 'default'")
        rope_theta = self.rope_parameters.get("rope_theta", 10000000)
        if not isinstance(rope_theta, (int, float)) or isinstance(rope_theta, bool) or rope_theta <= 0:
            raise ValueError("rope_theta must be positive")


__all__ = ["CloverMoeConfig"]
