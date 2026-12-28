# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/paddleocr_vl/SPEC.md; see NOTICE.
"""Configuration classes for the package-owned PaddleOCR-VL port."""

from __future__ import annotations

import copy

from ..configuration import ModelingConfig
from ..runtime import ConfigBase, SubConfigSpec


_ROPE_TYPES = ("default",)


def _as_dict(value):
    if value is None:
        return {}
    if isinstance(value, ConfigBase):
        return value.to_dict()
    if isinstance(value, dict):
        return dict(value)
    raise TypeError(f"Expected a config or mapping, got {type(value).__name__}")


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"PaddleOCR-VL `{name}` must be a positive integer, got {value!r}")


class PaddleOCRVisionConfig(ModelingConfig):
    """Vision tower geometry for PaddleOCR-VL."""

    model_type = "paddleocr_vl"

    def __init__(
        self,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 16,
        image_size: int = 384,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        temporal_patch_size: int = 2,
        tokens_per_second: int = 2,
        num_channels: int = 3,
        layer_norm_eps: float = 1e-6,
        hidden_act: str = "gelu_pytorch_tanh",
        attention_dropout: float = 0.0,
        pad_token_id: int | None = 0,
        **kwargs,
    ):
        for name, value in (
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("num_hidden_layers", num_hidden_layers),
            ("num_attention_heads", num_attention_heads),
            ("image_size", image_size),
            ("patch_size", patch_size),
            ("spatial_merge_size", spatial_merge_size),
            ("temporal_patch_size", temporal_patch_size),
            ("tokens_per_second", tokens_per_second),
            ("num_channels", num_channels),
        ):
            _positive_int(name, value)
        if hidden_size % num_attention_heads:
            raise ValueError("PaddleOCR-VL vision hidden_size must be divisible by num_attention_heads")
        if not isinstance(layer_norm_eps, (int, float)) or isinstance(layer_norm_eps, bool) or layer_norm_eps <= 0:
            raise ValueError(f"PaddleOCR-VL vision layer_norm_eps must be positive, got {layer_norm_eps!r}")
        if attention_dropout != 0.0:
            raise ValueError("PaddleOCR-VL does not implement vision attention dropout; set attention_dropout=0.0")
        if hidden_act not in ("gelu_pytorch_tanh", "gelu", "gelu_new"):
            raise ValueError(f"Unsupported PaddleOCR-VL vision hidden_act: {hidden_act!r}")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.image_size = image_size
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.tokens_per_second = tokens_per_second
        self.num_channels = num_channels
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act
        self.attention_dropout = 0.0
        if kwargs.get("attn_implementation") is None:
            kwargs["attn_implementation"] = "eager"
        super().__init__(pad_token_id=pad_token_id, **kwargs)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_positions(self) -> int:
        side = self.image_size // self.patch_size
        return side * side

    @property
    def position_grid_side(self) -> int:
        return self.image_size // self.patch_size


class PaddleOCRVLConfig(ModelingConfig):
    """Text decoder and multimodal wrapper configuration."""

    model_type = "paddleocr_vl"
    sub_configs_defaults = {"vision_config": SubConfigSpec(PaddleOCRVisionConfig)}

    def __init__(
        self,
        vocab_size: int = 103424,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_hidden_layers: int = 18,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 131072,
        max_sequence_length: int | None = None,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = False,
        use_bias: bool = False,
        tie_word_embeddings: bool = False,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        rope_theta: float = 500000.0,
        rope_scaling=None,
        rope_parameters=None,
        use_3d_rope: bool = True,
        rope_is_neox_style: bool = True,
        weight_share_add_bias: bool = True,
        image_token_id: int = 100295,
        video_token_id: int = 101307,
        vision_start_token_id: int = 101305,
        vision_end_token_id: int = 101306,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
        compression_ratio: float = 1.0,
        ignored_index: int = -100,
        sliding_window=None,
        use_flash_attention: bool = False,
        vision_config=None,
        **kwargs,
    ):
        for name, value in (
            ("vocab_size", vocab_size),
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("num_hidden_layers", num_hidden_layers),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("max_position_embeddings", max_position_embeddings),
        ):
            _positive_int(name, value)
        if head_dim % 2:
            raise ValueError("PaddleOCR-VL head_dim must be even")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("PaddleOCR-VL num_attention_heads must be divisible by num_key_value_heads")
        if not isinstance(rms_norm_eps, (int, float)) or isinstance(rms_norm_eps, bool) or rms_norm_eps <= 0:
            raise ValueError(f"PaddleOCR-VL rms_norm_eps must be positive, got {rms_norm_eps!r}")
        if attention_probs_dropout_prob != 0.0 or hidden_dropout_prob != 0.0:
            raise ValueError("PaddleOCR-VL does not implement dropout; set attention_probs_dropout_prob and hidden_dropout_prob to 0.0")
        if sliding_window is not None:
            raise ValueError("PaddleOCR-VL does not support sliding window attention")
        if compression_ratio != 1.0:
            raise ValueError("PaddleOCR-VL requires compression_ratio=1.0")
        if hidden_act not in ("silu", "swish"):
            raise ValueError(f"Unsupported PaddleOCR-VL hidden_act: {hidden_act!r}")
        if max_sequence_length is not None and not isinstance(max_sequence_length, int):
            raise ValueError("PaddleOCRVisionConfig.max_sequence_length must be an int or None")

        legacy_rope = _as_dict(rope_scaling)
        explicit_rope = _as_dict(rope_parameters)
        source = {**legacy_rope, **explicit_rope}
        theta = source.get("rope_theta", rope_theta)
        if not isinstance(theta, (int, float)) or isinstance(theta, bool) or theta <= 0:
            raise ValueError(f"PaddleOCR-VL rope_theta must be positive, got {theta!r}")
        rope_type = source.get("rope_type", source.get("type", "default"))
        if rope_type not in _ROPE_TYPES:
            raise ValueError(f"PaddleOCR-VL supports RoPE type {_ROPE_TYPES}, got {rope_type!r}")
        mrope_section = source.get("mrope_section", [16, 24, 24])
        if not isinstance(mrope_section, (list, tuple)) or len(mrope_section) != 3:
            raise ValueError(f"PaddleOCR-VL mrope_section must contain three axes, got {mrope_section!r}")
        mrope_section = [int(part) for part in mrope_section]
        if any(part < 0 for part in mrope_section) or sum(mrope_section) != head_dim // 2:
            raise ValueError(
                "PaddleOCR-VL mrope_section must be non-negative and sum to head_dim/2 "
                f"({head_dim // 2}), got {mrope_section!r}"
            )
        rope_parameters_out = {
            "rope_type": rope_type,
            "type": rope_type,
            "rope_theta": float(theta),
            "mrope_section": mrope_section,
        }
        for key, value in source.items():
            if key not in ("rope_type", "type", "rope_theta", "mrope_section"):
                rope_parameters_out[key] = copy.deepcopy(value)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.max_sequence_length = max_sequence_length
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.use_bias = use_bias
        self.tie_word_embeddings = tie_word_embeddings
        self.use_3d_rope = use_3d_rope
        self.rope_is_neox_style = rope_is_neox_style
        self.weight_share_add_bias = weight_share_add_bias
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.attention_probs_dropout_prob = 0.0
        self.hidden_dropout_prob = 0.0
        self.compression_ratio = 1.0
        self.ignored_index = ignored_index
        self.sliding_window = None
        self.use_flash_attention = bool(use_flash_attention)
        self.rope_parameters = rope_parameters_out
        self.rope_theta = float(theta)

        requested_attention = kwargs.get("attn_implementation")
        if requested_attention is None:
            requested_attention = "eager"
            kwargs["attn_implementation"] = requested_attention
        if isinstance(vision_config, PaddleOCRVisionConfig):
            self.vision_config = vision_config
            if isinstance(requested_attention, str):
                self.vision_config._attn_implementation = requested_attention
        else:
            vision_dict = _as_dict(vision_config)
            if isinstance(requested_attention, str):
                vision_dict["attn_implementation"] = requested_attention
            self.vision_config = PaddleOCRVisionConfig(**vision_dict)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def rope_mrope_section(self) -> list[int]:
        return list(self.rope_parameters.get("mrope_section", [16, 24, 24]))

__all__ = ["PaddleOCRVLConfig", "PaddleOCRVisionConfig"]
