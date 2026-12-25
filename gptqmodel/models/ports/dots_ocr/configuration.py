# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the package-owned dots.ocr vision-language port."""

from __future__ import annotations

from dataclasses import field

from ..configuration import ModelingConfig
from ..runtime import PreTrainedConfig


class DotsVisionConfig(ModelingConfig):
    model_type = "dots_vit"
    base_config_key = "vision_config"

    embed_dim: int = 1536
    hidden_size: int = 1536
    intermediate_size: int = 4224
    num_hidden_layers: int = 42
    num_attention_heads: int = 12
    num_channels: int = 3
    patch_size: int = 14
    post_norm: bool = True
    rms_norm_eps: float = 1e-5
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    use_bias: bool = False
    init_merger_std: float = 0.02
    initializer_range: float = 0.02
    is_causal: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self._attn_implementation in (None, "flash_attention_2"):
            # Use the package's portable attention backend for the released vision config.
            self._attn_implementation = "sdpa"
        self.validate_architecture()

    def validate_architecture(self):
        if self.embed_dim <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("dots_vit widths must be positive")
        if self.attention_heads <= 0 or self.layers_hidden <= 0:
            raise ValueError("dots_vit head and layer counts must be positive")
        if self.embed_dim % self.attention_heads:
            raise ValueError("dots_vit embed_dim must be divisible by num_attention_heads")
        head_dim = self.embed_dim // self.attention_heads
        if head_dim % 4:
            raise ValueError("dots_vit head_dim must be divisible by 4 for axial RoPE")
        if self.patch_size <= 0:
            raise ValueError("dots_vit patch_size must be positive")
        if self.channels != 3:
            raise ValueError("dots_vit supports three-channel RGB images")
        if self.spatial_merge_size != 2:
            raise ValueError("dots_vit requires spatial_merge_size=2")
        if self.temporal_patch_size != 1:
            raise ValueError("dots_vit requires temporal_patch_size=1; video is unsupported")
        if self.is_causal:
            raise ValueError("dots_vit vision attention is bidirectional (is_causal=False)")
        if self.rms_norm_eps <= 0 or self.init_merger_std <= 0 or self.initializer_range <= 0:
            raise ValueError("dots_vit normalization and initialization scales must be positive")


class DotsOCRConfig(ModelingConfig):
    model_type = "dots_ocr"
    default_theta = 1_000_000.0
    sub_configs_defaults = {"vision_config": DotsVisionConfig}

    vision_config: dict | PreTrainedConfig | None = None

    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int | None = 2
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 131072
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    use_sliding_window: bool = False
    sliding_window: int | None = 131072
    max_window_layers: int = 28
    layer_types: list[str] | None = None
    attention_dropout: float | int = 0.0
    attention_bias: bool = True
    image_token_id: int = 151665
    video_token_id: int = 151656
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = field(default_factory=lambda: [151643, 151673])
    max_length: int = 32768

    def __post_init__(self, **kwargs):
        vision_config = self.vision_config
        declared_vision_attn = None
        if isinstance(vision_config, dict):
            declared_vision_attn = vision_config.get(
                "attn_implementation", vision_config.get("_attn_implementation")
            )
        elif isinstance(vision_config, PreTrainedConfig):
            declared_vision_attn = vision_config._attn_implementation

        rope_scaling = kwargs.get("rope_scaling")
        if rope_scaling is not None:
            if not isinstance(rope_scaling, dict) or rope_scaling.get("rope_type", rope_scaling.get("type", "default")) != "default":
                raise ValueError("dots_ocr supports default RoPE only; scaling is unsupported")
            extra = set(rope_scaling) - {"rope_type", "type", "rope_theta"}
            if extra:
                raise ValueError("dots_ocr does not support RoPE scaling parameters")

        if self.rope_parameters:
            rope_type = self.rope_parameters.get("rope_type", self.rope_parameters.get("type", "default"))
            if rope_type != "default":
                raise ValueError("dots_ocr supports default RoPE only; scaling is unsupported")
            extra = set(self.rope_parameters) - {"rope_type", "type", "rope_theta", "partial_rotary_factor"}
            if extra:
                raise ValueError("dots_ocr does not support RoPE scaling parameters")

        if self.use_sliding_window:
            raise ValueError("dots_ocr uses global causal attention only")
        if self.layer_types is not None:
            if len(self.layer_types) != self.layers_hidden:
                raise ValueError("dots_ocr layer_types must have one entry per decoder layer")
            if any(layer_type != "full_attention" for layer_type in self.layer_types):
                raise ValueError("dots_ocr supports full_attention decoder layers only")

        if self.attention_heads <= 0 or self.layers_hidden <= 0:
            raise ValueError("dots_ocr head and layer counts must be positive")
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.attention_heads
        if self.head_dim is None:
            if self.hidden_size % self.attention_heads:
                raise ValueError("dots_ocr hidden_size must be divisible by num_attention_heads")
            self.head_dim = self.hidden_size // self.attention_heads
        if self.head_dim % 2:
            raise ValueError("dots_ocr head_dim must be even for split-half RoPE")
        if self.head_dim <= 0:
            raise ValueError("dots_ocr attention geometry must be positive")
        if self.head_dim * self.attention_heads != self.hidden_size:
            raise ValueError("dots_ocr query width must equal hidden_size")
        if self.key_value_heads <= 0 or self.key_value_heads > self.attention_heads:
            raise ValueError("dots_ocr num_key_value_heads must be in [1, num_attention_heads]")
        if self.attention_heads % self.key_value_heads:
            raise ValueError("dots_ocr query heads must be evenly divisible by KV heads")

        super().__post_init__(**kwargs)

        # A parent config without an explicit backend propagates ``None`` into
        # sub-configs. Preserve the declared vision backend when supplied.
        if self.vision_config._attn_implementation is None:
            self.vision_config._attn_implementation = (
                "sdpa" if declared_vision_attn in (None, "flash_attention_2") else declared_vision_attn
            )

        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.layers_hidden
        self.sliding_window = None

        if not isinstance(self.vision_config, DotsVisionConfig):
            raise ValueError("dots_ocr requires a DotsVisionConfig vision_config")
        if self.vision_config.hidden_size != self.hidden_size:
            raise ValueError("dots_vit vision output width must equal the decoder hidden_size")
        if self.rms_norm_eps <= 0 or self.initializer_range <= 0:
            raise ValueError("dots_ocr normalization and initialization scales must be positive")
        if self.max_position_embeddings <= 0 or self.max_length <= 0:
            raise ValueError("dots_ocr position limits must be positive")


__all__ = ["DotsOCRConfig", "DotsVisionConfig"]
