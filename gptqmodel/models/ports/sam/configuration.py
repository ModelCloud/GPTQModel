# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


def _validate_vision(v):
    if (
        v.get("patch_size") != 16
        or v.get("image_size", 0) < 16
        or v["image_size"] % 16
        or v.get("hidden_size", 0) < 1
        or v.get("num_attention_heads", 0) < 1
        or v.get("num_channels") != 3
        or v.get("output_channels") != 256
        or not all(v.get(k) for k in ("use_abs_pos", "use_rel_pos", "qkv_bias"))
        or not isinstance(v.get("global_attn_indexes"), (list, tuple))
        or v["hidden_size"] % v["num_attention_heads"]
        or v.get("mlp_dim") != 4 * v["hidden_size"]
        or v.get("window_size", 0) < 1
        or v.get("num_hidden_layers", 0) < 1
    ):
        raise ValueError("SAM requires stride-16 RGB patches and 256-channel output")


class SamVisionConfig(ModelingConfig):
    model_type = "sam_vision_model"
    image_size: int = 1024
    patch_size: int = 16
    num_channels: int = 3
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    output_channels: int = 256
    window_size: int = 14
    global_attn_indexes: list[int] | tuple[int, ...] = (2, 5, 8, 11)
    mlp_dim: int | None = None
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    qkv_bias: bool = True
    use_abs_pos: bool = True
    use_rel_pos: bool = True
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    initializer_range: float = 1e-10

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.mlp_dim is None:
            self.mlp_dim = int(self.mlp_ratio * self.hidden_size)
        if self.hidden_act != "gelu" or self.layer_norm_eps != 1e-6:
            raise ValueError("SAM vision requires GELU and layer norm epsilon 1e-6")
        _validate_vision(self.to_dict())


class SamHQVisionConfig(SamVisionConfig):
    model_type = "sam_hq_vision_model"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not any(i in range(self.layers_hidden) for i in self.global_attn_indexes):
            raise ValueError("SAM HQ requires a global block to produce intermediate embeddings")


class SamConfig(ModelingConfig):
    model_type = "sam"
    vision_config: dict | None = None
    prompt_encoder_config: dict | None = None
    mask_decoder_config: dict | None = None
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        v = self.vision_config or {}
        _validate_vision(v)
        p = self.prompt_encoder_config or {}
        m = self.mask_decoder_config or {}
        if (
            p.get("hidden_size") != 256
            or m.get("hidden_size") != 256
            or m.get("num_hidden_layers") != 2
            or m.get("num_multimask_outputs") != 3
            or m.get("num_attention_heads") != 8
            or m.get("attention_downsample_rate") != 2
            or m.get("iou_head_depth") != 3
            or p.get("mask_input_channels") != 16
            or m.get("mlp_dim") != 2048
        ):
            raise ValueError("SAM requires stride-16 vision and a two-layer 256-channel mask decoder")


class SamHQConfig(SamConfig):
    model_type = "sam_hq"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        v = self.vision_config
        if self.mask_decoder_config.get("vit_dim") != v["hidden_size"] or not any(
            i in range(v["num_hidden_layers"]) for i in v["global_attn_indexes"]
        ):
            raise ValueError("SAM HQ needs a global block and a matching decoder vit_dim")
