# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Depth Anything with a DINOv2 token backbone and relative-depth fusion head."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class DepthAnythingDinoV2Config(ModelingConfig):
    model_type = "dinov2"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_size: int = 384
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    mlp_ratio: int = 4
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    image_size: int = 518
    patch_size: int = 14
    num_channels: int = 3
    qkv_bias: bool = True
    layerscale_value: float = 1.0
    drop_path_rate: float = 0.0
    use_swiglu_ffn: bool = False
    use_mask_token: bool = True
    apply_layernorm: bool = True
    reshape_hidden_states: bool = False
    out_indices: list[int] | tuple[int, ...] = (3, 6, 9, 12)
    out_features: list[str] | tuple[str, ...] | None = None

    @property
    def intermediate_size(self):
        return int(self.hidden_size * self.mlp_ratio)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.use_swiglu_ffn or self.drop_path_rate:
            raise ValueError("Depth Anything requires the DINOv2 GELU token backbone without stochastic depth")
        if self.attn_heads < 1 or self.hidden_size % self.attn_heads:
            raise ValueError("DINOv2 heads must divide its hidden width")
        if self.patch_size < 1 or self.image_size < self.patch_size or self.image_size % self.patch_size:
            raise ValueError("DINOv2 image size must be a positive multiple of the patch size")
        self._validate_outputs()

    def _validate_outputs(self):
        if self.reshape_hidden_states:
            raise ValueError("Depth Anything requires token outputs")
        stages = tuple(self.out_indices)
        if not stages or tuple(sorted(set(stages))) != stages or not 1 <= stages[0] <= stages[-1] <= self.layers_hidden:
            raise ValueError("DINOv2 out_indices must select increasing, unique backbone layers")
        if self.out_features is not None and tuple(self.out_features) != tuple(f"stage{index}" for index in stages):
            raise ValueError("DINOv2 out_features must agree with out_indices")


class DepthAnythingConfig(ModelingConfig):
    model_type = "depth_anything"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(DepthAnythingDinoV2Config)}

    backbone_config: DepthAnythingDinoV2Config | dict | None = None
    patch_size: int = 14
    reassemble_hidden_size: int = 384
    reassemble_factors: list[float] | tuple[float, ...] = (4, 2, 1, 0.5)
    neck_hidden_sizes: list[int] | tuple[int, ...] = (48, 96, 192, 384)
    fusion_hidden_size: int = 64
    head_hidden_size: int = 32
    head_in_index: int = -1
    depth_estimation_type: str = "relative"
    max_depth: float | None = None
    initializer_range: float = 0.02
    use_cache: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.backbone_config is None:
            self.backbone_config = DepthAnythingDinoV2Config()
        elif isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type", "dinov2") != "dinov2":
                raise ValueError("Depth Anything requires a DINOv2 backbone")
            self.backbone_config = DepthAnythingDinoV2Config.from_dict(self.backbone_config)
        super().__post_init__(**kwargs)
        backbone = self.backbone_config
        if self.depth_estimation_type != "relative":
            raise ValueError("Depth Anything supports relative depth checkpoints")
        if self.max_depth is None:
            self.max_depth = 1.0
        if self.patch_size != backbone.patch_size or self.reassemble_hidden_size != backbone.hidden_size:
            raise ValueError("Depth Anything reassembly must match the backbone patch and token geometry")
        count = len(self.neck_hidden_sizes)
        if count != len(backbone.out_indices) or count != len(self.reassemble_factors):
            raise ValueError("Depth Anything requires one neck stage per selected backbone layer")
        if not -count <= self.head_in_index < count:
            raise ValueError("Depth Anything head_in_index must select a fusion stage")
        if any(factor not in (0.5, 1, 2, 4) for factor in self.reassemble_factors):
            raise ValueError("Unsupported Depth Anything reassembly factor")
