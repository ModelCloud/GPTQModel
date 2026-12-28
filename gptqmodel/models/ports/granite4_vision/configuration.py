# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite 4.0 Vision geometry and decoder configuration."""

from ..blip2.configuration import Blip2QFormerConfig
from ..configuration import ModelingConfig
from ..native.granite.configuration_granite import GraniteConfig
from ..native.siglip.configuration_siglip import SiglipVisionConfig
from ..runtime import SubConfigSpec


class Granite4VisionConfig(ModelingConfig):
    model_type = "granite4_vision"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs_defaults = {
        "text_config": GraniteConfig,
        "vision_config": SiglipVisionConfig,
        "qformer_config": SubConfigSpec(Blip2QFormerConfig),
    }

    text_config: GraniteConfig | dict | None = None
    vision_config: SiglipVisionConfig | dict | None = None
    qformer_config: Blip2QFormerConfig | dict | None = None
    image_token_index: int = 100352
    image_grid_pinpoints: list[list[int]] | None = None
    downsample_rate: str = "4/8"
    deepstack_layer_map: list[list[int]] | None = None
    spatial_target_layers: list[int] | None = None
    spatial_vision_layer: int = -1
    spatial_stride: int = 2
    use_spatial_sampling: bool = True
    use_image_newline_parameter: bool = True
    vision_feature_select_strategy: str = "full"
    projector_dropout: float = 0.1
    tie_word_embeddings: bool = True
    has_vision_adapter: bool = True

    def __post_init__(self, **kwargs):
        if isinstance(self.text_config, dict):
            text = dict(self.text_config)
            if text.get("model_type") not in (None, "granite", "granitemoehybrid"):
                raise ValueError("Granite 4.0 Vision requires a Granite decoder")
            if text.get("num_local_experts", 0) or any(
                layer not in ("attention", "full_attention") for layer in text.get("layer_types", ())
            ):
                raise ValueError("Granite 4.0 Vision requires dense attention-only Granite text weights")
            if text.get("shared_intermediate_size", text.get("intermediate_size")) != text.get("intermediate_size"):
                raise ValueError("Granite 4.0 Vision requires matching shared and decoder MLP widths")
            text.pop("model_type", None)
            self.text_config = GraniteConfig(**text)
        make_qformer_defaults = self.qformer_config is None
        super().__post_init__(**kwargs)
        vision = self.vision_config
        if make_qformer_defaults:
            self.qformer_config = Blip2QFormerConfig(
                hidden_size=vision.hidden_size,
                encoder_hidden_size=vision.hidden_size,
                num_attention_heads=max(vision.hidden_size // 64, 1),
                num_hidden_layers=1,
                cross_attention_frequency=1,
            )
        if (
            self.qformer_config.hidden_size != vision.hidden_size
            or self.qformer_config.encoder_hidden_size != vision.hidden_size
        ):
            raise ValueError("Granite 4.0 Vision requires Q-Former widths matching the vision encoder")
        self.query_side, self.window_side = map(int, self.downsample_rate.split("/"))
        side = vision.image_size // vision.patch_size
        if not 0 < self.query_side <= self.window_side or side % self.window_side:
            raise ValueError("Granite 4.0 Vision downsampling must use whole windows")
        if self.vision_feature_select_strategy != "full":
            raise ValueError("Granite 4.0 Vision SigLIP features have no class token to remove")
        if self.image_grid_pinpoints is None:
            self.image_grid_pinpoints = [[vision.image_size, vision.image_size]]
        if self.deepstack_layer_map is None:
            self.deepstack_layer_map = [[-19, 9], [-13, 6], [-7, 3], [-1, 0]]
        if self.spatial_target_layers is None:
            self.spatial_target_layers = [12, 15, 18, 21] if self.use_spatial_sampling else []
        if self.spatial_target_layers and (
            len(self.spatial_target_layers) != self.spatial_stride**2
            or self.query_side * self.spatial_stride != self.window_side
        ):
            raise ValueError("Granite 4.0 Vision spatial offsets must cover one downsampling block")
        targets = [text_layer for _, text_layer in self.deepstack_layer_map] + self.spatial_target_layers
        if (
            not targets
            or len(set(targets)) != len(targets)
            or any(not 0 <= layer < self.text_config.layers_hidden for layer in targets)
        ):
            raise ValueError("Granite 4.0 Vision requires distinct, in-range decoder feature targets")
        sources = [vision_layer for vision_layer, _ in self.deepstack_layer_map] + (
            [self.spatial_vision_layer] if self.spatial_target_layers else []
        )
        if any(not -vision.layers_hidden - 1 <= layer <= vision.layers_hidden for layer in sources):
            raise ValueError("Granite 4.0 Vision feature sources must be in-range SigLIP layers")
        if not 0 <= self.image_token_id < self.text_config.vocab:
            raise ValueError("Granite 4.0 Vision image token is outside the decoder vocabulary")
