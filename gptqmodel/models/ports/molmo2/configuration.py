# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..molmo3.configuration_molmo3 import Molmo3AdapterConfig, Molmo3TextConfig, Molmo3VisionConfig
from ..runtime import ConfigBase


class Molmo2TextConfig(Molmo3TextConfig):
    model_type = "molmo2_text"

    def __init__(
        self, vocab_size=151936, additional_vocab_size=128, rope_parameters=None, rope_theta=5_000_000.0,
        rope_scaling=None, rope_scaling_layers=None, attention_bias=False, qkv_bias=None, rms_norm_eps=1e-6,
        layer_norm_eps=None, qk_norm_type="qwen3", norm_after=False, use_qk_norm=True, **kwargs,
    ):
        if qk_norm_type != "qwen3" or norm_after or not use_qk_norm:
            raise ValueError("Molmo2 requires the pre-norm decoder with per-head Q/K normalization")
        if rope_scaling_layers is not None and set(rope_scaling_layers) != set(range(kwargs.get("num_hidden_layers", 36))):
            raise ValueError("Molmo2 requires a shared rotary policy across text decoder layers")
        if additional_vocab_size < 0:
            raise ValueError("Molmo2 additional vocabulary size must be nonnegative")
        self.additional_vocab_size = additional_vocab_size
        rope_parameters = rope_parameters or ({"rope_theta": rope_theta, **(rope_scaling or {"rope_type": "default"})})
        super().__init__(
            vocab_size=vocab_size, rope_parameters=rope_parameters,
            attention_bias=attention_bias if qkv_bias is None else qkv_bias,
            rms_norm_eps=rms_norm_eps if layer_norm_eps is None else layer_norm_eps,
            qk_norm_type=qk_norm_type, **kwargs,
        )


class Molmo2VisionConfig(Molmo3VisionConfig):
    model_type = "molmo2_vision"

    def __init__(self, num_hidden_layers=25, image_default_input_size=None, image_num_pos=None,
                 image_patch_size=None, image_size=None, num_position_embeddings=None, patch_size=14, **kwargs):
        super().__init__(
            num_hidden_layers=num_hidden_layers, image_size=image_size or image_default_input_size,
            num_position_embeddings=num_position_embeddings or image_num_pos,
            patch_size=patch_size if image_patch_size is None else image_patch_size, **kwargs,
        )


class Molmo2AdapterConfig(Molmo3AdapterConfig):
    model_type = "molmo2_adapter"

    def __init__(self, vision_feature_layer=None, vit_layers=None, **kwargs):
        super().__init__(vision_feature_layer=vision_feature_layer if vit_layers is None else vit_layers, **kwargs)


class Molmo2Config(ModelingConfig):
    model_type = "molmo2"
    attribute_map = {"image_token_id": "image_patch_id", "video_token_id": "image_patch_id"}
    sub_configs = {
        "text_config": Molmo2TextConfig, "vision_config": Molmo2VisionConfig, "adapter_config": Molmo2AdapterConfig,
    }

    def __init__(
        self, text_config=None, vision_config=None, adapter_config=None, vit_config=None,
        image_patch_id=151938, initializer_range=0.02, tie_word_embeddings=False, **kwargs,
    ):
        if tie_word_embeddings:
            raise ValueError("Molmo2 uses independent input and output vocabularies")
        for name, value in (
            ("text_config", text_config), ("vision_config", vision_config or vit_config), ("adapter_config", adapter_config),
        ):
            options = dict(value or {}) if not isinstance(value, ConfigBase) else None
            if options is not None:
                options.pop("model_type", None)
            setattr(self, name, value if options is None else self.sub_configs[name](**options))
        depth = self.vision_config.num_hidden_layers
        layers = self.adapter_config.vision_feature_layer
        if not layers or any(layer < -depth or layer >= depth for layer in layers):
            raise ValueError("Molmo2 adapter layers must select existing vision blocks")
        if vision_config is None and vit_config is not None:
            # Published legacy configs describe the untrimmed ViT. The release
            # stops at the deepest feature layer consumed by the adapter.
            self.adapter_config.vision_feature_layer = [layer % depth for layer in layers]
            self.vision_config.num_hidden_layers = max(self.adapter_config.vision_feature_layer) + 1
        self.image_patch_id = image_patch_id
        self.initializer_range = initializer_range
        super().__init__(tie_word_embeddings=False, **kwargs)
