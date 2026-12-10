# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers import PreTrainedConfig

from ..configuration import ModelingConfig


class Molmo3TextConfig(ModelingConfig):
    model_type = "molmo3_text"
    base_config_key = "text_config"

    def __init__(
        self, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
        num_key_value_heads=8, head_dim=128, vocab_size=152064, hidden_act="silu", rms_norm_eps=1e-6,
        max_position_embeddings=16384, attention_bias=False, attention_dropout=0.0, rope_parameters=None,
        qk_norm_type="qwen3", initializer_range=0.02, use_cache=True, tie_word_embeddings=False, **kwargs,
    ):
        self.hidden_size, self.intermediate_size, self.vocab_size = hidden_size, intermediate_size, vocab_size
        self.num_hidden_layers = num_hidden_layers
        layer_types = kwargs.pop("layer_types", None)
        self.layer_types = ["full_attention"] * num_hidden_layers if layer_types is None else layer_types
        self.num_attention_heads, self.num_key_value_heads = num_attention_heads, num_key_value_heads
        self.head_dim, self.hidden_act, self.rms_norm_eps = head_dim, hidden_act, rms_norm_eps
        self.qk_norm_type = qk_norm_type
        self.attention_bias, self.attention_dropout = attention_bias, attention_dropout
        self.rope_parameters = rope_parameters or {"rope_type": "default", "rope_theta": 5000000.0}
        self.max_position_embeddings, self.initializer_range = max_position_embeddings, initializer_range
        self.use_cache = use_cache
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


class Molmo3VisionConfig(ModelingConfig):
    model_type = "molmo3_vision"
    base_config_key = "vision_config"

    def __init__(
        self, hidden_size=1152, intermediate_size=4304, num_hidden_layers=25, num_attention_heads=16,
        num_key_value_heads=16, head_dim=72, hidden_act="gelu_pytorch_tanh", image_size=None,
        num_position_embeddings=None, num_channels=3, patch_size=14, layer_norm_eps=1e-6,
        attention_bias=True, attention_dropout=0.0, initializer_range=0.02, **kwargs,
    ):
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads, self.num_key_value_heads = num_attention_heads, num_key_value_heads
        self.head_dim, self.hidden_act, self.layer_norm_eps = head_dim, hidden_act, layer_norm_eps
        self.image_size = image_size or [378, 378]
        self.num_channels, self.patch_size = num_channels, patch_size
        height, width = self.image_size
        self.num_position_embeddings = num_position_embeddings or (height // patch_size) * (width // patch_size)
        self.attention_bias, self.attention_dropout = attention_bias, attention_dropout
        self.initializer_range = initializer_range
        super().__init__(**kwargs)


class Molmo3AdapterConfig(ModelingConfig):
    model_type = "molmo3_adapter"
    base_config_key = "adapter_config"

    def __init__(
        self, hidden_size=1152, text_hidden_size=2560, intermediate_size=9728, num_attention_heads=16,
        num_key_value_heads=16, head_dim=72, hidden_act="silu", vision_feature_layer=None, num_pooling_positions=9,
        attention_bias=True, attention_dropout=0.0, mlp_bias=False, initializer_range=0.02, **kwargs,
    ):
        self.hidden_size, self.text_hidden_size, self.intermediate_size = hidden_size, text_hidden_size, intermediate_size
        self.num_attention_heads, self.num_key_value_heads = num_attention_heads, num_key_value_heads
        self.head_dim, self.hidden_act = head_dim, hidden_act
        self.vision_feature_layer = [24, 18] if vision_feature_layer is None else vision_feature_layer
        self.num_pooling_positions = num_pooling_positions
        self.attention_bias, self.attention_dropout, self.mlp_bias = attention_bias, attention_dropout, mlp_bias
        self.initializer_range = initializer_range
        super().__init__(**kwargs)


class Molmo3Config(ModelingConfig):
    model_type = "molmo3"
    attribute_map = {"image_token_id": "image_patch_id", "video_token_id": "image_patch_id"}
    sub_configs = {"text_config": Molmo3TextConfig, "vision_config": Molmo3VisionConfig, "adapter_config": Molmo3AdapterConfig}

    def __init__(
        self, text_config=None, vision_config=None, adapter_config=None, tie_word_embeddings=False,
        image_start_token_id=151936, image_end_token_id=151937, image_patch_id=151938, image_col_id=151939,
        low_res_image_start_token_id=151940, image_low_res_id=151942,
        frame_start_token_id=151943, frame_end_token_id=151944,
        point_patch_id=151950, point_subpatch_id=151951, point_loc_id=151952, seg_mask_id=151953,
        center_patch_id=151954, corresponding_patch_id=151955, point_query_dims=None,
        subpatch_location_size=4, subpatch_hidden_size=512, subpatch_conv_kernel=3,
        mask_diffusion_steps=2, patch_position_embedding_size=512, pointer_rope_theta=50000.0,
        presence_threshold=0.5, rope_parameters=None, initializer_range=0.02, **kwargs,
    ):
        for name, value in (("text_config", text_config), ("vision_config", vision_config), ("adapter_config", adapter_config)):
            setattr(self, name, value if isinstance(value, PreTrainedConfig) else self.sub_configs[name](**(value or {})))
        self.image_start_token_id, self.image_end_token_id = image_start_token_id, image_end_token_id
        self.image_patch_id, self.image_col_id = image_patch_id, image_col_id
        self.low_res_image_start_token_id, self.image_low_res_id = low_res_image_start_token_id, image_low_res_id
        self.frame_start_token_id, self.frame_end_token_id = frame_start_token_id, frame_end_token_id
        self.point_patch_id, self.point_subpatch_id, self.point_loc_id = point_patch_id, point_subpatch_id, point_loc_id
        self.seg_mask_id, self.center_patch_id, self.corresponding_patch_id = seg_mask_id, center_patch_id, corresponding_patch_id
        self.point_query_dims = point_query_dims or [512, 512, 32]
        self.subpatch_location_size, self.subpatch_hidden_size = subpatch_location_size, subpatch_hidden_size
        self.subpatch_conv_kernel, self.mask_diffusion_steps = subpatch_conv_kernel, mask_diffusion_steps
        self.patch_position_embedding_size, self.presence_threshold = patch_position_embedding_size, presence_threshold
        self.initializer_range = initializer_range
        self.patch_rope_theta = (rope_parameters or {}).get("patch_position", {}).get("rope_theta", 10000.0)
        self.pointer_rope_theta = (rope_parameters or {}).get("grounding", {}).get("rope_theta", pointer_rope_theta)
        self.rope_parameters = rope_parameters
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
