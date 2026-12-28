# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the released Pix2Struct vision and decoder geometry."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..t5.configuration import T5StackConfig


class Pix2StructTextConfig(T5StackConfig):
    model_type = "pix2struct_text_model"
    attribute_map = {
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
        "attention_head_dim": "d_kv",
        "intermediate_size": "d_ff",
        "activation_function": "dense_act_fn",
        "dropout": "dropout_rate",
    }
    hidden_size: int = 768
    num_heads: int = 12
    num_layers: int = 12
    d_kv: int = 64
    d_ff: int = 2048
    dense_act_fn: str = "gelu_new"
    dropout_rate: float = 0.1
    vocab_size: int = 50244
    is_causal: bool = True
    gated_mlp: bool = True
    use_cache: bool = False
    decoder_start_token_id: int = 0
    pad_token_id: int = 0
    eos_token_id: int = 1


class Pix2StructVisionConfig(T5StackConfig):
    model_type = "pix2struct_vision_model"
    attribute_map = {
        "attention_head_dim": "d_kv",
        "intermediate_size": "d_ff",
        "activation_function": "dense_act_fn",
        "dropout": "dropout_rate",
        "layer_norm_epsilon": "layer_norm_eps",
        "max_position_embeddings": "seq_len",
        "patch_input_size": "patch_embed_hidden_size",
    }
    hidden_size: int = 768
    d_kv: int = 64
    d_ff: int = 2048
    dense_act_fn: str = "gelu_new"
    dropout_rate: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    seq_len: int = 4096
    patch_embed_hidden_size: int = 768
    initializer_range: float = 0.02
    gated_mlp: bool = True


class Pix2StructConfig(ModelingConfig):
    model_type = "pix2struct"
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(Pix2StructVisionConfig),
        "text_config": SubConfigSpec(Pix2StructTextConfig),
    }
    vision_config: Pix2StructVisionConfig | dict | None = None
    text_config: Pix2StructTextConfig | dict | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False
    use_cache: bool | None = None
    initializer_factor: float = 1.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        text = self.text_config
        vision = self.vision_config
        if vision.hidden_size != text.hidden_size:
            raise ValueError("Pix2Struct encoder and decoder must use the same hidden width")
        if min(vision.layers_hidden, text.layers_hidden, vision.patch_input_size, vision.max_position_embeddings) < 1:
            raise ValueError("Pix2Struct layer counts and patch dimensions must be positive")
        text.num_key_value_heads = text.attention_heads
        vision.num_key_value_heads = vision.attention_heads
        self.decoder_start_token_id = text.decoder_start_token_id
        self.pad_token_id = text.pad_token_id
        self.eos_token_id = text.eos_token_id
        if self.use_cache is None:
            self.use_cache = text.use_cache
        vision.initializer_range = self.initializer_range
