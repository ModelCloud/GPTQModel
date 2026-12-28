# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for the Kosmos-2.5 document reader."""

from ..configuration import ModelingConfig
from ..kosmos2.configuration import Kosmos2TextConfig
from ..runtime import SubConfigSpec
from ..t5.configuration import T5StackConfig


class Kosmos25TextConfig(Kosmos2TextConfig):
    model_type = "kosmos_2_5_text_model"
    embed_dim: int = 1536
    ffn_dim: int = 6144
    attention_heads: int = 16
    vocab_size: int = 108481
    max_position_embeddings: int = 4096
    dropout: float = 0.0
    attention_dropout: float = 0.0


class Kosmos25VisionConfig(T5StackConfig):
    model_type = "kosmos_2_5_vision_model"
    base_config_key = "vision_config"
    attribute_map = {
        "attention_head_dim": "head_dim",
        "activation_function": "dense_act_fn",
        "dropout": "dropout_rate",
        "layer_norm_epsilon": "layer_norm_eps",
        "max_position_embeddings": "max_num_patches",
        "patch_input_size": "patch_embed_hidden_size",
    }
    hidden_size: int = 1536
    intermediate_size: int = 3968
    num_attention_heads: int = 24
    num_hidden_layers: int = 18
    head_dim: int = 64
    dense_act_fn: str = "gelu_new"
    dropout_rate: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    max_num_patches: int = 4096
    patch_embed_hidden_size: int = 768
    initializer_range: float = 1e-10
    gated_mlp: bool = True


class Kosmos25Config(ModelingConfig):
    model_type = "kosmos-2.5"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(Kosmos25TextConfig),
        "vision_config": SubConfigSpec(Kosmos25VisionConfig),
    }
    text_config: Kosmos25TextConfig | dict | None = None
    vision_config: Kosmos25VisionConfig | dict | None = None
    latent_query_num: int = 2048
    tie_word_embeddings: bool = True
    is_encoder_decoder: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        text, vision = self.text_config, self.vision_config
        if text.add_cross_attention or self.latent_query_num < 1:
            raise ValueError("Kosmos-2.5 uses positive image latent slots with a self-attention decoder")
        if min(text.layers_hidden, vision.layers_hidden, vision.patch_input_size, vision.max_position_embeddings) < 1:
            raise ValueError("Kosmos-2.5 needs nonempty text and vision stacks with positive patch dimensions")
        self.bos_token_id = text.bos_token_id
        self.pad_token_id = text.pad_token_id
        self.eos_token_id = text.eos_token_id
