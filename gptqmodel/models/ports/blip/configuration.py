# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for BLIP paired features, captioning, VQA and retrieval."""

from ..configuration import ModelingConfig


class BlipAttnConfig(ModelingConfig):
    """Shared caption decoder and Q-Former block geometry."""

    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attn_heads <= 0 or self.hidden_size % self.attn_heads:
            raise ValueError("BLIP attention heads must divide the hidden size")


class BlipTextConfig(BlipAttnConfig):
    model_type = "blip_text_model"
    base_config_key = "text_config"

    add_pooling_layer: bool = True
    vocab_size: int = 30524
    encoder_hidden_size: int = 768
    max_position_embeddings: int = 512
    attention_probs_dropout_prob: float = 0.0
    hidden_dropout_prob: float = 0.0
    label_smoothing: float = 0.0
    is_decoder: bool = True
    use_cache: bool = True
    tie_word_embeddings: bool = True
    bos_token_id: int = 30522
    eos_token_id: int = 2
    pad_token_id: int = 0
    sep_token_id: int = 102

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not self.is_decoder:
            raise ValueError("BLIP captioning requires a causal text decoder")


class BlipVisionConfig(ModelingConfig):
    model_type = "blip_vision_model"
    base_config_key = "vision_config"

    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    image_size: int = 384
    patch_size: int = 16
    hidden_act: str = "gelu"
    attention_dropout: float = 0.0
    qkv_bias: bool = True
    layer_norm_eps: float = 1e-5
    initializer_range: float = 1e-10

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attn_heads <= 0 or self.hidden_size % self.attn_heads:
            raise ValueError("BLIP vision attention heads must divide the hidden size")
        if self.patch_size <= 0 or self.image_size < self.patch_size or self.image_size % self.patch_size:
            raise ValueError("BLIP requires a square image size divisible by its patch size")


class BlipConfig(ModelingConfig):
    projection_dim: int = 512
    logit_scale_init_value: float = 2.6592
    image_text_hidden_size: int = 256
    model_type = "blip"
    sub_configs_defaults = {"text_config": BlipTextConfig, "vision_config": BlipVisionConfig}

    text_config: BlipTextConfig | dict | None = None
    vision_config: BlipVisionConfig | dict | None = None
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        supported = {"BlipModel", "BlipForConditionalGeneration", "BlipForImageTextRetrieval", "BlipForQuestionAnswering"}
        if self.architectures and supported.isdisjoint(self.architectures):
            raise ValueError("GPT-QModel supports the BLIP paired feature, captioning, VQA and retrieval checkpoints")
        if "BlipModel" in (self.architectures or ()) and not self.text_config.add_pooling_layer:
            raise ValueError("Paired BLIP features require a text pooler")
        if self.text_config.encoder_hidden_size != self.vision_config.hidden_size:
            raise ValueError("BLIP text cross-attention input width must match the vision tower")
        if "BlipForQuestionAnswering" in (self.architectures or ()) and self.text_config.hidden_size != self.vision_config.hidden_size:
            raise ValueError("BLIP VQA requires equal vision and question widths")
