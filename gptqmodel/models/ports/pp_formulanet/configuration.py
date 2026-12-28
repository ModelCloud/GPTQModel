# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configure the image tower and pre-norm text stack used for formula recognition."""

from ..configuration import ModelingConfig
from ..mbart.configuration import MBartStackConfig
from ..runtime import SubConfigSpec


class PPFormulaNetVisionConfig(ModelingConfig):
    model_type = "pp_formulanet_vision"
    base_config_key = "vision_config"
    attribute_map = {"activation_function": "hidden_act", "intermediate_size": "mlp_dim"}

    hidden_size: int = 768
    output_channels: int = 256
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    image_size: int = 512
    patch_size: int = 16
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    activation_dropout = 0.0
    initializer_range: float = 1e-10
    qkv_bias: bool = True
    use_abs_pos: bool = True
    use_rel_pos: bool = True
    window_size: int = 14
    global_attn_indexes: list[int] | tuple[int, ...] = (2, 5, 8, 11)
    mlp_dim: int = 3072
    post_conv_in_channels: int = 256
    post_conv_mid_channels: int = 512
    post_conv_out_channels: int = 1024
    decoder_hidden_size: int = 512

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.patch_size < 1 or self.image_size < self.patch_size or self.image_size % self.patch_size:
            raise ValueError("PP-FormulaNet image size must be a positive multiple of its patch size")
        if self.attention_heads < 1 or self.hidden_size % self.attention_heads:
            raise ValueError("PP-FormulaNet vision heads must divide the hidden width")
        if self.output_channels != self.post_conv_in_channels:
            raise ValueError("PP-FormulaNet vision neck and projector channel counts must match")


class PPFormulaNetTextConfig(ModelingConfig):
    model_type = "pp_formulanet_text"
    base_config_key = "text_config"
    attribute_map = {
        "hidden_size": "d_model", "intermediate_size": "decoder_ffn_dim",
        "decoder_layers_hidden": "decoder_layers",
    }

    vocab_size: int = 50000
    d_model: int = 512
    decoder_ffn_dim: int = 2048
    decoder_layers: int = 8
    decoder_attention_heads: int = 16
    decoder_layerdrop: float = 0.0
    max_position_embeddings: int = 2560
    activation_function: str = "gelu"
    dropout: float = 0.1
    activation_dropout: float = 0.0
    attention_dropout: float = 0.0
    init_std: float = 0.02
    scale_embedding: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    decoder_start_token_id: int = 2
    forced_eos_token_id: int = 2
    tie_word_embeddings: bool = False
    use_cache: bool = True
    is_encoder_decoder: bool = True

    def to_decoder_config(self):
        return MBartStackConfig(
            hidden_size=self.hidden_size, vocab_size=self.vocab, intermediate_size=self.intermediate_size,
            num_hidden_layers=self.decoder_layers_hidden, num_attention_heads=self.decoder_attention_heads,
            max_position_embeddings=self.max_position_embeddings, layerdrop=self.decoder_layerdrop,
            activation_function=self.activation_function, dropout=self.dropout, activation_dropout=self.activation_dropout,
            attention_dropout=self.attention_dropout, init_std=self.init_std, scale_embedding=self.scale_embedding,
            pad_token_id=self.pad_token_id, use_cache=self.use_cache, is_causal=True,
            attn_implementation=self._attn_implementation,
        )


class PPFormulaNetConfig(ModelingConfig):
    model_type = "pp_formulanet"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(PPFormulaNetTextConfig),
        "vision_config": SubConfigSpec(PPFormulaNetVisionConfig),
    }

    text_config: PPFormulaNetTextConfig | dict | None = None
    vision_config: PPFormulaNetVisionConfig | dict | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        text = self.text_config
        self.pad_token_id = text.pad_token_id
        self.bos_token_id = text.bos_token_id
        self.eos_token_id = text.eos_token_id
        self.decoder_start_token_id = text.decoder_start_token_id
        if self.vision_config.decoder_hidden_size != text.hidden_size:
            raise ValueError("PP-FormulaNet vision projector width must equal its text hidden width")
