# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Moonshine's shared width and independent encoder/decoder attention geometry."""

from ..configuration import ModelingConfig


MIN_WAVEFORM_SAMPLES = 895
SAMPLES_PER_FRAME = 384


class MoonshineTowerConfig(ModelingConfig):
    model_type = "moonshine_tower"
    hidden_size: int = 288
    intermediate_size: int = 1152
    vocab_size: int = 32768
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    pad_head_dim_to_multiple_of: int | None = None
    hidden_act: str = "gelu"
    max_position_embeddings: int = 512
    attention_bias: bool = False
    attention_output_bias: bool | None = None
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    is_causal: bool = False
    use_cache: bool = True
    rope_parameters: dict | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        head_dim, remainder = divmod(self.hidden_size, self.attention_heads)
        if self.head_dim is None:
            if remainder:
                raise ValueError("Invalid Moonshine attention head geometry")
            self.head_dim = head_dim
        self.num_key_value_heads = self.key_value_heads or self.attention_heads
        multiple = self.pad_head_dim_to_multiple_of or 1
        if self.head_dim < 1 or self.attention_heads % self.key_value_heads or multiple < 1:
            raise ValueError("Invalid Moonshine attention head geometry")
        self.head_dim_padding = (-self.head_dim) % multiple
        if self.attention_output_bias is None:
            self.attention_output_bias = self.attention_bias


class MoonshineConfig(ModelingConfig):
    model_type = "moonshine"
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    vocab_size: int = 32768
    hidden_size: int = 288
    intermediate_size: int = 1152
    encoder_num_hidden_layers: int = 6
    decoder_num_hidden_layers: int = 6
    encoder_num_attention_heads: int = 8
    decoder_num_attention_heads: int = 8
    encoder_num_key_value_heads: int | None = None
    decoder_num_key_value_heads: int | None = None
    encoder_hidden_act: str = "gelu"
    decoder_hidden_act: str = "silu"
    pad_head_dim_to_multiple_of: int | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    max_position_embeddings: int = 512
    rope_parameters: dict | None = None
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int | None = None
    decoder_start_token_id: int = 1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.rope_parameters = {
            "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.9,
            **(self.rope_parameters or {}),
        }
        self.encoder = self._tower_config(False)
        self.decoder = self._tower_config(True)

    def _tower_config(self, causal):
        if causal:
            depth, heads, kv_heads, activation = (
                self.decoder_num_hidden_layers, self.decoder_num_attention_heads,
                self.decoder_num_key_value_heads, self.decoder_hidden_act,
            )
        else:
            depth, heads, kv_heads, activation = (
                self.encoder_num_hidden_layers, self.encoder_num_attention_heads,
                self.encoder_num_key_value_heads, self.encoder_hidden_act,
            )
        return MoonshineTowerConfig(
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size, vocab_size=self.vocab,
            num_hidden_layers=depth, num_attention_heads=heads, num_key_value_heads=kv_heads,
            max_position_embeddings=self.max_position_embeddings, rope_parameters=self.rope_parameters.copy(),
            pad_head_dim_to_multiple_of=self.pad_head_dim_to_multiple_of,
            attention_bias=self.attention_bias, attention_dropout=self.attention_dropout, hidden_act=activation,
            initializer_range=self.initializer_range, is_causal=causal, pad_token_id=self.pad_token_id,
            use_cache=self.use_cache,
        )

    def to_dict(self):
        result = super().to_dict()
        result.pop("encoder", None)
        result.pop("decoder", None)
        return result
