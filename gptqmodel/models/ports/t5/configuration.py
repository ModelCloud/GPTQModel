# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for T5 text-to-text models."""

from ..configuration import ModelingConfig


class T5StackConfig(ModelingConfig):
    model_type = "t5_stack"
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    vocab_size: int = 32128
    attention_head_dim: int = 64
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    relative_attention_per_layer: bool = False
    layer_norm_epsilon: float = 1e-6
    initializer_factor: float = 1.0
    dropout: float = 0.1
    activation_function: str = "relu"
    gated_mlp: bool = False
    is_causal: bool = False
    use_cache: bool = True


class T5Config(ModelingConfig):
    model_type = "t5"
    _relative_attention_per_layer = False
    _stack_config_class = T5StackConfig
    attribute_map = {
        "hidden_size": "d_model", "intermediate_size": "d_ff", "head_dim": "d_kv",
        "num_attention_heads": "num_heads", "num_hidden_layers": "num_layers",
    }
    vocab_size: int = 32128
    d_model: int = 512
    d_ff: int = 2048
    d_kv: int = 64
    num_heads: int = 8
    num_layers: int = 6
    num_decoder_layers: int | None = None
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    dropout_rate: float = 0.1
    classifier_dropout: float = 0.0
    layer_norm_epsilon: float = 1e-6
    initializer_factor: float = 1.0
    feed_forward_proj: str = "relu"
    dense_act_fn: str | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    scale_decoder_outputs: bool | None = None
    use_cache: bool = True
    bos_token_id: int | None = None
    pad_token_id: int = 0
    eos_token_id: int = 1
    decoder_start_token_id: int = 0

    def __post_init__(self, **kwargs):
        # Older checkpoints used the tying flag for scaling. Resolve it before
        # the loader checks whether a separate output table was actually saved.
        if self.scale_decoder_outputs is None:
            self.scale_decoder_outputs = self.tie_word_embeddings
        super().__post_init__(**kwargs)
        if self.architectures in (
            ["T5EncoderModel"], ["MT5EncoderModel"], ["UMT5EncoderModel"],
            ["T5ForTokenClassification"], ["MT5ForTokenClassification"], ["UMT5ForTokenClassification"],
        ):
            self.is_encoder_decoder = False
            self.use_cache = False
        buckets = self.relative_attention_num_buckets
        if buckets < 4 or buckets % 2 or self.relative_attention_max_distance <= buckets // 2:
            raise ValueError("Invalid T5 relative attention bucket geometry")
        gated = self.feed_forward_proj.startswith("gated-")
        activation = self.feed_forward_proj.removeprefix("gated-")
        if self.feed_forward_proj == "gated-gelu":
            activation = "gelu_new"
        if self.dense_act_fn is not None:
            activation = self.dense_act_fn
        if self.decoder_layers is None:
            self.decoder_layers = self.layers_hidden
        self.num_key_value_heads = self.attn_heads
        if min(self.hidden_size, self.head_dim, self.intermediate_size, self.attn_heads,
               self.layers_hidden, self.decoder_layers) < 1:
            raise ValueError("T5 stack dimensions and layer counts must be positive")
        common = {
            "hidden_size": self.hidden_size, "intermediate_size": self.intermediate_size,
            "attention_head_dim": self.head_dim, "num_attention_heads": self.attn_heads,
            "num_key_value_heads": self.attn_heads, "vocab_size": self.vocab,
            "relative_attention_num_buckets": buckets,
            "relative_attention_max_distance": self.relative_attention_max_distance,
            "relative_attention_per_layer": self._relative_attention_per_layer,
            "layer_norm_epsilon": self.layer_norm_epsilon, "initializer_factor": self.initializer_factor,
            "dropout": self.dropout_rate, "activation_function": activation,
            "gated_mlp": gated, "pad_token_id": self.pad_token_id, "use_cache": self.use_cache,
        }
        self.encoder = self._build_encoder_config(common)
        self.decoder = self._stack_config_class(**common, num_hidden_layers=self.decoder_layers, is_causal=True)

    def _build_encoder_config(self, fields):
        return self._stack_config_class(**fields, num_hidden_layers=self.layers_hidden)

    def to_dict(self):
        serialized = super().to_dict()
        serialized.pop("encoder", None)
        serialized.pop("decoder", None)
        return serialized


class MT5Config(T5Config):
    model_type = "mt5"
    vocab_size: int = 250112
    d_ff: int = 1024
    num_heads: int = 6
    num_layers: int = 8
    feed_forward_proj: str = "gated-gelu"


class UMT5Config(MT5Config):
    model_type = "umt5"
    _relative_attention_per_layer = True
