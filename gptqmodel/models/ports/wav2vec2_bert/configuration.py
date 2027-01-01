# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for Wav2Vec2-BERT acoustic CTC."""

from ..configuration import ModelingConfig


class Wav2Vec2BertConfig(ModelingConfig):
    model_type = "wav2vec2-bert"
    attribute_map = {
        "dropout": "hidden_dropout",
        "activation_function": "hidden_act",
        "init_std": "initializer_range",
        "input_features": "feature_projection_input_dim",
        "position_mode": "position_embeddings_type",
        "relative_left": "left_max_position_embeddings",
        "relative_right": "right_max_position_embeddings",
        "conformer_kernel": "conv_depthwise_kernel_size",
        "adapter_layers": "num_adapter_layers",
        "adapter_kernel": "adapter_kernel_size",
        "adapter_activation": "adapter_act",
        "adapter_dropout": "hidden_dropout",
        "pre_subsampler_mlp": "use_intermediate_ffn_before_adapter",
    }

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    vocab_size: int = 32
    output_hidden_size: int | None = None
    feature_projection_input_dim: int = 160
    position_embeddings_type: str = "relative_key"
    left_max_position_embeddings: int = 64
    right_max_position_embeddings: int = 8
    conv_depthwise_kernel_size: int = 31
    add_adapter: bool = False
    num_adapter_layers: int = 1
    adapter_kernel_size: int = 3
    adapter_stride: int = 2
    adapter_act: str = "relu"
    use_intermediate_ffn_before_adapter: bool = False
    hidden_act: str = "swish"
    hidden_dropout: float = 0.0
    activation_dropout: float = 0.0
    attention_dropout: float = 0.0
    conformer_conv_dropout: float = 0.1
    feat_proj_dropout: float = 0.0
    final_dropout: float = 0.1
    tdnn_dim: list[int] | tuple[int, ...] = (512, 512, 512, 512, 1500)
    tdnn_kernel: list[int] | tuple[int, ...] = (5, 3, 3, 1, 1)
    tdnn_dilation: list[int] | tuple[int, ...] = (1, 2, 3, 1, 1)
    xvector_output_dim: int = 512
    classifier_proj_size: int = 768
    use_weighted_layer_sum: bool = False
    layer_norm_eps: float = 1e-5
    layerdrop: float = 0.1
    initializer_range: float = 0.02
    apply_spec_augment: bool = True
    mask_time_prob: float = 0.05
    mask_feature_prob: float = 0.0
    ctc_loss_reduction: str = "sum"
    ctc_zero_infinity: bool = False
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    use_cache: bool = False
    tie_word_embeddings: bool = False
    is_causal: bool = False

    def __post_init__(self, **kwargs):
        if self.output_hidden_size is None:
            self.output_hidden_size = self.hidden_size
        super().__post_init__(**kwargs)
        if self.position_mode != "relative_key":
            raise ValueError("Wav2Vec2-BERT CTC requires relative-key positions")
        if min(self.hidden_size, self.attn_heads, self.input_features, self.conformer_kernel) <= 0:
            raise ValueError("Wav2Vec2-BERT encoder dimensions must be positive")
        if self.hidden_size % self.attn_heads or min(self.relative_left, self.relative_right) < 0:
            raise ValueError("Invalid Wav2Vec2-BERT attention geometry")
        if self.add_adapter:
            if min(self.adapter_layers, self.adapter_kernel, self.adapter_stride, self.output_hidden_size) <= 0:
                raise ValueError("Wav2Vec2-BERT adapter dimensions must be positive")
            if self.output_hidden_size % self.attn_heads:
                raise ValueError("Wav2Vec2-BERT attention heads must divide the adapter width")
        elif self.pre_subsampler_mlp or self.output_hidden_size != self.hidden_size:
            raise ValueError("Wav2Vec2-BERT requires an adapter to change the acoustic output width or add an MLP")
