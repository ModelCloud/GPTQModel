# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for the Wav2Vec2 acoustic encoder and task heads."""

from ..configuration import ModelingConfig


class Wav2Vec2Config(ModelingConfig):
    model_type = "wav2vec2"
    attribute_map = {
        "dropout": "hidden_dropout",
        "activation_function": "hidden_act",
        "init_std": "initializer_range",
        "position_kernel": "num_conv_pos_embeddings",
        "position_groups": "num_conv_pos_embedding_groups",
    }
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    vocab_size: int = 32
    classifier_proj_size: int = 256
    use_weighted_layer_sum: bool = False
    conv_dim: list[int] | tuple[int, ...] = (512,) * 7
    conv_kernel: list[int] | tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_stride: list[int] | tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    conv_bias: bool = False
    feat_extract_norm: str = "group"
    feat_extract_activation: str = "gelu"
    feat_proj_layer_norm: bool = True
    feat_proj_dropout: float = 0.0
    activation_dropout: float = 0.1
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    final_dropout: float = 0.1
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    layerdrop: float = 0.1
    use_weighted_layer_sum: bool = False
    tdnn_dim: list[int] | tuple[int, ...] = (512, 512, 512, 512, 1500)
    tdnn_kernel: list[int] | tuple[int, ...] = (5, 3, 3, 1, 1)
    tdnn_dilation: list[int] | tuple[int, ...] = (1, 2, 3, 1, 1)
    xvector_output_dim: int = 512
    initializer_range: float = 0.02
    num_conv_pos_embeddings: int = 128
    num_conv_pos_embedding_groups: int = 16
    do_stable_layer_norm: bool = False
    apply_spec_augment: bool = True
    mask_time_prob: float = 0.05
    mask_feature_prob: float = 0.0
    ctc_loss_reduction: str = "sum"
    ctc_zero_infinity: bool = False
    add_adapter: bool = False
    adapter_attn_dim: int | None = None
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    use_cache: bool = False
    tie_word_embeddings: bool = False

    @property
    def feature_norm_eps(self):
        return self.layer_norm_eps

    @property
    def feature_projection_norm_eps(self):
        return self.layer_norm_eps

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not self.conv_dim or len({len(self.conv_dim), len(self.conv_kernel), len(self.conv_stride)}) != 1:
            raise ValueError("Wav2Vec2 convolution widths, kernels, and strides must describe the same nonempty stack")
        if min(*self.conv_dim, *self.conv_kernel, *self.conv_stride) <= 0:
            raise ValueError("Wav2Vec2 convolution dimensions must be positive")
        if self.feat_extract_norm not in {"group", "layer"}:
            raise ValueError("Wav2Vec2 feature normalization must be 'group' or 'layer'")
        if self.add_adapter or self.adapter_attn_dim is not None:
            raise ValueError("Wav2Vec2 CTC currently supports checkpoints without acoustic adapters")
