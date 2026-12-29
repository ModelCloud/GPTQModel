# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for monolingual MMS VITS speech synthesis."""

from ..configuration import ModelingConfig


class VitsConfig(ModelingConfig):
    model_type = "vits"
    vocab_size: int = 38
    hidden_size: int = 192
    num_attention_heads: int = 2
    num_hidden_layers: int = 6
    ffn_dim: int = 768
    attribute_map = {"intermediate_size": "ffn_dim"}
    ffn_kernel_size: int = 3
    window_size: int = 4
    use_bias: bool = True
    hidden_act: str = "relu"
    attention_dropout: float = 0.1
    activation_dropout: float = 0.1
    hidden_dropout: float = 0.1
    layerdrop: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    flow_size: int = 192
    spectrogram_bins: int = 513
    prior_encoder_num_flows: int = 4
    prior_encoder_num_wavenet_layers: int = 4
    posterior_encoder_num_wavenet_layers: int = 16
    wavenet_kernel_size: int = 5
    wavenet_dilation_rate: int = 1
    wavenet_dropout: float = 0.0
    use_stochastic_duration_prediction: bool = True
    duration_predictor_dropout: float = 0.5
    duration_predictor_kernel_size: int = 3
    duration_predictor_num_flows: int = 4
    duration_predictor_flow_bins: int = 10
    duration_predictor_tail_bound: float = 5.0
    depth_separable_channels: int = 2
    depth_separable_num_layers: int = 3
    upsample_initial_channel: int = 512
    upsample_kernel_sizes: list[int] | tuple[int, ...] = (16, 16, 4, 4)
    upsample_rates: list[int] | tuple[int, ...] = (8, 8, 2, 2)
    resblock_kernel_sizes: list[int] | tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: list | tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    leaky_relu_slope: float = 0.1
    sampling_rate: int = 16000
    speaking_rate: float = 1.0
    noise_scale: float = 0.667
    noise_scale_duration: float = 0.8
    num_speakers: int = 1
    speaker_embedding_size: int = 0
    pad_token_id: int | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.speakers != 1 or self.speaker_embedding_size != 0:
            raise ValueError("VITS requires a single-speaker checkpoint without speaker conditioning")
        if not self.use_stochastic_duration_prediction or self.depth_separable_channels != 2:
            raise ValueError("VITS requires the two-channel stochastic MMS duration predictor")
        if self.flow_size % 2 or self.hidden_size % self.attention_heads or self.window_size < 1:
            raise ValueError("Invalid VITS flow channels or relative attention geometry")
        if not self.upsample_rates or len(self.upsample_rates) != len(self.upsample_kernel_sizes):
            raise ValueError("Supply one VITS kernel size per upsampling stage")
        if not self.resblock_kernel_sizes or len(self.resblock_kernel_sizes) != len(self.resblock_dilation_sizes):
            raise ValueError("Supply VITS residual kernels with their dilation sequences")
