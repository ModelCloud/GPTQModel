# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from huggingface_hub.dataclasses import strict

from ..native.parakeet.configuration_parakeet import ParakeetEncoderConfig, ParakeetRNNTConfig


@strict
class NemotronAsrStreamingEncoderConfig(ParakeetEncoderConfig):
    model_type = "nemotron_asr_streaming_encoder"

    num_mel_bins: int = 128
    attention_bias: bool = False
    convolution_bias: bool = False
    scale_input: bool = False
    sliding_window: int = 71
    default_num_lookahead_tokens: int = 13
    supported_num_lookahead_tokens: list[int] | tuple[int, ...] = (13, 6, 1, 0)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        stride = self.subsampling_conv_stride
        factor = self.subsampling_factor
        if stride != 2 or factor < 2 or factor & (factor - 1) or self.subsampling_conv_kernel_size < stride:
            raise ValueError("Nemotron requires a power-of-two subsampling factor with stride two.")
        if self.sliding_window < 1 or not self.supported_num_lookahead_tokens:
            raise ValueError("Nemotron requires a positive cache window and at least one lookahead.")
        if any(value < 0 for value in self.supported_num_lookahead_tokens):
            raise ValueError("Nemotron lookahead values must be nonnegative.")
        self.resolve_lookahead(None)

    def resolve_lookahead(self, lookahead):
        lookahead = self.default_num_lookahead_tokens if lookahead is None else lookahead
        if torch.is_tensor(lookahead):
            values = torch.unique(lookahead)
            if values.numel() != 1:
                raise ValueError("All utterances in a Nemotron batch must share one lookahead.")
            lookahead = values.item()
        if lookahead not in self.supported_num_lookahead_tokens:
            raise ValueError(f"Nemotron lookahead must be one of {self.supported_num_lookahead_tokens}.")
        return lookahead


@strict
class NemotronAsrStreamingConfig(ParakeetRNNTConfig):
    model_type = "nemotron_asr_streaming"
    sub_configs_defaults = {"encoder_config": NemotronAsrStreamingEncoderConfig}

    vocab_size: int = 1025
    pad_token_id: int = 0
    blank_token_id: int = 1024
