# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Config for Moonshine Streaming's asymmetric encoder and decoder."""

from ..moonshine.configuration import MoonshineTowerConfig
from ..runtime import SubConfigSpec


class MoonshineStreamingEncoderConfig(MoonshineTowerConfig):
    model_type = "moonshine_streaming_encoder"
    hidden_size: int = 320
    intermediate_size: int = 1280
    sample_rate: int = 16000
    frame_ms: float = 5.0
    sliding_windows: list | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.frame_length = round(self.sample_rate * self.frame_ms / 1000)
        if self.frame_length < 1:
            raise ValueError("Moonshine Streaming requires positive samples per frame")
        if self.sliding_windows is None:
            self.sliding_windows = [
                [16, 4 if min(index, self.layers_hidden - index - 1) < 2 else 0]
                for index in range(self.layers_hidden)
            ]
        if len(self.sliding_windows) != self.layers_hidden or any(
            len(window) != 2 or window[0] < 1 or window[1] < 0 for window in self.sliding_windows
        ):
            raise ValueError("Supply one valid Moonshine Streaming attention window per encoder layer")


class MoonshineStreamingConfig(MoonshineTowerConfig):
    model_type = "moonshine_streaming"
    sub_configs_defaults = {"encoder_config": SubConfigSpec(MoonshineStreamingEncoderConfig)}
    encoder_config: MoonshineStreamingEncoderConfig | dict | None = None
    is_encoder_decoder: bool = True
    is_causal: bool = True
    hidden_size: int = 320
    intermediate_size: int = 1280
    hidden_act: str = "silu"
    max_position_embeddings: int = 4096
    attention_output_bias: bool = False
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    decoder_start_token_id: int = 1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.rope_parameters = {
            "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.8,
            **(self.rope_parameters or {}),
        }
