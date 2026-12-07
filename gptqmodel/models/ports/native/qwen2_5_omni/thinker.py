# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5 Omni audio-visual thinker."""

from torch import nn

from .._qwen2_multimodal import MultimodalTextModel
from .._qwen2_vision import PackedVisionModel, VisionAttention
from .._qwen_omni_audio import OmniAudioEncoder
from .._qwen_omni_thinker import OmniThinkerHead, OmniThinkerModel
from .base import Qwen2_5OmniPreTrainedModel, Qwen2_5OmniPreTrainedModelForConditionalGeneration
from .configuration_qwen2_5_omni import (
    Qwen2_5OmniTextConfig,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniVisionEncoderConfig,
)


class Qwen2_5OmniVisionAttention(VisionAttention):
    def __init__(self, config):
        nn.Module.__init__(self)
        width = config.hidden_size
        self.config = config
        self.num_heads = config.num_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.scaling = (width // self.num_heads) ** -0.5
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)

    def project(self, hidden_states):
        return tuple(
            mod(hidden_states).reshape(hidden_states.size(0), self.num_heads, -1) for mod in (self.q, self.k, self.v)
        )


class Qwen2_5OmniVisionEncoder(PackedVisionModel, Qwen2_5OmniPreTrainedModel):
    @property
    def rotary_pos_emb(self):
        return self.rotary_emb

    def __setattr__(self, name, value):
        super().__setattr__("rotary_emb" if name == "rotary_pos_emb" else name, value)

    config_class = Qwen2_5OmniVisionEncoderConfig

    def __init__(self, config):
        super().__init__(config)
        for block in self.blocks:
            block.attn = Qwen2_5OmniVisionAttention(config)
        self.post_init()


class Qwen2_5OmniAudioEncoder(OmniAudioEncoder, Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniAudioEncoderConfig


class Qwen2_5OmniThinkerTextModel(MultimodalTextModel, Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniTextConfig


class Qwen2_5OmniThinkerModel(OmniThinkerModel, Qwen2_5OmniPreTrainedModelForConditionalGeneration):
    config_class = Qwen2_5OmniThinkerConfig
    text_class = Qwen2_5OmniThinkerTextModel
    vision_class = Qwen2_5OmniVisionEncoder
    audio_class = Qwen2_5OmniAudioEncoder


class Qwen2_5OmniThinkerForConditionalGeneration(OmniThinkerHead, Qwen2_5OmniPreTrainedModelForConditionalGeneration):
    config_class = Qwen2_5OmniThinkerConfig
    composite_class = Qwen2_5OmniThinkerModel
