# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5 Omni audio-visual thinker."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from .._qwen2_multimodal import MultimodalTextModel
from .._qwen2_vision import PackedVisionModel, VisionAttn
from .._qwen_omni_audio import OmniAudioEncoder
from .._qwen_omni_thinker import OmniThinkerHead, OmniThinkerModel, OmniVisionRotaryAlias
from .base import Qwen2_5OmniModelBase, Qwen2_5OmniModelBaseForConditionalGeneration
from .configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniTextConfig,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniVisionEncoderConfig,
)


class Qwen2_5OmniVisionAttn(VisionAttn):
    def __init__(self, config):
        nn.Module.__init__(self)
        width = config.hidden_size
        self.config = config
        self.attn_heads = config.attn_heads
        self.kv_groups = 1
        self.is_causal = False
        self.scaling = (width // self.attn_heads) ** -0.5
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)

    def project(self, hidden_states):
        return tuple(
            mod(hidden_states).reshape(hidden_states.size(0), self.attn_heads, -1) for mod in (self.q, self.k, self.v)
        )


class Qwen2_5OmniVisionEncoder(OmniVisionRotaryAlias, PackedVisionModel, Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniVisionEncoderConfig

    def __init__(self, config):
        super().__init__(config)
        for block in self.blocks:
            block.self_attn = Qwen2_5OmniVisionAttn(config)
        self.post_init()


class Qwen2_5OmniAudioEncoder(OmniAudioEncoder, Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniAudioEncoderConfig


class Qwen2_5OmniThinkerTextModel(MultimodalTextModel, Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniTextConfig


class Qwen2_5OmniThinkerModel(OmniThinkerModel, Qwen2_5OmniModelBaseForConditionalGeneration):
    config_class = Qwen2_5OmniThinkerConfig
    text_class = Qwen2_5OmniThinkerTextModel
    vision_class = Qwen2_5OmniVisionEncoder
    audio_class = Qwen2_5OmniAudioEncoder


class Qwen2_5OmniThinkerForConditionalGeneration(OmniThinkerHead, Qwen2_5OmniModelBaseForConditionalGeneration):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen2_5OmniThinkerConfig
    composite_class = Qwen2_5OmniThinkerModel
