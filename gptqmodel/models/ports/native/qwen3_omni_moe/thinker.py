# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 Omni MoE audio-visual thinker."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.qwen3_vl_ops import Qwen3OmniMoeVisionPatchMerger as Qwen3OmniMoeVisionPatchMerger
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import MultimodalMoeBaseModelOutputWithPast, MultimodalMoeCausalLMOutputWithPast
from .._qwen_omni_audio import OmniAudioEncoder
from .._qwen_omni_thinker import OmniThinkerHead, OmniThinkerModel, OmniVisionRotaryAlias
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from ..qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextModel
from .base import Qwen3OmniMoeModelBase, Qwen3OmniMoeModelBaseForConditionalGeneration
from .configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)


class Qwen3OmniMoeVisionEncoder(OmniVisionRotaryAlias, Qwen3VLVisionModel, Qwen3OmniMoeModelBase):
    config_class = Qwen3OmniMoeVisionEncoderConfig

    merger_class = Qwen3OmniMoeVisionPatchMerger
    deepstack_name = "merger_list"

    def __init__(self, config):
        super().__init__(config)
        self._modules = {"merger_list": self.merger_list, **self._modules}


class Qwen3OmniMoeAudioEncoder(OmniAudioEncoder, Qwen3OmniMoeModelBase):
    config_class = Qwen3OmniMoeAudioEncoderConfig


class Qwen3OmniMoeThinkerTextModel(Qwen3VLMoeTextModel, Qwen3OmniMoeModelBase):
    config_class = Qwen3OmniMoeTextConfig


class Qwen3OmniMoeThinkerModel(OmniThinkerModel, Qwen3OmniMoeModelBaseForConditionalGeneration):
    config_class = Qwen3OmniMoeThinkerConfig
    text_class = Qwen3OmniMoeThinkerTextModel
    vision_class = Qwen3OmniMoeVisionEncoder
    audio_class = Qwen3OmniMoeAudioEncoder
    newer = True
    output_class = MultimodalMoeBaseModelOutputWithPast


class Qwen3OmniMoeThinkerForConditionalGeneration(
    OmniThinkerHead, Qwen3OmniMoeModelBaseForConditionalGeneration
):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3OmniMoeThinkerConfig
    composite_class = Qwen3OmniMoeThinkerModel
    output_class = MultimodalMoeCausalLMOutputWithPast
