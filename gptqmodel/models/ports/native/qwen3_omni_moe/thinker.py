# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 Omni MoE audio-visual thinker."""
from torch import nn
from transformers.modeling_outputs import MultimodalMoeBaseModelOutputWithPast, MultimodalMoeCausalLMOutputWithPast

from .._qwen_omni_audio import OmniAudioEncoder
from .._qwen_omni_thinker import OmniThinkerHead, OmniThinkerModel
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from ..qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextModel, Qwen3VLMoePreTrainedModel
from .configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig, Qwen3OmniMoeThinkerConfig, Qwen3OmniMoeVisionEncoderConfig, Qwen3OmniMoeAudioEncoderConfig


class Qwen3OmniMoeVisionPatchMerger(nn.Module):
    def __init__(self, config, post=False):
        super().__init__()
        merged = config.hidden_size * config.spatial_merge_size**2
        self.ln_q = nn.LayerNorm(merged if post else config.hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, config.out_hidden_size))

    def forward(self, x):
        x = self.ln_q(x.reshape(-1, self.ln_q.normalized_shape[0]))
        return self.mlp(x.reshape(-1, self.mlp[0].in_features))


class Qwen3OmniMoeVisionEncoder(Qwen3VLVisionModel, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeVisionEncoderConfig

    def __init__(self, config):
        super().__init__(config)
        del self.deepstack_merger_list
        self.merger_list = nn.ModuleList(Qwen3OmniMoeVisionPatchMerger(config, True) for _ in self.deepstack_visual_indexes)
        self._modules = {"merger_list": self.merger_list, **self._modules}
        self.merger = Qwen3OmniMoeVisionPatchMerger(config)
        self.post_init()

    def __getattr__(self, name):
        if name == "deepstack_merger_list" and "merger_list" in self._modules:
            return self.merger_list
        return super().__getattr__(name)


class Qwen3OmniMoeAudioEncoder(OmniAudioEncoder):
    config_class = Qwen3OmniMoeAudioEncoderConfig


class Qwen3OmniMoeThinkerTextModel(Qwen3VLMoeTextModel):
    config_class = Qwen3OmniMoeTextConfig


class Qwen3OmniMoeThinkerModel(OmniThinkerModel, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeThinkerConfig
    text_class = Qwen3OmniMoeThinkerTextModel
    vision_class = Qwen3OmniMoeVisionEncoder
    audio_class = Qwen3OmniMoeAudioEncoder
    newer = True
    output_class = MultimodalMoeBaseModelOutputWithPast


class Qwen3OmniMoeThinkerForConditionalGeneration(OmniThinkerHead, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeThinkerConfig
    composite_class = Qwen3OmniMoeThinkerModel
    output_class = MultimodalMoeCausalLMOutputWithPast
