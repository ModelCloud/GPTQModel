# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.deepseek_v41.backbone import (
    V41Backbone,
)
from gptqmodel_torch.deepseek_v41.backbone import (
    V41DecoderLayer as V41DecoderLayer,
)
from gptqmodel_torch.deepseek_v41.backbone import (
    V41DraftLayer as V41DraftLayer,
)
from gptqmodel_torch.deepseek_v41.backbone import (
    _draft_config as _draft_config,
)
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import TextTraits

from ..model_entry import TypedModelBase
from ..runtime import CausalLMOutputWithPast, GenerationMixin, can_return_tuple
from .configuration import DeepSeekV41FlashConfig


_CALIBRATION_MODELS = ContextVar("deepseek_v41_calibration_models", default=())


@dataclass
class V41CausalLMOutput(CausalLMOutputWithPast):
    mtp_features: torch.Tensor | None = None


class DeepSeekV41FlashForCausalLM(V41Backbone, TypedModelBase, GenerationMixin):
    # Hugging Face generation lets forward create and return the architecture's cache.
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    cache_traits = MODEL_CACHE
    text_traits = TextTraits(full_prefill=True)
    config_class = DeepSeekV41FlashConfig
    no_split_modules = ["V41DecoderLayer", "V41DraftLayer", "V41VisionTower", "V41Aligner"]
    stateful = True

    backbone_output = V41CausalLMOutput

    def __init__(self, config, *, dtype=None):
        super().__init__(config)
        self.init_backbone(config, dtype=dtype)

    def is_calibrating(self):
        return self in _CALIBRATION_MODELS.get()

    @contextmanager
    def calibration(self):
        token = _CALIBRATION_MODELS.set((*_CALIBRATION_MODELS.get(), self))
        try:
            yield
        finally:
            _CALIBRATION_MODELS.reset(token)

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    @can_return_tuple
    @torch.no_grad()
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        logits_to_keep=0,
        engram_input_ids=None,
        output_mtp_features=False,
    ):
        return self.forward_backbone(input_ids, attention_mask, cache, inputs_embeds, use_cache,
                                     pixel_values, image_grid_thw, logits_to_keep, engram_input_ids, output_mtp_features)
