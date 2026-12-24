# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned ERNIE 5.5 Flash causal language model."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from gptqmodel_torch.ernie5_5.attention import (
    ErnieCache,
    ErnieDraftAttention,
    ErnieHcaAttention,
    ErnieMlaAttention,
)
from gptqmodel_torch.ernie5_5.backbone import (
    ErnieBackbone,
)

from ..model_entry import TypedPreTrainedModel
from ..runtime import CausalLMOutputWithPast, GenerationMixin, can_return_tuple, deprecate_kwarg
from .configuration import Ernie5_5Config


_CALIBRATION_MODELS = ContextVar("ernie5_5_calibration_models", default=())


@dataclass
class ErnieCausalLMOutput(CausalLMOutputWithPast):
    mtp_features: torch.Tensor | None = None


class Ernie5_5ForCausalLM(ErnieBackbone, TypedPreTrainedModel, GenerationMixin):
    config_class = Ernie5_5Config
    _no_split_modules = ["ErnieDecoderLayer", "ErnieDraftLayer"]
    _is_stateful = True
    backbone_output = ErnieCausalLMOutput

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

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    @can_return_tuple
    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        logits_to_keep=0,
        output_mtp_features=False,
    ):
        return self.forward_backbone(
            input_ids,
            attention_mask,
            cache,
            inputs_embeds,
            use_cache,
            logits_to_keep,
            output_mtp_features,
        )

    def initialize_engram(self, tokenizer):
        del tokenizer


__all__ = [
    "Ernie5_5ForCausalLM",
    "ErnieCausalLMOutput",
    "ErnieCache",
    "ErnieDraftAttention",
    "ErnieHcaAttention",
    "ErnieMlaAttention",
]
