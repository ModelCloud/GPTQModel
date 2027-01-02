# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 Flash ported causal language model."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.ernie5_5.model import ErnieBackbone
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..runtime import CausalLMOutputWithPast, GenerationMixin, can_return_tuple
from .configuration import Ernie5_5Config


_CALIBRATION_MODELS = ContextVar("ernie5_5_calibration_models", default=())


@dataclass
class ErnieCausalLMOutput(CausalLMOutputWithPast):
    mtp_features: torch.Tensor | None = None


class Ernie5_5ForCausalLM(ErnieBackbone, TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    cache_traits = MODEL_CACHE
    text_traits = PAGED_TEXT
    config_class = Ernie5_5Config
    no_split_modules = ["ErnieDecoderLayer", "ErnieDraftLayer"]
    stateful = True

    output_type = ErnieCausalLMOutput

    def __init__(self, config, *, dtype=None):
        super().__init__(config)
        self.init_backbone(config, dtype=dtype)
        generation = self.generation_config
        generation.do_sample = True
        generation.temperature = 1.0
        generation.top_p = 0.95
        generation.top_k = 0
        generation.bos_token_id = config.bos_token_id
        generation.pad_token_id = config.pad_token_id
        generation.eos_token_id = config.eos_token_id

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
        return self.token_embedding.weight.device

    @property
    def dtype(self):
        return self.token_embedding.weight.dtype

    def get_input_embeddings(self):
        return self.token_embedding

    def get_output_embeddings(self):
        return self.lm_head

    @can_return_tuple
    @torch.no_grad()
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
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            output_mtp_features=output_mtp_features,
        )

    @torch.no_grad()
    def forward_spec(
        self,
        anchor_ids=None,
        main_hidden=None,
        start_pos=0,
        *,
        queries=None,
        cache=None,
        temperature=0.0,
    ):
        if self.is_calibrating():
            raise RuntimeError("ERNIE draft execution is disabled during quantization")
        return self.forward_spec_backbone(
            anchor_ids=anchor_ids,
            main_hidden=main_hidden,
            start_pos=start_pos,
            queries=queries,
            cache=cache,
            temperature=temperature,
        )
