# Copyright 2026 Alibaba Group Holding Limited
# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned released-root Qwen-Drive VLM (not the separate planner).

The upstream wrapper instantiates exactly Qwen3.5 under ``vlm`` and delegates
VQA to it. No planner weights are in the released root safetensors.
"""

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.media_config import ConditionalInputTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from ..runtime import GenerationMixin
from .configuration_qwen_drive import QwenDriveConfig


class QwenDriveForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits()
    text_traits = PAGED_TEXT
    conditional_input_traits = ConditionalInputTraits(decoder_path="vlm")
    config_class = QwenDriveConfig
    base_model_prefix = "vlm"
    # The wrapper adds only the ``vlm`` prefix: mirror the native capabilities.
    attn_features = Qwen3_5ForConditionalGeneration.attn_features - {FEATURE.ATTN_FLEX}
    no_split_modules = Qwen3_5ForConditionalGeneration.no_split_modules
    input_modalities = Qwen3_5ForConditionalGeneration.input_modalities
    _tied_weights_keys = {"vlm.lm_head.weight": "vlm.model.language_model.token_embedding.weight"}
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.vlm = Qwen3_5ForConditionalGeneration(config.vlm_config)
        self.post_init()

    def forward(self, input_ids=None, **kwargs):
        return self.vlm(input_ids=input_ids, **kwargs)

    def generate(self, *args, **kwargs):
        kwargs.setdefault("generation_config", self.generation_config)
        return self.vlm.generate(*args, **kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.vlm.prepare_inputs_for_generation(*args, **kwargs)

    def get_input_embeddings(self):
        return self.vlm.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.vlm.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.vlm.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.vlm.set_output_embeddings(new_embeddings)
