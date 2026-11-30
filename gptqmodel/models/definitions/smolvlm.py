# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from typing import Dict

from transformers import ProcessorMixin

from ...utils.calibration import batched_conversations
from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from ._vlm_calibration import (
    finalize_conversation_batches,
    pop_conversation_calibration_options,
    split_calibration_dataset,
)
from .llama import LlamaQModel


class SmolVLMQModel(BaseQModel):
    fusable = FusableConfig("smolvlm").merge(LlamaQModel.fusable)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    pre_lm_head_norm_module = "model.text_model.norm"
    rotary_embedding = "model.text_model.rotary_emb"

    module_tree = [
        "model",
        "text_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    require_trust_remote_code = False
    # `SmolVLMProcessor.__init__` in transformers raises without `num2words`, so
    # surface the dependency here instead of failing deep inside the processor.
    require_pkgs = ["num2words"]

    calibration_device_modules = (
        "model.text_model.embed_tokens",
        "model.text_model.norm",
        "model.text_model.rotary_emb",
        "model.vision_model",
        "model.connector",
    )

    def preprocess_dataset(self, sample: Dict) -> Dict:
        return sample

    def load_processor(self) -> ProcessorMixin:
        # BaseQModel already loaded the vendored processor with the normalized
        # tokenizer through this definition's loader.
        return self.processor

    @classmethod
    def prepare_inputs_for_conversations(
        cls,
        processor: ProcessorMixin,
        conversations: list[dict] | list[list[dict]],
    ):
        return processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
            tokenize=True,
        )

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        label = type(self).__name__
        pretokenized, conversations = split_calibration_dataset(calibration_dataset, label=label)
        if pretokenized is not None:
            return super().prepare_dataset(pretokenized, batch_size=batch_size, **kwargs)

        sort, min_length = pop_conversation_calibration_options(kwargs, label=label)
        processor = self.load_processor()
        calib_data = []
        for batch in batched_conversations(conversations, batch_size, process_func=self.preprocess_dataset):
            calib_data.append(self.prepare_inputs_for_conversations(processor, batch))
        del processor
        return finalize_conversation_batches(
            calib_data, sort=sort, min_length=min_length, label=label
        )


__all__ = ["SmolVLMQModel"]
