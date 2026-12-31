# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps
from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .minicpmv_4_6 import MiniCPMV4_6QModel


class MiniCPMV4_7QModel(MiniCPMV4_6QModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpmv4_7.configuration.MiniCPMV4_7Config",
        model_class="gptqmodel.models.ports.minicpmv4_7.modeling.MiniCPMV4_7ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    fusable = None
    accept_processor_calibration_rows = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]

    @staticmethod
    def dense_export_key(name):
        if name.startswith("model.vision_tower."):
            prefix, leaf, slot = name.rsplit(".", 2)
            leaf = {
                "input_layernorm": "layer_norm1",
                "post_attn_layernorm": "layer_norm2",
                "final_layernorm": "post_layernorm",
                "up": "fc1",
                "down": "fc2",
                "out": "out_proj",
            }.get(leaf, leaf)
            return default_checkpoint_attn_key(f"{prefix}.{leaf}.{slot}")
        return default_checkpoint_leaf(default_checkpoint_attn_key(name))

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, conversations):
        if conversations and isinstance(conversations[0], dict):
            conversations = [conversations]
        return processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        )

    def awq_fold_declarations(self, module):
        return []
