# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import ProcessorMixin

from ...utils.audio import process_audio_info
from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from .qwen2 import Qwen2QModel


class Qwen2AudioGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    fusable = FusableConfig("qwen2_audio").merge(Qwen2QModel.fusable)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForPreTraining",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    # The audio tower and projector stay dense; only the Qwen2 text decoder is quantized.
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    require_load_processor = True
    conversation_calibration = True

    calibration_device_modules = (
        "model.audio_tower",
        "model.multi_modal_projector",
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )

    def load_processor(self) -> ProcessorMixin:
        return self.__dict__.get("processor") or type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, batch):
        text = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
        audio_inputs = process_audio_info(batch, use_audio_in_video=False)
        return processor(
            text=text,
            audio=audio_inputs if audio_inputs else None,
            padding=True,
            return_tensors="pt",
        )


__all__ = ["Qwen2AudioGPTQ"]
