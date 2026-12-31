# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.omniasr import omniasr_ctc_loader
from .llama import LlamaQModel


class OmniASRQModel(BaseQModel):
    """Quantize the Llama transcription decoder, preserving the acoustic frontend and projector."""
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.omniasr.OmniASRConfig",
        model_class="gptqmodel.models.ports.omniasr.OmniASRForConditionalGeneration",
        processor_class="gptqmodel.models.ports.omniasr.OmniASRProcessor",
    )
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.language_model.token_embedding", "model.language_model.rotary_emb",
        "model.audio_tower", "model.multi_modal_projector",
    )
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]
    module_tree = ["model", "language_model", *LlamaQModel.module_tree[1:]]


class OmniASRCTCQModel(BaseQModel):
    """Quantize the six attention and MLP projections in each acoustic block."""
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA


    loader = omniasr_ctc_loader
    require_load_processor = True
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    lm_head = "ctc_head"
    module_tree = ["model", "audio_tower", "layers", "#", {
        "layer_norm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.model(example["input_values"], padding_mask=example.get("padding_mask"))

    def awq_fold_declarations(self, layer):
        return []
