# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader
from .llama import LlamaQModel


class OmniASRQModel(BaseQModel):
    """Quantize the Llama transcription decoder, preserving the acoustic frontend and projector."""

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
        "model.language_model.embed_tokens", "model.language_model.rotary_emb",
        "model.audio_tower", "model.multi_modal_projector",
    )
    awq_scale_optimize_shape_dependent_modules = ["self_attn.o_proj"]
    module_tree = ["model", "language_model", *LlamaQModel.module_tree[1:]]
