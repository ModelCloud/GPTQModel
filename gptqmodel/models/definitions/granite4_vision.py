# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Granite 4.0 Vision's language decoder with vision conditioning."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .llava import LlavaQModel


def checkpoint_key(name):
    from ..ports.granite4_vision.modeling import checkpoint_key as translate

    return translate(name)


class Granite4VisionQModel(LlavaQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.granite4_vision.configuration.Granite4VisionConfig",
        model_class="gptqmodel.models.ports.granite4_vision.modeling.Granite4VisionForConditionalGeneration",
        processor_class="gptqmodel.models.ports.granite4_vision.processing.Granite4VisionProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    checkpoint_auxiliary_files = ("adapter_config.json", "adapter_model.safetensors")
    warn_missing_checkpoint_auxiliary_files = False
    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.layerwise_projectors",
        "model.spatial_projectors",
    )
    accept_processor_calibration_rows = True
    fusable = None
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("fused_gate_up:0", "down:1"),
        },
    ]

    def after_model_load(self, model, load_quantized_model):
        if self.model_local_path is not None and model.config.has_vision_adapter:
            from ..ports.granite4_vision.adapter import load_adapter_from_directory

            load_adapter_from_directory(model, self.model_local_path)
        return model

    def awq_fold_declarations(self, layer):
        return []
