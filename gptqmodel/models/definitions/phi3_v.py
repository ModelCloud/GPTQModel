# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize only the Phi-3 decoder, leaving CLIP and the image projector dense."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .phi3 import Phi3QModel


def checkpoint_key_for_load(name):
    prefix = "model.vision_embed_tokens."
    if name.startswith(prefix):
        path = name[len(prefix):].removeprefix("img_processor.")
        names = {
            "sub_GN": "image_newline", "glb_GN": "image_separator", "img_projection": "projector",
            "layer_norm1": "input_layernorm", "layer_norm2": "post_attn_layernorm",
            "post_layernorm": "final_layernorm", "fc1": "up", "fc2": "down",
            "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out",
        }
        return "vision_tower." + ".".join(names.get(part, part) for part in path.split("."))
    names = {"embed_tokens": "token_embedding", "qkv_proj": "fused_qkv", "o_proj": "out", "down_proj": "down"}
    return ".".join(names.get(part, part) for part in name.split("."))


class Phi3VQModel(Phi3QModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.phi3_v.modeling.Phi3VConfig",
        model_class="gptqmodel.models.ports.phi3_v.modeling.Phi3VForCausalLM",
        processor_class="gptqmodel.models.ports.phi3_v.processing.Phi3VProcessor",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_trust_remote_code = False
    require_load_processor = True
    calibration_vision_module = "vision_tower"
    calibration_device_modules = ("model.token_embedding", "model.rotary_emb", "vision_tower")
    support_batch_quantize = False
    out_of_model_tensors = {"files": ["preprocessor_config.json", "processor_config.json"]}

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "vision_tower"]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None or not self._checkpoint_declares_processor(model_local_path):
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        # Plain AWQ until multimodal scale replay has been qualified.
        return []
