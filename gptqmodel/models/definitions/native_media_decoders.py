# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import prepare_vlm_calibration_dataset


class _MediaDecoder(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        return prepare_vlm_calibration_dataset(
            self, calibration_dataset, batch_size=batch_size, options=kwargs, accept_processor_rows=True,
        )

    def awq_fold_declarations(self, layer):
        # Preserve the original activation scales for media-conditioned replay.
        return []


class GotOcr2QModel(_MediaDecoder):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = ["model", "language_model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
        "mlp": ("gate:0", "up:0", "down:1"),
    }]

    def calibration_device_module_paths(self):
        return ("model.vision_tower", "model.multi_modal_projector",
                "model.language_model.token_embedding", "model.language_model.rotary_emb")


class Phi4MultimodalQModel(_MediaDecoder):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION, caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("fused_qkv:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
        "mlp": ("gate_up_proj:0", "down:1"),
    }]

    def calibration_device_module_paths(self):
        return ("model.token_embedding", "model.embed_tokens_extend", "model.rotary_emb")
