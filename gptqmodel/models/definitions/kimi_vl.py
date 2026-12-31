# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi-VL A3B-Instruct definition and quantization ownership."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def kimi_vl_checkpoint_key_for_load(name: str) -> str:
    from ..ports.kimi_vl.checkpoint import checkpoint_key_for_load

    return checkpoint_key_for_load(name)


class KimiVLQModel(BaseQModel):
    """Quantize only the text decoder projections and routed/shared experts."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA


    # The MLA attention, MoE router and multimodal towers have no qualified
    # fusion executor. Keep projection fusion disabled rather than guessing.
    fusable = None

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kimi_vl.configuration_kimi_vl.KimiVLConfig",
        model_class="gptqmodel.models.ports.kimi_vl.modeling_kimi_vl.KimiVLForConditionalGeneration",
        processor_class="gptqmodel.models.ports.kimi_vl.processing_kimi_vl.KimiVLProcessor",
        tokenizer_class="gptqmodel.models.ports.kimi_vl.tokenization_kimi_vl.KimiVLTokenizer",
        checkpoint_key_for_load=kimi_vl_checkpoint_key_for_load,
    )

    require_trust_remote_code = False
    require_load_processor = False
    require_load_tokenizer = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    support_batch_quantize = False
    conversation_calibration = True
    accept_processor_calibration_rows = True
    multimodal_core_required = ("vision_tower", "modality_projector")
    lm_head = "language_model.lm_head"
    pre_lm_head_norm_module = "language_model.model.norm"
    calibration_vision_module = "vision_tower"
    calibration_vision_input_keys = ("pixel_values", "image_grid_hws")
    calibration_device_modules = (
        "vision_tower",
        "modality_projector",
        "language_model.model.token_embedding",
        "language_model.model.rotary_embeddings",
        "language_model.model.norm",
        "language_model.lm_head",
    )

    dynamic_expert_index = "n_routed_experts"
    layer_modules_strict = False
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    awq_groups_from_tree_order = True

    checkpoint_key_for_load = staticmethod(kimi_vl_checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = staticmethod(kimi_vl_checkpoint_key_for_load)

    module_tree = [
        "language_model",
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:q",
                "wkv_a:0:k:v:in=h",
                "kv_a_layernorm:!",
                "wkv_b:1:k:v:in=kv_a",
                "out:2:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_experts": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, conversations):
        if len(conversations) != 1:
            raise ValueError("Kimi-VL requires one conversation per calibration batch")
        return super().prepare_inputs_for_conversations(processor, conversations[0])

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        raise NotImplementedError(
            "Kimi-VL AWQ scale search is unverified: MLA key/value compression, "
            "router ranking and vision/projector boundaries are not qualified for "
            "input-channel folding."
        )


__all__ = ["KimiVLQModel"]
