# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ..ports.step5.checkpoint import step5_checkpoint_key_for_load


class Step5TextQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.step5.configuration_step5.Step5TextConfig",
        model_class="gptqmodel.models.ports.step5.modeling_step5.Step5ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=step5_checkpoint_key_for_load,
    )

    checkpoint_key_for_load = staticmethod(step5_checkpoint_key_for_load)

    require_trust_remote_code = False
    require_load_processor = False
    fusable = None
    layer_modules_strict = False
    dynamic_expert_index = "experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"
    modality = [MODALITY.TEXT]

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        text_config = getattr(config, "text_config", config)
        count = text_config.num_nextn_predict_layers
        if not count:
            return None
        start = text_config.num_hidden_layers
        return {"prefixes": [f"model.layers.{index}" for index in range(start, start + count)]}

    def awq_fold_declarations(self, layer):
        return []

    def _declared_layer_types(self):
        # Layer-local masks use the captured padding mask. The model sends
        # every rotary pattern through the first-layer capture.
        return None

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q_norm:!:norm",
                "k_norm:!:norm",
                "q:0",
                "k:0",
                "v:0",
                "gate:!",
                "out:1",
                "indexer.q:!",
                "indexer.k:!",
                "indexer.z:!",
                "indexer.w:!",
                "indexer.q_norm:!:norm",
                "indexer.k_norm:!:norm",
                "ssmax_s:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


class Step5VLQModel(Step5TextQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.step5.configuration_step5.Step5Config",
        model_class="gptqmodel.models.ports.step5.modeling_step5.Step5ForConditionalGeneration",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=step5_checkpoint_key_for_load,
    )

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_device_modules = (
        "model.token_embedding",
        "model.final_layernorm",
        "model.rotary_emb",
        "vision_model",
        "modality_projector",
    )

    @classmethod
    def get_base_modules(cls, model):
        return [
            "model.token_embedding",
            "model.final_layernorm",
            "model.rotary_emb",
            "vision_model",
            "modality_projector",
            "lm_head",
        ]


__all__ = ["Step5TextQModel", "Step5VLQModel"]
