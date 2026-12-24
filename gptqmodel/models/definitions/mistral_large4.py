# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ...utils.model import MODALITY, move_to
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MistralLarge4QModel(BaseQModel):
    """Quantize the text decoder while preserving the vision tower and projector."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mistral_large4.MistralLarge4Config",
        model_class=(
            "gptqmodel.models.ports.mistral_large4."
            "MistralLarge4ForConditionalGeneration"
        ),
        processor_class="gptqmodel.models.ports.mistral_large4.MistralLarge4Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    checkpoint_basenames = ("consolidated",)
    fp8_modules_from_checkpoint = True
    require_load_processor = True
    defuser_generic_experts = True
    conversation_calibration = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    dynamic_expert_index = "n_routed_experts"
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    calibration_vision_module = "model.vision_tower"
    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.multi_modal_projector",
    )
    out_of_model_tensors = {"prefixes": ["mtp_dspark"]}
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # AWQ folding depends on shared-indexer replay and cross-layer KV selection,
    # neither of which is qualified for this family.
    fusable = None
    awq_hand_declared_folds = True

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": (
                "kv_a_layernorm:!:nosrc",
                "kv_b_proj:!:nosrc",
                "softmax_scaling:!:nosrc",
                "indexer.k_norm:!:nosrc",
                "indexer.q_input_norm:!:nosrc",
                "indexer.softmax_scaling:!:nosrc",
                "indexer.weights_proj:!:nosrc",
                "indexer.k:!:nosrc",
                # KV-A and KV-B are deliberately preserved in source precision.
                "kv_a_proj_with_mqa:!:nosrc",
                # Q and out are quantized; KV-B is not, so out is subset 1.
                "q:0:q:nosrc",
                "indexer.q:!:nosrc",
                "out:1:o:nosrc",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!:nosrc",),
            "mlp:moe": {
                "router": ("router:!:nosrc",),
                "experts": {
                    "#": (
                        "gate:0:gate",
                        "up:0:up",
                        "down:1:down",
                    ),
                },
                "shared_experts": (
                    "gate:0:gate",
                    "up:0:up",
                    "down:1:down",
                ),
                "": (
                    "gate:0:gate",
                    "up:0:up",
                    "down:1:down",
                ),
            },
        },
    ]

    @staticmethod
    def checkpoint_key_for_load(name):
        from ..ports.mistral_large4.checkpoint import checkpoint_key_for_load

        return checkpoint_key_for_load(name)

    checkpoint_key_for_lazy_load = checkpoint_key_for_load

    def awq_fold_declarations(self, layer):
        return ()

    def update_layer_replay_kwargs_from_output(
        self, layer, layer_output, layer_input_kwargs, target_device
    ):
        if not isinstance(layer_output, tuple) or len(layer_output) < 2:
            return layer_input_kwargs
        topk_indices = layer_output[1]
        if topk_indices is None:
            return layer_input_kwargs
        layer_input_kwargs["prev_topk_indices"] = move_to(
            topk_indices,
            device=target_device,
        )
        return layer_input_kwargs

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        raise NotImplementedError(
            "Mistral-Large-4 AWQ scaling is not qualified: shared KV/indexer "
            "replay and cross-layer selection must be verified first."
        )


__all__ = ["MistralLarge4QModel"]
