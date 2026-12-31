# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ...utils.torch import CPU
from ..local import LocalModelLoader
from ..ports.interns2_mobius.checkpoint_keys import checkpoint_key_for_load
from .base_qwen3_vl import BaseQwen3VLGPTQ


_LAYER_MODULES = {
    "input_layernorm": ("input_layernorm:!",),
    "self_attn": (
        "q_norm:!",
        "q:0:in=x",
        "k_norm:!",
        "k:0:in=x",
        "v:0:in=x",
        "out:1",
    ),
    "linear_attn": (
        "norm:!",
        "conv1d:!",
        "in_proj_qkv:0:in=x",
        "in_proj_z:1:in=x",
        "in_proj_b:!:1",
        "in_proj_a:!:1",
        "out_proj:2",
    ),
    "post_attn_layernorm": ("post_attn_layernorm:!",),
    "mlp": {
        "shared_expert_gate": ("shared_expert_gate:!",),
        "shared_expert": ("gate:0:in=x", "up:0:in=x", "down:1"),
    },
}

_BANK_MODULES = {
    "router": ("router:!",),
    "experts": ("experts:!",),
}

_VISION_MODULES = {
    "patch_embedding": ("patch_embedding:!",),
    "position_embedding": ("position_embedding:!",),
    "blocks": ("blocks:!",),
    "merger": ("merger:!",),
}


class InternS2MobiusQModel(BaseQwen3VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.interns2_mobius.configuration_interns2_mobius.InternS2MobiusConfig",
        model_class="gptqmodel.models.ports.interns2_mobius.modeling_interns2_mobius.InternS2MobiusForConditionalGeneration",
        processor_class="gptqmodel.models.ports.interns2_mobius.processing_interns2_mobius.InternS2MobiusProcessor",
        tokenizer_class="gptqmodel.models.ports.interns2_mobius.tokenization_interns2_mobius.InternS1Tokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )

    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load

    # ``checkpoint_key_for_load`` resolves both tensor and module paths.
    lazy_checkpoint_aliases = ()

    # Repeated banks and parallel consumers make norm folding unsafe.
    awq_hand_declared_folds = True

    # This port has no DeepStack residual to replay into decoder layers.
    replay_outer_kwargs = ()

    fusable = None

    require_load_processor = True

    layer_modules_strict = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]

    out_of_model_tensors = {"prefixes": ["mtp"]}

    pre_lm_head_norm_module = [
        "model.language_model.norm",
        "model.norm",
    ]

    rotary_embedding = "model.language_model.rotary_emb"

    # Bank and vision containers are declared as non-quantized owners so they
    # are accounted for without being quantized as decoder layers.
    multimodal_core_required = ()
    multimodal_core_replaces_base_modules = False

    module_tree = [
        ["model", "language_model", "layers", "#", _LAYER_MODULES],
        ["model", "layers", "#", _LAYER_MODULES],
        ["model", "language_model", "meta_mlp", "#", _BANK_MODULES],
        ["model", "meta_mlp", "#", _BANK_MODULES],
        ["model", "visual", "#", _VISION_MODULES],
    ]

    def awq_fold_declarations(self, layer):
        return ()

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        captured = super().capture_first_layer_input_kwargs(args, kwargs, batch_device, layer_input_kwargs)
        captured.pop("bank", None)
        return captured

    def _build_layer_type_attn_mask(self, text_config, layer_type, hidden_states, raw_attention_mask, position_ids):
        if layer_type == "linear_attention":
            from ..ports.interns2_mobius.modeling_interns2_mobius import _create_linear_mask

            return _create_linear_mask(raw_attention_mask, hidden_states, cache=None)
        return super()._build_layer_type_attn_mask(
            text_config, layer_type, hidden_states, raw_attention_mask, position_ids
        )

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        from ..ports.interns2_mobius.modeling_interns2_mobius import InternS2MobiusDecoderLayer

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer, layer_input, additional_inputs, target_device
        )
        if isinstance(layer, InternS2MobiusDecoderLayer) and layer.routed:
            decoder = self.model.get_decoder()
            bank = decoder.bank_for_layer(layer)
            with self._checkpoint_source_lock:
                if any(parameter.is_meta for parameter in bank.parameters()):
                    # Each decoder replica can read the same dense bank without
                    # moving its weights between replay devices.
                    bank = self.shell_module_materialize(bank, CPU)
            additional_inputs["bank"] = bank
        return additional_inputs

    @classmethod
    def extract_layers_node(cls):
        # Banks and the vision tower are not decoder stacks; their owners are
        # declared in the module plan as non-quantized and must not be
        # traversed as layers.
        return [
            "model.language_model.layers",
            "model.layers",
        ]

    def calibration_device_module_paths(self):
        model = self.model
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            paths = [
                "model.language_model.token_embedding",
                "model.language_model.rotary_emb",
            ]
            if model.model.visual is not None:
                paths.append("model.visual")
            return tuple(paths)
        return ("model.token_embedding", "model.rotary_emb")
