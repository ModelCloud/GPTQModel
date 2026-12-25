# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for Mistral Large 4."""

from __future__ import annotations

import os

from ...quantization.config import METHOD
from ...utils.hf import INTERNAL_CHECKPOINT_SELECTION_KWARG
from ...utils.model import MODALITY, nested_move_to
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ..ports.mistral_large4.checkpoint import (
    checkpoint_config_needs_fp8_shadow,
    checkpoint_key_for_lazy_load,
    create_checkpoint_shadow,
    fp8_quantization_config,
    mistral_large4_checkpoint_key_for_load,
    mistral_large4_checkpoint_key_for_save,
    remove_checkpoint_shadow,
)


_MODULE_TREE = [
    "model",
    "language_model",
    "layers",
    "#",
    {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": (
            "q:0",
            "kv_a_proj_with_mqa:!",
            "kv_a_layernorm:!:norm",
            "kv_b_proj:!",
            "out:1",
            "softmax_scaling:!",
            "indexer.q:!",
            "indexer.k:!",
            "indexer.k_norm:!:norm",
            "indexer.q_input_norm:!:norm",
            "indexer.weights_proj:!",
            "indexer.softmax_scaling:!",
        ),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("gate:0", "up:0", "down:1"),
        "mlp:moe": {
            "router": ("router:!",),
            "experts": {"#": ("gate:0", "up:0", "down:1")},
            "shared_experts": ("gate:0", "up:0", "down:1"),
            "": ("gate:0", "up:0", "down:1"),
        },
    },
]


class MistralLarge4QModel(BaseQModel):
    """Mistral Large 4 multimodal MLA/MoE model."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mistral_large4.MistralLarge4Config",
        model_class="gptqmodel.models.ports.mistral_large4.MistralLarge4ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.mistral_large4.MistralLarge4Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_trust_remote_code = False
    require_load_processor = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    fp8_modules_from_checkpoint = True
    checkpoint_basenames = ("consolidated",)

    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "n_routed_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    conversation_calibration = True
    chat_template_kwargs = {"processor_kwargs": {"padding": True}}
    calibration_vision_module = "model.vision_tower"
    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.multi_modal_projector",
        "lm_head",
    )

    fusable = None
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = _MODULE_TREE

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return mistral_large4_checkpoint_key_for_load(name)

    checkpoint_key_for_save = staticmethod(mistral_large4_checkpoint_key_for_save)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)

    @classmethod
    def from_pretrained(cls, pretrained_model_id_or_path, quantize_config=None, **kwargs):
        if quantize_config is not None and quantize_config.method == METHOD.AWQ:
            raise NotImplementedError(
                "Mistral Large 4 AWQ scaling is not qualified; use GPTQ or another supported method"
            )
        return super().from_pretrained(
            pretrained_model_id_or_path, quantize_config=quantize_config, **kwargs
        )

    @classmethod
    def from_quantized(cls, model_id_or_path, *args, **kwargs):
        quantize_config = kwargs.get("quantize_config")
        if quantize_config is not None and quantize_config.method == METHOD.AWQ:
            raise NotImplementedError(
                "Mistral Large 4 AWQ scaling is not qualified; use GPTQ or another supported method"
            )
        original = model_id_or_path
        shadow = None
        if isinstance(model_id_or_path, (str, os.PathLike)):
            local_path = os.fspath(model_id_or_path)
            if os.path.isdir(local_path):
                subfolder = kwargs.get("subfolder")
                if checkpoint_config_needs_fp8_shadow(
                    local_path, subfolder=subfolder
                ):
                    payload = fp8_quantization_config(
                        local_path, subfolder=subfolder
                    )
                    shadow = create_checkpoint_shadow(
                        local_path,
                        subfolder=subfolder,
                        quantization_config=payload,
                    )
                    kwargs.pop(INTERNAL_CHECKPOINT_SELECTION_KWARG, None)
                    kwargs.pop("subfolder", None)
                    model_id_or_path = shadow
        try:
            instance = super().from_quantized(model_id_or_path, *args, **kwargs)
        finally:
            remove_checkpoint_shadow(shadow)
        if shadow is not None:
            original_path = str(original)
            instance.model.config.name_or_path = original_path
            instance.model.name_or_path = original_path
            instance.model_local_path = original_path
            instance._checkpoint_repo_path = original_path
        return instance

    def awq_fold_declarations(self, layer):
        del layer
        return []

    def update_layer_replay_kwargs_from_output(
        self,
        layer,
        layer_output,
        layer_input_kwargs,
        target_device,
    ):
        """Carry KV-owner state and the latest full-indexer selection across replayed layers."""

        if isinstance(layer_output, tuple) and len(layer_output) >= 3:
            kv_state = layer_output[1]
            index_state = layer_output[2]
            if isinstance(kv_state, dict):
                layer_input_kwargs["kv_state"] = nested_move_to(
                    kv_state, device=target_device
                )
            if isinstance(index_state, dict):
                layer_input_kwargs["index_state"] = nested_move_to(
                    index_state, device=target_device
                )
        return layer_input_kwargs


__all__ = ["MistralLarge4QModel"]
