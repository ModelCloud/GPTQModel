# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for Mistral Large 4."""

from __future__ import annotations

from gptqmodel import capabilities as caps

from ...quantization.config import METHOD
from ...utils.model import MODALITY, nested_move_to
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ..ports.mistral_large4.checkpoint import (
    CHECKPOINT_BASENAMES,
    IGNORED_PREFIXES,
    checkpoint_key_for_lazy_load,
    mistral_large4_checkpoint_key_for_load,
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
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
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
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA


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
    checkpoint_basenames = CHECKPOINT_BASENAMES
    out_of_model_tensors = {"prefixes": list(IGNORED_PREFIXES)}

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

    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)

    @classmethod
    def _load_source(cls, src, quantize_config=None, *args, **kwargs):
        if quantize_config is not None and quantize_config.method == METHOD.AWQ:
            raise NotImplementedError(
                "Mistral Large 4 AWQ scaling is not qualified; use GPTQ or another supported method"
            )
        return super()._load_source(
            src, quantize_config, *args, **kwargs
        )

    @classmethod
    def _load_quantized_checkpoint_config(cls, checkpoint_dir, config, **kwargs):
        metadata = getattr(config, "quantization_config", None)
        if isinstance(metadata, dict) and metadata.get("quant_method") == "fp8":
            # The typed config can derive FP8 metadata from the local shard headers.
            kwargs["_checkpoint_quantization_metadata"] = metadata
        quantize_config = super()._load_quantized_checkpoint_config(checkpoint_dir, config, **kwargs)
        if quantize_config.method == METHOD.AWQ:
            raise NotImplementedError(
                "Mistral Large 4 AWQ scaling is not qualified; use GPTQ or another supported method"
            )
        return quantize_config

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
