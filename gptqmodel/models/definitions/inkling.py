# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from typing import Any, Dict

import torch

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import create_causal_mask, create_sliding_window_causal_mask

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class InklingMMQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("inkling_mm_model").merge(LlamaFusableConfig(), profiles=("qkv",))

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForMultimodalLM",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"reasoning_effort": "medium", "padding": True}
    require_trust_remote_code = False
    layer_modules_strict = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    dynamic_expert_index = "n_routed_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    pre_lm_head_norm_module = "model.language_model.norm"

    # GQA output shapes differ across the attention projections. AWQ should
    # optimize the output projection against its actual attention input.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "r_proj:0",
                "q_norm:!",
                "k_norm:!",
                "out:1",
                "k_sconv.conv1d:!:nosrc",
                "v_sconv.conv1d:!:nosrc",
                "rel_logits_proj:!:nosrc",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
            "mlp:moe:!": {
                # Inkling's first decoder blocks use a dense MLP.
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("shared_experts:!:nosrc",),
            },
            "attn_sconv": ("conv1d:!:nosrc",),
            "mlp_sconv": ("conv1d:!:nosrc",),
        },
    ]

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.vision_tower",
        "model.audio_tower",
    )

    def move_input_capture_example(
        self,
        example: Dict[str, Any],
        data_device: torch.device,
    ) -> Dict[str, Any]:
        example = super().move_input_capture_example(example, data_device)
        pixel_values = example.get("pixel_values")
        if not torch.is_tensor(pixel_values) or not pixel_values.is_floating_point():
            return example

        first_parameter = next(self.model.model.vision_tower.parameters(), None)
        if first_parameter is not None:
            example["pixel_values"] = pixel_values.to(
                device=first_parameter.device,
                dtype=first_parameter.dtype,
            )
        return example

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        additional_inputs = super().prepare_layer_replay_kwargs(
            layer,
            layer_input,
            additional_inputs,
            target_device,
        )
        if not layer_input or not torch.is_tensor(layer_input[0]):
            return additional_inputs

        self_attn = getattr(layer, "self_attn", None)
        layer_config = getattr(self_attn, "config", None)
        if layer_config is None:
            return additional_inputs

        # The first-layer hook captures the sliding layer's prepared 4D mask.
        # Rebuild it for every replayed layer so full-attention blocks do not
        # accidentally inherit the sliding window. ``conv_mask`` retains the
        # original 2D padding signal when the calibration batch is padded.
        padding_mask = additional_inputs.get("conv_mask")
        if not torch.is_tensor(padding_mask) or padding_mask.ndim != 2:
            captured_mask = additional_inputs.get("attention_mask")
            padding_mask = captured_mask if torch.is_tensor(captured_mask) and captured_mask.ndim == 2 else None

        mask_factory = (
            create_sliding_window_causal_mask
            if getattr(layer, "layer_type", None) == "hybrid_sliding"
            else create_causal_mask
        )
        additional_inputs["attention_mask"] = mask_factory(
            config=layer_config,
            inputs_embeds=layer_input[0],
            attention_mask=padding_mask,
            cache=additional_inputs.get("cache"),
            position_ids=additional_inputs.get("position_ids"),
            layer_idx=getattr(self_attn, "layer_idx", None),
        )
        return additional_inputs

    def capture_layer_type_replay_kwargs(
        self, args, kwargs, batch_device, layer_input_kwargs
    ):
        # Inkling uses hybrid_sliding/full patterns rebuilt in prepare_layer_replay_kwargs.
        return layer_input_kwargs


__all__ = ["InklingMMQModel"]
