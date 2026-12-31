# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch
from torch import nn

from gptqmodel import capabilities as caps

from ...utils.torch import as_torch_device
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ._vlm_calibration import prepare_vlm_calibration_dataset
from .ovis2_5 import Ovis2_5QModel


class Ovis2_6_MoeQModel(Ovis2_5QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ovis2_6_moe.configuration_ovis2_6.Ovis2_6_Moe_Config",
        model_class="gptqmodel.models.ports.ovis2_6_moe.modeling_ovis2_6.Ovis2_6_MoeForCausalLM",
        processor_class="gptqmodel.models.ports.ovis2_6_moe.processing_ovis2_6.Ovis26Processor",
    )
    require_trust_remote_code = False
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "llm.model.norm"
    rotary_embedding = "llm.model.rotary_emb"

    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    defuser_module_paths = ("llm",)

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "llm",
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "k_norm:!", "q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]

    @staticmethod
    def _materialize_layernorm_defaults(layernorm: nn.LayerNorm, device: torch.device) -> None:
        if layernorm.weight is not None and (
            getattr(layernorm.weight, "is_meta", False) or layernorm.weight.device.type == "meta"
        ):
            layernorm.weight = nn.Parameter(
                torch.ones(layernorm.normalized_shape, device=device, dtype=layernorm.weight.dtype),
                requires_grad=layernorm.weight.requires_grad,
            )

        if layernorm.bias is not None and (
            getattr(layernorm.bias, "is_meta", False) or layernorm.bias.device.type == "meta"
        ):
            layernorm.bias = nn.Parameter(
                torch.zeros(layernorm.normalized_shape, device=device, dtype=layernorm.bias.dtype),
                requires_grad=layernorm.bias.requires_grad,
            )

    def _materialize_missing_vision_post_layernorm(self, device: torch.device) -> None:
        final_layernorm = getattr(
            getattr(getattr(self.model.visual_tokenizer, "vit", None), "vision_model", None),
            "final_layernorm",
            None,
        )
        if isinstance(final_layernorm, nn.LayerNorm):
            self._materialize_layernorm_defaults(final_layernorm, device)

    def pre_quantize_generate_hook_start(self):
        # Ovis 2.6 checkpoints omit SigLIP2 final_layernorm tensors even though
        # the remote code constructs the LayerNorm. Keep its default init instead of
        # resolving nonexistent checkpoint keys.
        self._materialize_missing_vision_post_layernorm(as_torch_device(self.quantize_config.placement.device))
        super().pre_quantize_generate_hook_start()

    def _layer_type_replay_config(self):
        # The decoder config lives under `llm_config`, not `text_config`. Qwen3-Next
        # declares per-layer `layer_types`; replay needs them to hand its
        # Gated DeltaNet mixers a recurrent [batch, seq] mask, not the
        # full-attention grid.
        model = self._replay_root_model()
        config = getattr(model, "config", None)
        return getattr(config, "llm_config", None) or super()._layer_type_replay_config()

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        # Rows the Ovis2.6 processor already built (token ids plus
        # pixel_values/grid_thws) are ready batches; everything else keeps the
        # shared VLM contract.
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=lambda rows: self._prepare_calibration_batches(rows, batch_size),
            accept_processor_rows=True,
        )

    @staticmethod
    def _sanitize_input_ids_for_embeddings(input_ids, **kwargs):
        return input_ids


class Ovis2_6_NextQModel(Ovis2_6_MoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ovis2_6_moe.configuration_ovis2_6.Ovis2_6_Next_Config",
        model_class="gptqmodel.models.ports.ovis2_6_moe.modeling_ovis2_6.Ovis2_6_NextForCausalLM",
        processor_class="gptqmodel.models.ports.ovis2_6_moe.processing_ovis2_6.Ovis26Processor",
    )
    layer_modules_strict = False

    module_tree = [
        "llm",
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Token mixers
            "self_attn": ("q_norm:!", "k_norm:!", "q:0", "k:0", "v:0", "out:1"),
            "linear_attn": ("linear_attn:!", "norm:!", "conv1d:!", "in_proj_qkvz:0", "in_proj_ba:!:0", "out_proj:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # MLP / MoE
            "mlp:moe": {
                # MoE router + shared expert (Qwen3NextSparseMoeBlock)
                "router": ("router:!",),  # router gate linear
                "shared_expert_gate": ("shared_expert_gate:!",),
                # <-- single (1, N) logic projections should not be quantized
                "shared_expert:0": ("gate:0", "up:0", "down:1"),
                # Experts list with dynamic index
                "experts:0": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]
