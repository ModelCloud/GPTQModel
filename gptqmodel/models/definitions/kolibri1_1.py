# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Kolibri1_1QModel(LoopedLayerCaptureMixin, BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kolibri1_1.Kolibri1_1Config",
        model_class="gptqmodel.models.ports.kolibri1_1.Kolibri1_1ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    # Replaying each layer requires the producer's K/V tensors and that row's index pool.
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    defuser_generic_experts = True
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "k_norm:!", "q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
            "post_self_attn_layernorm": ("post_self_attn_layernorm:!:postnorm",),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe:?": {
                "": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                "gate": ("gate:!",),
                "shared_experts": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                "experts": {"#": ("gate_proj:0", "up_proj:0", "down_proj:1")},
            },
            "post_mlp_layernorm": ("post_mlp_layernorm:!:postnorm",),
        },
    ]
    HF_CONVERSION_MAP_REVERSED = tuple(
        SimpleNamespace(
            source_patterns=[rf"^model\.layers\.(\d+)\.{native}$"],
            target_patterns=[rf"^model.layers.\1.{source}"],
            operations=[],
        )
        for native, source in [
            (r"post_self_attn_layernorm\.weight", "post_attn_norm.weight"),
            (r"post_mlp_layernorm\.weight", "post_ffn_norm.weight"),
            (r"mlp\.gate\.e_score_correction_bias", "moe.router.expert_bias"),
        ]
    )

    def awq_fold_declarations(self, layer):
        # Indexed layers use rounded routing queries and may consume a different layer's K/V.
        # Keep all projections on plain quantization until scale folds are independently qualified.
        return []
