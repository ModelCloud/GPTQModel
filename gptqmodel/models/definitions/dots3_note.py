# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots 3 Note routed-expert model definition for EXL3 quantization."""

from ...utils.exl3_router_candidates import bind_sigmoid_grouped_router_recovery
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Dots3NoteQModel(BaseQModel):
    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # The vendored port stacks the checkpoint's per-expert projections into
    # 3-D ``Dots3NoteExperts`` parameters; Defuser has no registry entry for
    # this model type, so the loader runs its generic experts pass to restore
    # the per-expert ``experts.<id>.{gate,up,down}_proj`` linears.
    defuser_generic_experts = True

    layer_modules_strict = False  # decoder layer 0 is dense
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # The text-only calibration shell has no audio, vision, or MTP modules.
    # Retain these original FP8 tensors in the final export for vLLM.
    out_of_model_tensors = {
        "prefixes": ["vision_encoder.", "audio_encoder.", "model.layers.46.", "model.mtp."]
    }

    module_tree = [
        "model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                # Every projection reading the input_layernorm output shares
                # stage 0, so AWQ folds that norm into all of them at once.
                "q_proj:0", "q_a_proj:0", "kv_a_proj_with_mqa:0", "g_proj:0",
                "indexer.wk:0", "indexer.weights_proj:0",
                "q_b_proj:1:in=q_a", "kv_b_proj:1:in=kv_a", "indexer.wq_b:1",
                "o_proj:2",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                "gate": ("gate:!",),
                "experts": {"#": ("gate_proj:0", "up_proj:0", "down_proj:1")},
                "shared_experts": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                "": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        },
    ]

    def after_model_load(self, model, load_quantized_model=False):
        del load_quantized_model
        expected = sum(kind == "sparse" for kind in model.config.mlp_layer_types)
        routers = 0
        for name, module in model.named_modules():
            if name.endswith(".mlp.gate") and hasattr(module, "e_score_correction_bias"):
                bind_sigmoid_grouped_router_recovery(module)
                routers += 1
        if routers != expected:
            raise RuntimeError(f"Dots3 router count mismatch: {routers} != {expected}")
        return model

    def zero_route_recovery_context(
        self, *, looper, processor, layer_module, subset, task_names
    ):
        # Dots3 and GLM use the same top-8 sigmoid/grouped-router policy.
        from .deepseek_v4 import DeepSeekV4MTPQuantizationModel

        return DeepSeekV4MTPQuantizationModel.zero_route_recovery_context(
            self,
            looper=looper,
            processor=processor,
            layer_module=layer_module,
            subset=subset,
            task_names=task_names,
        )
