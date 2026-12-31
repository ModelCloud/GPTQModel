# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots 3 Note routed-expert model definition for EXL3 quantization."""

from gptqmodel import capabilities as caps

from ...utils.exl3_router_candidates import bind_sigmoid_grouped_router_recovery
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Dots3NoteQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    shared_input_verified_model_types = frozenset({"dots3_note"})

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
    # Same top-8 sigmoid/grouped-router recovery policy as GLM.
    zero_route_recovery = True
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
                "q:0", "q_a_proj:0", "kv_a_proj_with_mqa:0", "g_proj:0",
                "indexer.wk:0", "indexer.weights_proj:0:!",
                "q_b_proj:1:in=q_a", "kv_b_proj:1:in=kv_a", "indexer.wq_b:1",
                "out:2",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {"#": ("gate:0:in=x", "up:0:in=x", "down:1")},
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]

    def after_model_load(self, model, load_quantized_model=False):
        del load_quantized_model
        expected = sum(kind == "sparse" for kind in model.config.mlp_layer_types)
        routers = 0
        for name, module in model.named_modules():
            if name.endswith(".mlp.router") and hasattr(module, "e_score_correction_bias"):
                bind_sigmoid_grouped_router_recovery(module)
                routers += 1
        if routers != expected:
            raise RuntimeError(f"Dots3 router count mismatch: {routers} != {expected}")
        return model
