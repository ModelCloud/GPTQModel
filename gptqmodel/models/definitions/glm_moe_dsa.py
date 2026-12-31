# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch

from gptqmodel import capabilities as caps

from ...utils.exl3_router_candidates import bind_sigmoid_grouped_router_recovery
from ...utils.model import move_to
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from .glm_shared_indexer import GlmSharedIndexerAwqReplayMixin


class GlmMoeDsaQModel(GlmSharedIndexerAwqReplayMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    shared_input_verified_model_types = frozenset({"glm_moe_dsa"})

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # GLM-5 and GLM-5.1 currently share the same modeling config and both resolve
    # to transformers model_type `glm_moe_dsa`.
    # The first three decoder blocks are dense MLPs, with later blocks switching
    # to routed experts plus a shared-expert branch.
    layer_modules_strict = False

    # GLM-5.2 stores its native MTP block as model.layers.78 while the
    # transformers runtime instantiates only config.num_hidden_layers == 78
    # base blocks (indices 0--77). Preserve that checkpoint-only namespace
    # byte-for-byte until the separate MTP quantization phase replaces its
    # routed projection leaves.
    out_of_model_tensors = {"prefixes": ["model.layers.78"]}

    dynamic_expert_index = "n_routed_experts"
    # The family recipe binds GLM's recovery ranks 9--16 (DeepSeek: 7--12).
    zero_route_recovery = True

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": (
                # GLM-5 / GLM-5.1 use MLA attention plus a DSA indexer. `q`
                # is an optional fallback path; current public configs use q_a/q_b.
                "q_a_layernorm:!:nosrc",
                "kv_a_layernorm:!:nosrc",
                "indexer.k_norm:!:nosrc",
                "indexer.weights_proj:!:nosrc",
                "q:0:nosrc",
                "q_a_proj:0:nosrc",
                "kv_a_proj_with_mqa:0:nosrc",
                "indexer.wk:0:nosrc",
                "q_b_proj:1:in=q_a:nosrc",
                "kv_b_proj:1:in=kv_a:nosrc",
                "indexer.wq_b:1:nosrc",
                "out:2:nosrc",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                # Dense fallback for the first `mlp_layer_types == "dense"` blocks.
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]

    def after_model_load(self, model, load_quantized_model=False):
        """Bind GLM's exact learned-router ranking for EXL3 recovery."""

        del load_quantized_model
        expected_routers = model.config.mlp_layer_types.count("sparse")
        if not expected_routers:
            raise RuntimeError("GLM learned-router coverage geometry is invalid")

        patched = 0
        for name, module in model.named_modules():
            if not name.endswith(".mlp.router"):
                continue
            correction = getattr(module, "e_score_correction_bias", None)
            if not isinstance(correction, torch.Tensor):
                continue
            if int(getattr(module, "top_k", 0)) <= 0:
                raise RuntimeError(f"GLM learned router `{name}` has no top-k")
            bind_sigmoid_grouped_router_recovery(module)
            patched += 1
        if patched != expected_routers:
            raise RuntimeError(
                "GLM learned-router recovery coverage mismatch: "
                f"patched={patched} expected={expected_routers}"
            )
        return model

    def update_layer_replay_kwargs_from_output(self, layer, layer_output, layer_input_kwargs, target_device):
        """Propagate DSA top-k indices from full indexer layers to following shared layers."""

        if not isinstance(layer_output, tuple) or len(layer_output) < 2:
            return layer_input_kwargs

        topk_indices = layer_output[1]
        if topk_indices is None:
            return layer_input_kwargs

        layer_input_kwargs["prev_topk_indices"] = move_to(topk_indices, device=target_device)
        return layer_input_kwargs

__all__ = ["GlmMoeDsaQModel"]
