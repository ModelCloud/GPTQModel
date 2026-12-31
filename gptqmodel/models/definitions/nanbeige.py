# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin


class NanbeigeQModel(LoopedLayerCaptureMixin, BaseQModel):
    """Physical Nanbeige layers are shared across logical loop/cache slots."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA


    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nanbeige.configuration_nanbeige.NanbeigeConfig",
        model_class="gptqmodel.models.ports.nanbeige.modeling_nanbeige.NanbeigeForCausalLM",
    )
    require_trust_remote_code = False
    fusable = None
    pre_lm_head_norm_module = "model.norm"
    modules_with_direct_meta_tensors = ["model"]

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:q", "k:0:k", "v:0:v", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:gate", "up:0:up", "down:1:down"),
        },
    ]

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        config = getattr(model, "config", None)
        if config is None:
            return tree
        if getattr(config, "qk_layernorm", False):
            tree[-1]["self_attn"] = tuple(dict.fromkeys((*tree[-1]["self_attn"], "q_norm:!", "k_norm:!")))
        if getattr(config, "enable_hyper_connection", False):
            for name in ("self_attn_hc", "mlp_hc"):
                tree[-1][name] = (f"{name}:!", "mapping_proj:!")
            if config.mhc_diff_for_loop:
                count = (config.num_hidden_layers + config.loop_middle_layers) // config.loop_middle_layers
                for name in ("self_attn_mhc_loop_hcs", "mlp_mhc_loop_hcs"):
                    tree[-1][name] = {str(index): (f"{index}:!", "mapping_proj:!") for index in range(count - 1)}
        return tree

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        if not getattr(self.model.config, "enable_depth_attention", False):
            return nodes
        # Depth-Attention mixes this layer's values with other layers' cached
        # values before `out`, so a `v -> out` fold is not neutral.
        v = getattr(getattr(module, "self_attn", None), "v", None)
        return [node for node in nodes if v is None or node.get("prev_op") is not v]
