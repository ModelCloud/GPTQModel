# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Native Transformers ``MiMoV2FlashForCausalLM`` (MiMo-V2-Flash)."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MimoV2FlashQModel(BaseQModel):
    """Quantize the native text-only MiMo-V2-Flash decoder.

    `mimo_v2` covers the repository-defined MiMo checkpoints. Hub
    MiMo-V2-Flash configs report `model_type == "mimo_v2_flash"`, which had no
    definition and fell back to `BaseQModel` ("no explicit module_tree").
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # Transformers 5.22 fuses the checkpoint's per-expert projections into 3-D
    # parameters; Defuser has no registry entry for this model type, so the
    # loader runs its generic experts pass explicitly.
    defuser_generic_experts = True

    dynamic_expert_index = "n_routed_experts"
    layer_modules_strict = False  # dense layers use a plain MLP

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]


__all__ = ["MimoV2FlashQModel"]
