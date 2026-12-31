# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.lfm2 import export_lfm_mlp_key, import_lfm_mlp_key
from gptqmodel_torch.lfm2_moe import CHECKPOINT_EXPERT_NAMES, RUNTIME_EXPERT_NAMES, map_expert_projection

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def checkpoint_key_for_save(name: str) -> str:
    """Write dense and routed MLPs under the released ``w1``/``w3``/``w2`` names.

    vLLM's ``Lfm2MoeForCausalLM`` only looks for the released names, so
    saving the defused runtime names leaves its routed experts
    uninitialized without an error (#6283).
    """

    return map_expert_projection(export_lfm_mlp_key(name), CHECKPOINT_EXPERT_NAMES)


def checkpoint_key_for_load(name: str) -> str:
    """Map released ``w1``/``w3``/``w2`` keys onto the canonical runtime shell.

    Checkpoints written by earlier GPT-QModel releases already store the
    defused ``gate``/``up``/``down`` names; those pass through unchanged so
    both layouts stay loadable.
    """

    return map_expert_projection(import_lfm_mlp_key(name), RUNTIME_EXPERT_NAMES)


class LFM2MoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_save = staticmethod(checkpoint_key_for_save)

    fusable = FusableConfig("lfm2_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    # LFM2-MoE applies its final norm through the embedding block, so the norm
    # lives at ``model.embedding_norm``; there is no ``model.norm``.
    pre_lm_head_norm_module = "model.embedding_norm"

    dynamic_expert_index = "num_experts"
    layer_modules_strict = False

    # Transformers 5.22 splits the fused expert tensors into per-expert
    # gate/up/down linears. Dense and routed MLPs use the same canonical leaves.
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree= [
        "model",
        "layers",
        "#",
        {
            "operator_norm": ("operator_norm:!",),
            # `out_proj` consumes the convolution output built from `in_proj`.
            "conv": ("in_proj:0", "out_proj:1"),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "ffn_norm": ("ffn_norm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "": ("gate:0", "up:0", "down:1"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        }
    ]
    # Attention layers: `out_proj` carries no o role (an o role would also name the conv `out_proj`).
    awq_folds = (AWQFoldDeclaration("self_attn.v", "self_attn.out"),)
