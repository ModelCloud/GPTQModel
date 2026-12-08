# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel_torch.lfm2_moe import CHECKPOINT_EXPERT_NAMES, RUNTIME_EXPERT_NAMES, map_expert_projection

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class LFM2MoeQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("lfm2_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    # LFM2-MoE applies its final norm through the embedding block, so the norm
    # lives at ``model.embedding_norm``; there is no ``model.norm``.
    pre_lm_head_norm_module = "model.embedding_norm"

    dynamic_expert_index = "num_experts"
    layer_modules_strict = False

    # Transformers 5.22 splits the fused expert tensors into per-expert
    # gate_proj/up_proj/down_proj linears (the dense MLP still uses w1/w3/w2).
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Write routed experts under the released ``w1``/``w3``/``w2`` names.

        vLLM's ``Lfm2MoeForCausalLM`` only looks for the released names, so
        saving the defused runtime names leaves its routed experts
        uninitialized without an error (#6283).
        """

        return map_expert_projection(name, CHECKPOINT_EXPERT_NAMES)

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Map released ``w1``/``w3``/``w2`` expert keys onto the runtime shell.

        Checkpoints written by earlier GPT-QModel releases already store the
        defused ``gate_proj``/``up_proj``/``down_proj`` names; those pass
        through unchanged so both layouts stay loadable.
        """

        return map_expert_projection(name, RUNTIME_EXPERT_NAMES)

    module_tree= [
        "model",
        "layers",
        "#",
        {
            "operator_norm": ("operator_norm:!",),
            # `out_proj` consumes the convolution output built from `in_proj`.
            "conv": ("in_proj:0", "out_proj:1"),
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
            "ffn_norm": ("ffn_norm:!",),
            "feed_forward:moe": {
                "gate": ("gate:!",),
                "": ("w1:0", "w3:0", "w2:1"),
                "experts": {
                    "#": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                },
            },
        }
    ]
    # Attention layers: `out_proj` carries no o role (an o role would also name the conv `out_proj`).
    awq_folds = (AWQFoldDeclaration("self_attn.v_proj", "self_attn.out_proj"),)
