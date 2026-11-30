# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import re

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


# The released LFM2-MoE checkpoint (and vLLM's `Lfm2MoeForCausalLM`, which
# reads `ckpt_names=("w1", "w2", "w3")`) stores every routed expert as
# `experts.<n>.w1/w3/w2`, while the defused Transformers 5.22 runtime keeps
# them as `experts.<n>.gate_proj/up_proj/down_proj` linears. Keep the
# checkpoint on the released names in both directions; the dense MLP already
# uses `w1/w3/w2` and must not be touched.
_CHECKPOINT_EXPERT_NAMES = {
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
}
_RUNTIME_EXPERT_NAMES = {checkpoint: runtime for runtime, checkpoint in _CHECKPOINT_EXPERT_NAMES.items()}

_ROUTED_EXPERT_PROJECTION = re.compile(
    r"^(?P<prefix>.*\.feed_forward\.experts\.\d+\.)"
    r"(?P<projection>gate_proj|up_proj|down_proj|w1|w3|w2)"
    r"(?P<suffix>\..*)$"
)


def _map_routed_expert_projection(name: str, mapping) -> str:
    """Rename one routed-expert projection in ``name`` when it is one.

    Only ``...feed_forward.experts.<n>.<projection>.<leaf>`` keys are
    rewritten, so the dense ``feed_forward.w1/w3/w2`` keys, attention, conv
    and every other tensor pass through unchanged. Unknown projections also
    pass through, which keeps the converter idempotent in both directions.
    """

    match = _ROUTED_EXPERT_PROJECTION.match(name)
    if match is None:
        return name
    projection = match.group("projection")
    return (
        match.group("prefix")
        + mapping.get(projection, projection)
        + match.group("suffix")
    )


class LFM2MoeQModel(BaseQModel):
    awq_groups_from_tree_order = True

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

        return _map_routed_expert_projection(name, _CHECKPOINT_EXPERT_NAMES)

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Map released ``w1``/``w3``/``w2`` expert keys onto the runtime shell.

        Checkpoints written by earlier GPT-QModel releases already store the
        defused ``gate_proj``/``up_proj``/``down_proj`` names; those pass
        through unchanged so both layouts stay loadable.
        """

        return _map_routed_expert_projection(name, _RUNTIME_EXPERT_NAMES)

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
