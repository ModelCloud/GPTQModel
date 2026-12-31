# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for IQuest-Q1."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.runtime.conversion_mapping import (
    get_checkpoint_conversion_mapping,
)

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def iquest_q1_key_for_load(name: str) -> str:
    from ...weight_loader.translate import CheckpointTranslator

    return CheckpointTranslator.convert_checkpoint_key(
        name, get_checkpoint_conversion_mapping("iquest_q1")
    )


class IQuestQ1QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.iquest_q1.IQuestQ1Config",
        model_class="gptqmodel.models.ports.iquest_q1.IQuestQ1ForCausalLM",
        tokenizer_class=(
            "gptqmodel.models.ports.iquest_q1.tokenization_iquest_q1."
            "IQuestQ1Tokenizer"
        ),
        checkpoint_key_for_load=iquest_q1_key_for_load,
    )
    require_trust_remote_code = False
    checkpoint_key_for_load = staticmethod(iquest_q1_key_for_load)
    fusable = None
    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn:!": (
                "q_norm:!:norm",
                "k_norm:!:norm",
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "sink_key:!",
                "out:1",
            ),
            "post_self_attn_layernorm": ("post_self_attn_layernorm:!:norm",),
            "post_attn_layernorm": (
                "post_attn_layernorm:!:norm",
            ),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!:norm",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]

    @staticmethod
    def dense_export_key(name: str) -> str:
        """Map canonical runtime keys to the released dense checkpoint spelling."""

        if ".mlp.experts." in name:
            return name
        prefix = "model.token_embedding."
        if name.startswith(prefix):
            name = "model.embed_tokens." + name[len(prefix) :]
        name = name.replace(".input_layernorm.", ".attention_norm.")
        name = name.replace(".post_attn_layernorm.", ".feed_forward_norm.")
        name = name.replace(".post_self_attn_layernorm.", ".attn_out_norm.")
        name = name.replace(".post_feedforward_layernorm.", ".ffn_out_norm.")
        for source, target in (
            ("q", "q_proj"),
            ("k", "k_proj"),
            ("v", "v_proj"),
            ("out", "o_proj"),
        ):
            name = name.replace(f".self_attn.{source}.", f".self_attn.{target}.")
        if name.endswith(".self_attn.sink_key"):
            name = name[: -len("sink_key")] + "sink_k"
        for source, target in (
            ("gate", "gate_proj"),
            ("up", "up_proj"),
            ("down", "down_proj"),
        ):
            name = name.replace(f".mlp.{source}.", f".mlp.{target}.")
        return name

    @classmethod
    def dense_export_fusions(cls, config, source_keys):
        """Fuse defused routed experts back into the released expert banks."""

        from gptqmodel_torch.checkpoint_keys import (
            DenseExportFusion,
            dense_export_expert_bank_fusions,
        )

        count = (
            config.get("num_experts")
            if isinstance(config, dict)
            else getattr(config, "num_experts", None)
        )
        fusions = []
        for fusion in dense_export_expert_bank_fusions(source_keys, num_experts=count):
            target = fusion.target
            if target.endswith(".fused_gate_up"):
                target = target[: -len("fused_gate_up")] + "fc"
            elif target.endswith(".down"):
                target = target[: -len("down")] + "proj"
            fusions.append(
                DenseExportFusion(
                    target=target,
                    source_groups=fusion.source_groups,
                    concat_dim=fusion.concat_dim,
                    stack_dim=fusion.stack_dim,
                )
            )
        return tuple(fusions)

    def awq_fold_declarations(self, layer):
        del layer
        return []


__all__ = ["IQuestQ1QModel", "iquest_q1_key_for_load"]
