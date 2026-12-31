# SPDX-FileCopyrightText: Microsoft Corporation
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""GPT-QModel definition for the Phi-3-small 8K causal decoder."""

from gptqmodel import capabilities as caps

from ..awq_folds import AWQFoldDeclaration
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.phi3small.checkpoint import (
    CHECKPOINT_MAP,
    phi3small_key_for_load,
)


class Phi3SmallQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.phi3small.configuration_phi3small.Phi3SmallConfig",
        model_class="gptqmodel.models.ports.phi3small.modeling_phi3small.Phi3SmallForCausalLM",
        tokenizer_class="gptqmodel.models.ports.phi3small.tokenization_phi3small.Phi3SmallTokenizer",
        checkpoint_key_for_load=phi3small_key_for_load,
    )
    require_trust_remote_code = False
    fusable = None
    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_embeddings"
    checkpoint_key_for_load = staticmethod(phi3small_key_for_load)
    CHECKPOINT_MAP = CHECKPOINT_MAP

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("fused_gate_up:0", "down:1"),
        },
    ]

    awq_replay_accepts_attention_grid = True
    # Public declaration inventory; per-layer boundaries are resolved by
    # ``awq_fold_declarations`` because sparse and dense attention layers
    # score their norm folds at different boundaries.
    awq_folds = (
        AWQFoldDeclaration(
            "input_layernorm",
            ("self_attn.fused_qkv",),
        ),
        AWQFoldDeclaration(
            "post_attn_layernorm",
            ("mlp.fused_gate_up",),
        ),
    )
    awq_hand_declared_folds = True

    def awq_fold_declarations(self, layer):
        attention_boundary = "self_attn.fused_qkv" if layer.is_sparse else "self_attn"
        return (
            AWQFoldDeclaration(
                "input_layernorm",
                ("self_attn.fused_qkv",),
                boundary=attention_boundary,
            ),
            AWQFoldDeclaration(
                "post_attn_layernorm",
                ("mlp.fused_gate_up",),
                boundary="mlp",
            ),
        )


__all__ = ["Phi3SmallQModel"]
