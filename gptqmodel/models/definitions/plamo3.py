# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the PLaMo 3 decoder."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.plamo3.checkpoint import (
    CHECKPOINT_MAP,
    checkpoint_key_for_load,
)


class Plamo3QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.plamo3.Plamo3Config",
        model_class="gptqmodel.models.ports.plamo3.Plamo3ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.plamo3.Plamo3Tokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    require_trust_remote_code = False
    fusable = None  # The fusion executor has not been qualified for this architecture.

    pre_lm_head_norm_module = "model.final_layernorm"
    rotary_embedding = "model.rotary_emb"
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    CHECKPOINT_MAP = CHECKPOINT_MAP

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        """New checkpoints use canonical runtime paths."""
        return name

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "q_norm:!", "k_norm:!", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
            "mlp": ("fused_gate_up:0", "down:1"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        },
    ]

    def awq_fold_declarations(self, layer):
        # The offset residual norms and fused projections have not been
        # qualified for scale folding. Keep plain AWQ packing only.
        return []


__all__ = ["Plamo3QModel"]
