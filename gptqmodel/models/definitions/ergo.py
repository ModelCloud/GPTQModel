# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.ergo.checkpoint import release_weights
from ..ports.runtime import Transpose, WeightConverter, WeightRenaming


class ErgoQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ergo.ErgoConfig",
        model_class="gptqmodel.models.ports.ergo.ErgoForCausalLM",
        tokenizer_class="gptqmodel.models.ports.ergo.ErgoTokenizer",
    )
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model", "layers", "#", {
            "input_layernorm:!": (), "post_attn_layernorm:!": (),
            "pre_feedforward_layernorm:!": (), "post_feedforward_layernorm:!": (),
            "attn_residual_gate:!": (), "feedforward_residual_gate:!": (),
            "self_attn": ("fused_qkv:0", "q_norm:!", "k_norm:!", "out:1"),
            "mlp": {
                "": ("up:0", "down:1"),
                "router": ("linear:!", "e_score_correction_bias:!"),
                "experts": ("up:!", "down:!", "up_proj_scale:!", "down_proj_scale:!", "post_expert_norm:!"),
                "shared_experts": ("up:0", "down:1", "norm:!"),
            },
        },
    ]

    def _build_layer_type_position_embeddings(self, rotary, layer_type, hidden_states, position_ids, target_device):
        if layer_type == "full_attention":
            return None
        return super()._build_layer_type_position_embeddings(rotary, layer_type, hidden_states, position_ids, target_device)

    def awq_fold_declarations(self, layer):
        # Keep the gate and stacked routed expert tensors dense or release-packed.
        # No scale fold has been qualified across the gated residuals.
        return []

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        if target_model is None:
            return super().resolve_checkpoint_map()
        result = []
        for key, source, transpose in release_weights(target_model.config):
            pattern = "^" + key.replace(".", r"\.") + "$"
            result.append(WeightConverter(pattern, source, operations=[Transpose()])
                          if transpose else WeightRenaming(pattern, source))
        return result
