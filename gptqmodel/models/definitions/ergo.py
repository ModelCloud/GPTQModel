# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.ergo.checkpoint import release_weights


class ErgoQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ergo.ErgoConfig",
        model_class="gptqmodel.models.ports.ergo.ErgoForCausalLM",
        tokenizer_class="gptqmodel.models.ports.ergo.ErgoTokenizer",
    )
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model", "layers", "#", {
            "input_layernorm:!": (), "post_attention_layernorm:!": (),
            "pre_feedforward_layernorm:!": (), "post_feedforward_layernorm:!": (),
            "attention_residual_gate:!": (), "feedforward_residual_gate:!": (),
            "self_attn": ("qkv_proj:0", "q_norm:!", "k_norm:!", "o_proj:1"),
            "mlp": {
                "": ("up_proj:0", "down_proj:1"),
                "gate": ("linear:!", "e_score_correction_bias:!"),
                "experts": ("up_proj:!", "down_proj:!", "up_proj_scale:!", "down_proj_scale:!", "post_expert_norm:!"),
                "shared_experts": ("up_proj:0", "down_proj:1", "norm:!"),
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
    def resolve_hf_conversion_map_reversed(cls, target_model=None):
        if target_model is None:
            return super().resolve_hf_conversion_map_reversed()
        result = []
        for key, source, transpose in release_weights(target_model.config):
            pattern = "^" + key.replace(".", r"\.") + "$"
            result.append(WeightConverter(pattern, source, operations=[Transpose()])
                          if transpose else WeightRenaming(pattern, source))
        return result
