# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for the Jet-Nemotron hybrid decoder."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.jet_nemotron.checkpoint import release_names


class JetNemotronQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.jet_nemotron.JetNemotronConfig",
        model_class="gptqmodel.models.ports.jet_nemotron.JetNemotronForCausalLM",
        tokenizer_class="gptqmodel.models.ports.jet_nemotron.Qwen2Tokenizer",
    )
    require_trust_remote_code = False
    fusable = None
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn:!": (
                "q:0:q",
                "k:0:k",
                "v:0:v",
                "out:1:o",
                "gate:0",
                "a:0",
                "b:0",
                "norm:!",
                "A_log:!",
                "dt_bias:!",
                "dynamic_conv1d.kernel_generator.input:0",
                "dynamic_conv1d.kernel_generator.output:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:gate", "up:0:up", "down:1:down"),
        },
    ]

    def awq_fold_declarations(self, layer):
        # Jet's gated delta state and dynamic convolution couple channels and
        # residual paths; no scale fold is qualified.
        return []

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        return []

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        if target_model is None:
            return super().resolve_checkpoint_map()
        return {
            "^" + source.replace(".", r"\.") + "$": runtime
            for runtime, source in release_names(target_model.config).items()
        }


__all__ = ["JetNemotronQModel"]
