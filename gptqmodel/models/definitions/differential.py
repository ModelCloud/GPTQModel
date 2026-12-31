# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class DiffLlamaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.differential.DiffLlamaConfig",
        model_class="gptqmodel.models.ports.differential.DiffLlamaForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn:!": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # The differential and subnormalized attention layouts have no verified folds.
        return []


class BitNetQModel(DiffLlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.differential.BitNetConfig",
        model_class="gptqmodel.models.ports.differential.BitNetForCausalLM",
    )
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "attn_sub_norm:!", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("gate:0", "up:0", "ffn_sub_norm:!", "down:1"),
    }]

    @torch.no_grad()
    def pre_quantize(self, module, module_path=None):
        from ..ports.differential import DecoderBlock, ternary_weights

        module = super().pre_quantize(module, module_path=module_path)
        if isinstance(module, DecoderBlock) and self.model.config.bitnet_online:
            # Microsoft's BF16 source stores latent weights. Fit PTQ to the
            # ternary values actually consumed by its published online model.
            for projection in module.modules():
                if isinstance(projection, torch.nn.Linear) and not getattr(projection, "_bitnet_prepared", False):
                    projection.weight.copy_(ternary_weights(projection.weight))
                    projection._bitnet_prepared = True
        return module
