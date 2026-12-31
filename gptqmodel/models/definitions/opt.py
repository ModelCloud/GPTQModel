# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
import copy
from typing import List

import torch

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ...utils.model import get_module_by_name_prefix
from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


# OPT-125m/1.7B/... apply both norms *before* attention and the MLP.
_PRE_NORM_TREE = [
    "model",
    "decoder",
    "layers",
    "#",
    {
        "self_attn_layer_norm": ("self_attn_layer_norm:!",),
        "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
        "final_layernorm": ("final_layernorm:!",),
        "up": ("up",),
        "down": ("down",),
    }
]

# OPT-350m applies the attention norm *after* the residual add (so it feeds the
# MLP, not attention) and the final norm to the block output. The normed value
# is also the MLP's residual, so folding a scale into it changes the block
# output: it cannot be an AWQ scale source.
_POST_NORM_TREE = [
    "model",
    "decoder",
    "layers",
    "#",
    {
        "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
        "self_attn_layer_norm": ("self_attn_layer_norm:!:nosrc",),
        "up": ("up",),
        "down": ("down",),
        "final_layernorm": ("final_layernorm:!",),
    }
]


_OPT_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".embed_tokens."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.out_proj."),
    (".up.", ".fc1."),
    (".down.", ".fc2."),
    (".final_layernorm.", ".final_layer_norm."),
)


class OptQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = (
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    shared_input_verified_model_types = frozenset({"opt"})

    fusable = FusableConfig("opt").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "model.decoder.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish OPT checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _OPT_DENSE_EXPORT_REPLACEMENTS)

    module_tree = _PRE_NORM_TREE
    # `out_proj` carries no o role; `down(relu(up(x)))` is exact for positive scales.
    awq_folds = (
        AWQFoldDeclaration("self_attn.v", "self_attn.out"),
        AWQFoldDeclaration("up", "down"),
    )

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        """Select the tree that matches OPT's ``do_layer_norm_before`` layout.

        ``do_layer_norm_before=False`` checkpoints (OPT-350m) run the attention
        norm after the residual add, so it feeds ``up`` rather than attention,
        and the final norm is applied to the block output. Tree order must match
        that forward data flow or AWQ folds scales across the residual.
        """

        if getattr(getattr(model, "config", None), "do_layer_norm_before", True) is False:
            return copy.deepcopy(_POST_NORM_TREE)
        return super()._resolve_effective_module_tree(model, quantize_config, detector=detector)

    def lm_head_pre_quantize_generate_hook(self, inputs: List[List[torch.tensor]]) -> List[List[torch.tensor]]:
        if self.config.do_layer_norm_before and not self.config._remove_final_layer_norm:
            inputs = super().lm_head_pre_quantize_generate_hook(inputs)

        project_out, _ = get_module_by_name_prefix(self.model, ["model.decoder.project_out"])
        if project_out is not None:
            project_out = self.pre_quantize(project_out)

            for element in inputs:
                for i in range(len(element)):
                    element[i] = project_out(element[i])

            self.post_quantize(project_out)

        return inputs

