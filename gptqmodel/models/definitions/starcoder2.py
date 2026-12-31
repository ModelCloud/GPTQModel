# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_STARCODER2_DENSE_EXPORT_REPLACEMENTS = (
    (".mlp.up.", ".mlp.c_fc."),
    (".mlp.down.", ".mlp.c_proj."),
)


class Starcoder2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    shared_input_verified_model_types = frozenset({"starcoder2"})

    fusable = FusableConfig("starcoder2").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "model.norm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish StarCoder2 checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _STARCODER2_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # ``down`` consumes the GELU of ``up``, so folding a scale into
            # ``up`` would not preserve the MLP output.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
