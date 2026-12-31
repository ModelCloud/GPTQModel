# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_GPT_NEO_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".wte."),
    (".input_layernorm.", ".ln_1."),
    (".post_attn_layernorm.", ".ln_2."),
    (".self_attn.attn.q.", ".attn.attention.q_proj."),
    (".self_attn.attn.k.", ".attn.attention.k_proj."),
    (".self_attn.attn.v.", ".attn.attention.v_proj."),
    (".self_attn.attn.out.", ".attn.attention.out_proj."),
    (".mlp.up.", ".mlp.c_fc."),
    (".mlp.down.", ".mlp.c_proj."),
    (".final_layernorm.", ".ln_f."),
)


class GptNeoQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER | caps.FLASH2

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("gpt_neo").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "transformer.final_layernorm"
    lm_head = "lm_head"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GPT-Neo checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _GPT_NEO_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": {
                "attn": ("q:0", "k:0", "v:0", "out:1")
            },
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
    # `out_proj` carries no o role.
    awq_folds = (AWQFoldDeclaration("self_attn.attn.v", "self_attn.attn.out"),)
