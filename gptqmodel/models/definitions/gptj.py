# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_GPTJ_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".wte."),
    (".input_layernorm.", ".ln_1."),
    (".self_attn.q.", ".attn.q_proj."),
    (".self_attn.k.", ".attn.k_proj."),
    (".self_attn.v.", ".attn.v_proj."),
    (".self_attn.out.", ".attn.out_proj."),
    (".mlp.up.", ".mlp.fc_in."),
    (".mlp.down.", ".mlp.fc_out."),
    (".final_layernorm.", ".ln_f."),
)


class GptJQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    shared_input_verified_model_types = frozenset({"gptj"})

    fusable = FusableConfig("gptj").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GPT-J checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _GPTJ_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            # GPT-J runs attention and the MLP in parallel from ``input_layernorm``; the
            # attention output projection is added to the residual, and the MLP
            # output projection follows the GELU.
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1:nosrc"),
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
    # `out` carries no o role.
    awq_folds = (AWQFoldDeclaration("self_attn.v", "self_attn.out"),)
