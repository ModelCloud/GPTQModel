# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..local import LocalModelLoader


_CODEGEN_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".wte."),
    (".input_layernorm.", ".ln_1."),
    (".final_layernorm.", ".ln_f."),
    (".self_attn.fused_qkv.", ".attn.qkv_proj."),
    (".self_attn.qkv.", ".attn.qkv_proj."),
    (".self_attn.qkv_proj.", ".attn.qkv_proj."),
    (".self_attn.out.", ".attn.out_proj."),
    (".self_attn.out_proj.", ".attn.out_proj."),
    (".mlp.up.", ".mlp.fc_in."),
    (".mlp.down.", ".mlp.fc_out."),
)


class CodeGenQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.codegen.configuration_codegen.CodeGenConfig",
        model_class="gptqmodel.models.ports.codegen.modeling_codegen.CodeGenForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish CodeGen checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _CODEGEN_DENSE_EXPORT_REPLACEMENTS)

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Emit the published ``qkv_proj``/``out_proj``/``fc_in``/``fc_out``/``wte``/``ln_f`` leaves."""
        return (
            name.replace(".self_attn.fused_qkv.", ".self_attn.qkv_proj.")
            .replace(".self_attn.qkv.", ".self_attn.qkv_proj.")
            .replace(".self_attn.out.", ".self_attn.out_proj.")
            .replace(".mlp.up.", ".mlp.fc_in.")
            .replace(".mlp.down.", ".mlp.fc_out.")
            .replace(".input_layernorm.", ".ln_1.")
            .replace(".token_embedding.", ".wte.")
            .replace(".final_layernorm.", ".ln_f.")
        )

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            # CodeGen runs attention and the MLP in parallel from ``input_layernorm`` (there
            # is no post-attention norm). The tree used to omit the norm, so AWQ
            # could not build a group at all; the shared norm, the residual
            # crossing, attention QKV rearrangement, and the GELU are declared
            # non-sources below. AWQ uses plain quantization for both layouts.
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": ("fused_qkv:0:nosrc", "out:1:nosrc"),
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
