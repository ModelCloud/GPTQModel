# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader


class CodeGenQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.codegen.configuration_codegen.CodeGenConfig",
        model_class="gptqmodel.models.ports.codegen.modeling_codegen.CodeGenForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Emit the published ``qkv_proj``/``out_proj``/``fc_in``/``fc_out``/``wte``/``ln_f`` leaves."""
        return (
            name.replace(".self_attn.qkv.", ".self_attn.qkv_proj.")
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
