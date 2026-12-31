# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..local import LocalModelLoader


_GPT2_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".wte."),
    (".self_attn.fused_qkv.", ".attn.c_attn."),
    (".self_attn.out.", ".attn.c_proj."),
    (".cross_attn.", ".crossattention."),
    (".crossattention.fused_qkv.", ".crossattention.c_attn."),
    (".crossattention.q.", ".crossattention.q_attn."),
    (".crossattention.out.", ".crossattention.c_proj."),
    (".input_layernorm.", ".ln_1."),
    (".post_attn_layernorm.", ".ln_2."),
    (".mlp.up.", ".mlp.c_fc."),
    (".mlp.down.", ".mlp.c_proj."),
    (".final_layernorm.", ".ln_f."),
)


class GPT2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GPT-2 Conv1D checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _GPT2_DENSE_EXPORT_REPLACEMENTS)

    @classmethod
    def dense_export_transpose(cls, name: str) -> bool:
        """Published GPT-2 projection matrices use Conv1D ``[in, out]`` storage."""
        return name.endswith(
            (
                ".attn.c_attn.weight",
                ".attn.c_proj.weight",
                ".crossattention.c_attn.weight",
                ".crossattention.q_attn.weight",
                ".crossattention.c_proj.weight",
                ".mlp.c_fc.weight",
                ".mlp.c_proj.weight",
            )
        )

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("up:0", "down:1"),
        }
    ]
