# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..local import LocalModelLoader


_GPT_BIGCODE_DENSE_EXPORT_REPLACEMENTS = (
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


class GptBigCodeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GPTBigCode checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _GPT_BIGCODE_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "ln_cross_attn": ("ln_cross_attn:!",),
            # Text calibration has no separate encoder states for these projections.
            "cross_attn": ("q:!", "fused_qkv:!", "out:!"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
