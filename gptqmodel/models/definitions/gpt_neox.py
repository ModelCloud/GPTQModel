# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..local import LocalModelLoader


_GPT_NEOX_DENSE_EXPORT_REPLACEMENTS = (
    (".token_embedding.", ".embed_in."),
    (".self_attn.fused_qkv.", ".attention.query_key_value."),
    (".self_attn.out.", ".attention.dense."),
    (".mlp.up.", ".mlp.dense_h_to_4h."),
    (".mlp.down.", ".mlp.dense_4h_to_h."),
    (".final_layernorm.", ".final_layer_norm."),
    ("embed_out.", "lm_head."),
)


class GPTNeoXQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    pre_lm_head_norm_module = "gpt_neox.final_layernorm"
    # Transformers 5.22 renamed the runtime module to ``lm_head``; the
    # checkpoint still stores ``embed_out.weight`` and is bridged by the
    # class-keyed conversion mapping handled in CheckpointSource.
    lm_head = "lm_head"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GPT-NeoX checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _GPT_NEOX_DENSE_EXPORT_REPLACEMENTS)

    module_tree= [
        "gpt_neox",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
