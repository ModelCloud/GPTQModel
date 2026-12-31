# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_PHI_DENSE_EXPORT_REPLACEMENTS = (
    (".self_attn.out.", ".self_attn.dense."),
    (".mlp.up.", ".mlp.fc1."),
    (".mlp.down.", ".mlp.fc2."),
)


class PhiQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    shared_input_verified_model_types = frozenset({"phi"})

    fusable = FusableConfig("phi").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "model.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish Phi checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _PHI_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "model",
        "layers",
        "#",
        {
            # Phi runs attention and the MLP in parallel from one norm, and has
            # no post-attention norm. The shared norm cannot be a scale source
            # for either branch alone, and the MLP's GELU separates up from down.
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1:nosrc"),
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
    # `dense` carries no o role.
    awq_folds = (AWQFoldDeclaration("self_attn.v", "self_attn.out"),)
