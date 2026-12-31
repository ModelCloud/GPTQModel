# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.exaone.checkpoint import NATIVE_CHECKPOINT_ALIASES


class ExaOneQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    CHECKPOINT_MAP = NATIVE_CHECKPOINT_ALIASES
    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.exaone.configuration_exaone.ExaoneConfig",
        model_class="gptqmodel.models.ports.exaone.modeling_exaone.ExaoneForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    # Exaone keeps one rotary module on the model (`ExaoneModel.rotary`), not
    # per attention layer. Declaring it lets AWQ rebuild `position_ids` /
    # `position_embeddings` for the sample being replayed instead of reusing
    # another sample's sequence length (EXAONE-3.0 AWQ crashed at 522 vs 430).
    rotary_embedding = "transformer.rotary"

    module_tree= [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": {
                "attn": ("q:0", "k:0", "v:0", "out:1"),
            },
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
    # `up` is the only linear input to the gated product; `down` follows the activation.
    awq_folds = (
        AWQFoldDeclaration("self_attn.attn.v", "self_attn.attn.out"),
        AWQFoldDeclaration("mlp.up", "mlp.down"),
    )
