# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.exaone.checkpoint import NATIVE_CHECKPOINT_ALIASES


class ExaOneQModel(BaseQModel):
    HF_CONVERSION_MAP_REVERSED = NATIVE_CHECKPOINT_ALIASES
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
                "attention": ("q:0", "k:0", "v:0", "out:1"),
            },
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("c_fc_0:0", "c_fc_1:0", "c_proj:1"),
        }
    ]
    # `out_proj` and `c_proj` carry no o/down role; `c_proj` reads `act(c_fc_0(x)) * c_fc_1(x)`, linear in `c_fc_1`.
    awq_folds = (
        AWQFoldDeclaration("self_attn.attention.v", "self_attn.attention.out"),
        AWQFoldDeclaration("mlp.c_fc_1", "mlp.c_proj"),
    )
