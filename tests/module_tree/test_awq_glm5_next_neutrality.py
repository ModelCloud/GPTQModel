# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 AWQ scale folds must leave the model output unchanged.

The MoE input norm folds into the routed experts' gate/up projections. The
shared experts are kept dense (``gate_proj:!``/``up_proj:!``) but read the same
normed hidden state, so they must be compensated consumers of that fold.
"""

import torch
from awq_neutrality import assert_awq_folds_neutral

from gptqmodel.models.definitions.glm5_next import Glm5NextQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.native.glm5_next.configuration_glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)


EXPERTS = 2
LAYERS = 45


def _tiny_model():
    text_config = Glm5NextTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=EXPERTS,
        n_shared_experts=1,
        num_experts_per_tok=1,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        index_topk=4,
        index_kpool=2,
        index_head_dim=8,
        index_n_heads=1,
        linear_head_dim=8,
        linear_num_heads=2,
        hc_mult=1,
        hc_sinkhorn_iters=1,
        max_position_embeddings=32,
        layer_types=["indexed_attention"] * LAYERS,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * (LAYERS - 3),
        indexer_types=["full"] * LAYERS,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision_config = Glm5NextVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    torch.manual_seed(7)
    config = Glm5NextConfig(text_config=text_config, vision_config=vision_config)
    model = Glm5NextQModel.loader.from_config(config).eval().double()
    _convert_model_with_defuser(Glm5NextQModel, model, cleanup_original=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            # Non-unit gains so a missing compensation shows in the output.
            if parameter.ndim == 1 and "norm" in name:
                parameter.copy_(torch.linspace(0.7, 1.3, parameter.numel()))
    return model


def test_glm5_next_awq_folds_compensate_dense_shared_experts():
    model = _tiny_model()
    ids = torch.tensor([[1, 4, 6, 9, 12, 7, 5, 3]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    sparse = model.model.language_model.layers[3]
    checked = assert_awq_folds_neutral(Glm5NextQModel, model, sparse, forward)
    gate_up = [f"mlp.experts.{e}.{leaf}" for e in range(EXPERTS) for leaf in ("gate_proj", "up_proj")]
    assert checked[0] == (
        "post_attention_layernorm",
        gate_up,
        # The router and the dense shared expert read the folded norm output.
        ["mlp.gate", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"],
    )
    assert checked[1:] == [
        (f"mlp.experts.{e}.up_proj", [f"mlp.experts.{e}.down_proj"], []) for e in range(EXPERTS)
    ]
