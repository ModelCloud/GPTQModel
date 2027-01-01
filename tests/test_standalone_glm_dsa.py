# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone GLM-5 sparse MLA checkpoint, routing, and indexer parity."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


_TINY = {
    "model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"],
    "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 4, "first_k_dense_replace": 1,
    "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
    "v_head_dim": 16, "index_n_heads": 4, "index_head_dim": 16, "index_topk": 3,
    "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "n_group": 2, "topk_group": 1, "norm_topk_prob": True,
    "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
}
_PACKED = {"quant_method": "gptq", "bits": 4, "group_size": 32, "checkpoint_format": "gptq_v2"}


@pytest.fixture(scope="module", params=[
    "convert", "convert_gptq_v2", "calibrate_gptq_v2",
    "shared_convert", "shared_convert_gptq_v2", "shared_calibrate_gptq_v2",
])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.native.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from gptqmodel.models.ports.native.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    path = tmp_path_factory.mktemp("glm-dsa")
    source = path / "source"
    torch.manual_seed(8101)
    settings = dict(_TINY)
    shared = request.param.startswith("shared_")
    if shared:
        settings.update(num_hidden_layers=4, first_k_dense_replace=3, index_topk_pattern="FSFS")
    model = GlmMoeDsaForCausalLM(GlmMoeDsaConfig(**settings))
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    save_tokenizer(source)
    return convert_sharded(source, path / "packed", request.param.removeprefix("shared_")), 48 if shared else 32


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_glm_dsa_packed_prefill_and_dispatch(packed, tmp_path, device):
    path, projections = packed
    check_packed_moe(path, tmp_path, device, projection_count=projections, attention="eager")


def test_glm_router_excludes_inactive_negative_groups():
    from gptqmodel_torch.glm_moe_dsa import StandaloneGlmMoeDsa

    model = StandaloneGlmMoeDsa({**_TINY, "quantization_config": _PACKED})
    mlp = model.model.layers[1].mlp
    mlp.router.e_score_correction_bias.copy_(torch.tensor([-1.0, -1.1, -2.0, -2.1]))
    weights, experts = mlp.route(torch.zeros(2, 4))
    assert torch.equal(experts.sort(-1).values, torch.tensor([[0, 1], [0, 1]]))
    torch.testing.assert_close(weights, torch.full((2, 2), 1.25))


def test_glm_requires_first_full_indexer():
    from gptqmodel_torch.glm_moe_dsa import StandaloneGlmMoeDsa

    with pytest.raises(ValueError, match="full indexer"):
        StandaloneGlmMoeDsa({**_TINY, "indexer_types": ["shared", "full"], "quantization_config": _PACKED})
