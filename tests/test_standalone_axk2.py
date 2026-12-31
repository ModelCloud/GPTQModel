# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify A.X-K2's fused gate and floating indexer through packed reload."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.native.axk2.configuration_axk2 import AXK2Config
    from gptqmodel.models.ports.native.axk2.modeling_axk2 import AXK2ForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("axk2")
    source = root / "source"
    config = AXK2Config(
        vocab_size=96, hidden_size=64, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, mlp_layer_types=["dense", "sparse"],
        q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16,
        index_head_dim=16, index_n_heads=4, index_topk=3, gated_norm_rank=8, rms_norm_eps=3e-5,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=32,
        n_group=2, topk_group=1, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(7201)
    AXK2ForCausalLM(config).save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    save_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_axk2_packed_dispatch(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, projection_count=28, attention="eager")

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device=device, dtype=torch.float16)
    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.q_gate_proj.in_features == 64
        assert attn.q_gate_proj.out_features == 160
        assert attn.indexer.wq_b.weight.dtype == attn.indexer.wk.weight.dtype == torch.float16
        assert attn.indexer.weights_proj.weight.dtype == torch.float32
        assert layer.input_layernorm.mlp.fc1.weight.dtype == torch.float16
