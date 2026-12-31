# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed MiniCPM5 MoE parity with both published query projection names."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_falcon_h1 import compare_request_state
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_standalone_rwkv import write_tokenizer
from tests.test_standalone_solar_open import _split_banks


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"])
def packed_minicpm5(request, tmp_path_factory):
    from gptqmodel.models.ports.minicpm5_moe import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM

    config = MiniCPM5MoeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, head_dim=16,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=32,
        max_position_embeddings=128, eos_token_id=2, bos_token_id=1, pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1917)
        model = MiniCPM5MoeForCausalLM(config).half().eval()
        router = model.model.layers[1].mlp.router.float()
        router.e_score_correction_bias.copy_(torch.tensor([0.03, -0.09, 0.10, -0.05]))
    weights = model.state_dict()
    if request.param == "convert":
        weights = {
            name.replace(".self_attn.q_gate_proj.", ".self_attn.q_proj."): weight
            for name, weight in _split_banks(weights).items()
        }
    source = tmp_path_factory.mktemp("minicpm5-moe") / "dense"
    model.save(source, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")), save_original_format=False)
    write_tokenizer(source)
    return convert_sharded(source, source.parent / "packed", request.param)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_minicpm5_moe_packed_cache_and_interleaving(packed_minicpm5, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    check_packed_moe(packed_minicpm5, tmp_path, device, 26)
    model = load_checkpoint(packed_minicpm5, device=device)
    assert model.model.layers[1].mlp.router.e_score_correction_bias.dtype == torch.float32
    compare_request_state(model, device, atol=2e-3, rtol=4e-3)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_minicpm5_attention_preserves_bf16_context_across_prefill_shapes(device):
    from gptqmodel_torch.minicpm5_moe import _MiniCPM5Attn

    with torch.device("meta"):
        attn = _MiniCPM5Attn({"model_type": "minicpm5_moe", "hidden_size": 2048}, 0, 32, 2, 128, None)
    generator = torch.Generator(device=device).manual_seed(1)
    query = torch.randn((1, 32, 11, 128), device=device, generator=generator).bfloat16()
    key, value = [
        torch.randn((1, 2, 11, 128), device=device, generator=generator).bfloat16()
        for _ in range(2)
    ]
    positions = torch.arange(11, device=device)
    mask = (positions[6:, None] >= positions[None, :])[None, None]
    expected = attn.attend(query, key, value, None)[:, :, 6:]
    cached = attn.attend(query[:, :, 6:], key, value, mask)
    torch.testing.assert_close(cached, expected, atol=0, rtol=0)
