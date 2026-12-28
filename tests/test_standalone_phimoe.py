# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sharded PhiMoE expert bank, SparseMixer and cached generation parity."""

import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["default", "released", "longrope"])
def packed(request, tmp_path_factory):
    from transformers import PhimoeConfig, PhimoeForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    folder = tmp_path_factory.mktemp(request.param)
    dense = folder / "dense"
    extended = request.param != "default"
    rope = {"rope_type": "default"}
    if extended:
        rope = {
            "rope_type": "longrope",
            "rope_theta": 10000.0,
            "factor": 8.0,
            "original_max_position_embeddings": 6,
            "short_mscale": 0.9,
            "long_mscale": 1.3,
            "short_factor": [1.25] * 8,
            "long_factor": [3.5] * 8,
        }
    config = PhimoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2 if extended else 1,
        max_position_embeddings=48,
        rope_parameters=rope,
        sliding_window=4 if extended else None,
        hidden_act="silu" if extended else "gelu",
        attention_bias=extended,
        lm_head_bias=extended,
        router_jitter_noise=0.2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(191)
        model = PhimoeForCausalLM(config).half().eval()
        for name, value in model.named_parameters():
            if name.endswith("bias"):
                value.uniform_(-0.03, 0.03)
        model.save_pretrained(dense, save_original_format=request.param == "released", max_shard_size="45KB")
    if request.param == "released":
        path = dense / "config.json"
        raw = json.loads(path.read_text())
        params = raw.pop("rope_parameters")
        raw["rope_theta"] = params.pop("rope_theta")
        params["type"] = params.pop("rope_type")
        raw["rope_scaling"] = params
        raw["architectures"] = ["PhiMoEForCausalLM"]
        path.write_text(json.dumps(raw))
    save_tokenizer(dense)
    return convert_sharded(dense, folder / "packed", "convert_gptq_v2" if extended else "convert")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_packed_phimoe_matches_native(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_sparsemixer_positive_negative_and_tied_scores(device):
    from gptqmodel_torch.phimoe_ops import sparsemixer

    scores = torch.tensor([[0.0, 0.0, 0.0], [4.0, 3.0, -2.0], [-1.0, -1.0, -8.0]], device=device)
    weights, ids = sparsemixer(scores, jitter_eps=0.1, training=False, top_k=3)
    assert ids.tolist() == [[0, 1, 2]] * 3
    expected = torch.tensor([[1 / 3, 1 / 2, 1.0], [1.0, 1.0, 1.0], [1 / 2, 1.0, 1.0]], device=device)
    torch.testing.assert_close(weights, expected)


def test_paged_rotary_threshold_is_independent_for_each_request():
    from types import SimpleNamespace

    from gptqmodel_torch.phimoe import StandalonePhimoe

    config = {
        "model_type": "phimoe",
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 2,
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
        "rope_parameters": {
            "rope_type": "longrope",
            "rope_theta": 10000,
            "original_max_position_embeddings": 6,
            "short_mscale": 0.8,
            "long_mscale": 1.5,
            "short_factor": [2.0] * 8,
            "long_factor": [3.0] * 8,
        },
    }
    with torch.device("meta"):
        model = StandalonePhimoe(config)
    positions = torch.tensor([[5], [6]])
    paged = SimpleNamespace(is_paged_dispatch_cache=True)
    cos, sin = model.rotary_embeddings_for_step(positions, torch.float32, paged)
    phase = positions.float() / 2.0
    scale = torch.tensor([[0.8], [1.5]])
    torch.testing.assert_close(cos[:, 0, :, 0], phase.cos() * scale)
    torch.testing.assert_close(sin[:, 0, :, 0], phase.sin() * scale)
    native_batch_cos, _ = model.rotary_embeddings_for_step(positions, torch.float32, None)
    torch.testing.assert_close(native_batch_cos[:, 0, :, 0], phase.cos() * 1.5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sparsemixer_training_uses_rounded_probability_winner(device, dtype):
    from transformers.models.phimoe.modeling_phimoe import sparsemixer as reference

    from gptqmodel_torch.phimoe_ops import sparsemixer

    # The later logit is larger, but the two probabilities round to the same value.
    scores = torch.tensor([[0.125, 0.125 + torch.finfo(dtype).eps / 8, -1.0]], device=device, dtype=dtype)
    assert scores.argmax().item() == 1
    assert scores[:, :2].softmax(-1).argmax().item() == 0

    def run(route):
        torch.manual_seed(93)
        inputs = scores.repeat(128, 1).requires_grad_()
        weights, selected = route(inputs, jitter_eps=0.1, training=True)
        return weights, selected, torch.autograd.grad(weights.sum(), inputs)[0]

    torch.testing.assert_close(run(sparsemixer), run(reference), atol=0, rtol=0)
