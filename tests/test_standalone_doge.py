# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Doge value-dependent attention across prefill, cache and dispatch."""

import pytest
import torch

from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def doge_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.doge import DogeConfig, DogeForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = DogeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, keep_window_size=4,
        is_moe=False, tie_word_embeddings=True, max_position_embeddings=64,
    )
    root = tmp_path_factory.mktemp("Doge")
    source, packed = root / "source", root / "packed"
    torch.manual_seed(76)
    model = DogeForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.A.copy_(torch.tensor([0.7, -0.6]))
            layer.self_attn.dt_proj.weight.normal_(0, 0.35)
            layer.input_residual.uniform_(0.8, 1.1)
            layer.post_attention_residual.uniform_(0.6, 1.1)
    model.save_pretrained(source)
    save_tokenizer(source)
    _worker(f"sharded_{request.param}", source, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_doge_matches_production(doge_checkpoint, tmp_path, device):
    compare_decoding(doge_checkpoint, tmp_path, device, atol=2e-3, rtol=4e-3)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_doge_tied_value_scores_ignore_padding_width(device):
    from gptqmodel_torch.attention import doge_attention_bias

    dtype = torch.float16
    decay = torch.zeros(1, device=device, dtype=dtype)
    project = torch.nn.Linear(2, 1, bias=False, device=device, dtype=dtype)
    value = torch.rand(1, 1, 4, 2, device=device, dtype=dtype)
    valid = torch.tensor([True, True, True, False], device=device)
    narrow = doge_attention_bias(value[..., :3, :], None, 1, 2, decay, project, 2)
    padded = doge_attention_bias(value, valid, 1, 2, decay, project, 2)
    torch.testing.assert_close(narrow, padded[..., :3], rtol=0, atol=0)
    assert narrow.eq(1).flatten().tolist() == [True, True, False] * 2
