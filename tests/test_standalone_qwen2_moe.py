# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed routed and shared expert inference against the Qwen2 MoE production loader."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def qwen2_moe_checkpoint(request, tmp_path_factory):
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    config = Qwen2MoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=96,
        mlp_only_layers=[1],
        norm_topk_prob=request.param == "convert",
        use_sliding_window=True,
        sliding_window=3,
    )
    torch.manual_seed(728)
    model = Qwen2MoeForCausalLM(config).half().eval()
    for layer in model.model.layers:
        for projection in ("q_proj", "k_proj", "v_proj"):
            with torch.no_grad():
                getattr(layer.self_attn, projection).bias.uniform_(-0.1, 0.1)
    model.save_pretrained(root / "dense", save_original_format=False, max_shard_size="48KB")
    save_tokenizer(root / "dense")
    _worker(request.param, root / "dense", "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_qwen2_moe_quantized_shared_router(qwen2_moe_checkpoint, tmp_path, device):
    actual, reference = tmp_path / "standalone", tmp_path / "production"
    _worker("standalone", qwen2_moe_checkpoint, device, actual)
    _worker("reference", qwen2_moe_checkpoint, device, reference)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    for logits in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())
