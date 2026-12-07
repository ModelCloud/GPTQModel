# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3MoE blocked conversion and reload parity for both routing modes."""

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["full_raw", "sliding_normalized"])
def packed_qwen3_moe(request, tmp_path_factory):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    sliding = request.param == "sliding_normalized"
    config = Qwen3MoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=sliding,
        use_sliding_window=sliding,
        sliding_window=3,
        attention_bias=True,
        decoder_sparse_step=2 if sliding else 1,
        mlp_only_layers=[] if sliding else [1],
    )
    root = tmp_path_factory.mktemp(request.param)
    source, packed = root / "source", root / "packed"
    torch.manual_seed(71)
    model = Qwen3MoeForCausalLM(config).eval()
    model.save_pretrained(source, save_original_format=False)
    save_tokenizer(source)
    _worker("convert", source, "cpu", packed)
    sparse_count = 1 if sliding else 2
    return packed, 3 * 4 + sparse_count * 4 * 3 + (3 - sparse_count) * 3


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_qwen3_moe_matches_production(packed_qwen3_moe, tmp_path, device):
    packed, projections = packed_qwen3_moe
    check_packed_moe(packed, tmp_path, device, projections)


@pytest.mark.parametrize("renormalize", [False, True])
def test_selected_probability_mass(renormalize):
    from gptqmodel_torch.qwen3_moe import StandaloneQwen3Moe

    config = {
        "model_type": "qwen3_moe",
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 32,
        "norm_topk_prob": renormalize,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 16},
    }
    moe = StandaloneQwen3Moe(config).model.layers[0].mlp
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[:, 0] = torch.tensor([2.0, 4.0, -1.0, 3.0])
        for index in range(4):
            module = torch.nn.Linear(16, 16, bias=False)
            module.weight.copy_(torch.eye(16) * (index + 1))
            moe.experts[index] = module
        x = torch.ones(1, 3, 16)
        probabilities = torch.tensor([2.0, 4.0, -1.0, 3.0]).softmax(0)
        expected = probabilities[1] * 2 + probabilities[3] * 4
        if renormalize:
            expected /= probabilities[1] + probabilities[3]
        torch.testing.assert_close(moe(x), x * expected)


@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_qwen3_moe_gptq_formats(packed_qwen3_moe, tmp_path, checkpoint_format):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    awq_path, count = packed_qwen3_moe
    path = quantize_checkpoint(
        awq_path.parent / "source", tmp_path / checkpoint_format, checkpoint_format=checkpoint_format, group_size=32
    )
    check_packed_moe(path, tmp_path, "cpu", count)
