# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMoE projection-wide normalization, QKV clipping, routing, and packed state."""

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["clipped_gqa", "full_mha"])
def olmoe_packed(request, tmp_path_factory):
    from transformers import OlmoeConfig, OlmoeForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    clipped = request.param == "clipped_gqa"
    config = OlmoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2 if clipped else 4,
        num_experts=4,
        num_experts_per_tok=2,
        clip_qkv=0.09 if clipped else None,
        norm_topk_prob=clipped,
        attention_bias=clipped,
        eos_token_id=2,
    )
    torch.manual_seed(4502)
    model = OlmoeForCausalLM(config)
    for layer in model.model.layers:
        for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
            with torch.no_grad():
                norm.weight.copy_(torch.linspace(0.4, 1.6, norm.weight.numel()))
    root = tmp_path_factory.mktemp(request.param)
    source, packed = root / "source", root / "packed"
    model.save_pretrained(source, save_original_format=False)
    save_tokenizer(source)
    _worker("convert", source, "cpu", packed)
    return source, packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_olmoe_awq_parity(olmoe_packed, tmp_path, device):
    check_packed_moe(olmoe_packed[1], tmp_path, device, 2 * (4 + 4 * 3))


@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_olmoe_gptq_parity(olmoe_packed, tmp_path, checkpoint_format):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    path = quantize_checkpoint(
        olmoe_packed[0], tmp_path / checkpoint_format, group_size=32, checkpoint_format=checkpoint_format
    )
    check_packed_moe(path, tmp_path, "cpu", 2 * (4 + 4 * 3))


def test_clipping_precedes_projection_wide_normalization():
    from gptqmodel_torch.olmoe import _OlmoeAttention

    config = {
        "model_type": "olmoe",
        "hidden_size": 16,
        "rms_norm_eps": 1e-5,
        "clip_qkv": 2.0,
        "quantization_config": {"quant_method": "awq"},
    }
    layer = _OlmoeAttention(config, 0, 2, 1, 8, 8)
    x = torch.arange(1, 17, dtype=torch.float32).view(1, 1, 16) / 3
    with torch.no_grad():
        eye = torch.eye(16)
        for key, weights in (("q_proj", eye), ("k_proj", eye[::2]), ("v_proj", -eye[::2])):
            dense = torch.nn.Linear(16, weights.size(0), bias=False)
            dense.weight.copy_(weights)
            setattr(layer, key, dense)
        q, k, v = layer.project_qkv(x)
        for output, inputs in ((q, x), (k, x[..., ::2])):
            clipped = inputs.clamp(-2, 2)
            torch.testing.assert_close(output, clipped / (clipped.square().mean(-1, keepdim=True) + 1e-5).sqrt())
        torch.testing.assert_close(v, (-x[..., ::2]).clamp(-2, 2))
