# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiMo-V2-Flash attention and initialization parity with Transformers."""

import pytest
import torch


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


def _options(attention_bias=False):
    return {
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "v_head_dim": 8,
        "vocab_size": 64,
        "layer_types": ["sliding_attention"],
        "mlp_layer_types": ["dense"],
        "sliding_window": 8,
        "attention_bias": attention_bias,
        "attention_dropout": 0.0,
        "attention_value_scale": 0.707,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 16,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("attention_bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mimo_v2_flash_attention_matches_reference(device, attention_bias, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.native.mimo_v2_flash.configuration_mimo_v2_flash import MiMoV2FlashConfig
    from gptqmodel.models.ports.native.mimo_v2_flash.modeling_mimo_v2_flash import MiMoV2FlashAttention

    options = _options(attention_bias=attention_bias)
    local_config = MiMoV2FlashConfig(**options)
    reference_config = transformers.MiMoV2FlashConfig(**options)
    local_config._attn_implementation = "eager"
    reference_config._attn_implementation = "eager"

    torch.manual_seed(1234)
    local = MiMoV2FlashAttention(local_config, layer_idx=0).eval()
    reference = transformers.models.mimo_v2_flash.modeling_mimo_v2_flash.MiMoV2FlashAttention(
        reference_config, layer_idx=0
    ).eval()
    assert local.out.bias is None
    assert reference.o_proj.bias is None
    with torch.no_grad():
        local.sinks.copy_(torch.tensor([-3.0, -1.0, 1.0, 3.0]))
        reference.sinks.copy_(local.sinks)
        for local_projection, reference_projection in (
            (local.q, reference.q_proj),
            (local.k, reference.k_proj),
            (local.v, reference.v_proj),
            (local.out, reference.o_proj),
        ):
            reference_projection.weight.copy_(local_projection.weight)
            if local_projection.bias is not None:
                reference_projection.bias.copy_(local_projection.bias)

    generator = torch.Generator().manual_seed(4321)
    hidden = torch.randn(2, 8, 32, generator=generator)
    mask = torch.zeros(1, 1, 8, 8)
    mask.masked_fill_(torch.ones(8, 8, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
    cos = torch.ones(1, 8, 8, dtype=dtype)
    sin = torch.zeros(1, 8, 8, dtype=dtype)
    local = local.to(device=device, dtype=dtype)
    reference = reference.to(device=device, dtype=dtype)
    hidden = hidden.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=dtype)
    cos = cos.to(device=device)
    sin = sin.to(device=device)

    actual, _ = local(hidden, (cos, sin), mask)
    expected, _ = reference(hidden, (cos, sin), mask)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)


def test_mimo_v2_flash_sinks_use_initializer_range():
    pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.native.mimo_v2_flash.configuration_mimo_v2_flash import MiMoV2FlashConfig
    from gptqmodel.models.ports.native.mimo_v2_flash.modeling_mimo_v2_flash import MiMoV2FlashForCausalLM

    options = _options()
    options["initializer_range"] = 0.2
    torch.manual_seed(7)
    model = MiMoV2FlashForCausalLM(MiMoV2FlashConfig(**options)).eval()
    sinks = model.model.layers[0].self_attn.sinks
    assert sinks.abs().max() > 0
