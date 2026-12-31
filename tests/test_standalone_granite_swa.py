# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Granite SWA parity across full, windowed, and NoPE layers."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


@pytest.fixture(scope="module", params=[("granite_swa", None), ("granitemoe_swa", 64), ("granitemoe_swa", 0)])
def granite_swa_source(request, tmp_path_factory):
    from gptqmodel.models.local import local_model_loader
    from gptqmodel.models.ports.native.auto import NativeConfig
    from tests.test_llama_local_port import save_tokenizer

    family, shared = request.param
    root = tmp_path_factory.mktemp(family)
    settings = {
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
        "layer_rope_theta": [0, 1000, 10000],
        "sliding_window": 3,
        "embedding_multiplier": 2.5,
        "attention_multiplier": 1.5,
        "residual_multiplier": 0.55,
        "logits_scaling": 1.75,
        "attention_bias": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if shared is not None:
        settings.update(num_local_experts=4, num_experts_per_tok=2, shared_intermediate_size=shared)
    torch.manual_seed(320)
    model = local_model_loader(family).build(NativeConfig.build(family, **settings)).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.sinks.copy_(torch.tensor([-3, -1, 1, 3]))
    source = root / "dense"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")), save_original_format=False)
    save_tokenizer(source)
    projections_per_layer = 7 if shared is None else 4 + 4 * 3 + 2 * bool(shared)
    return source, family, projections_per_layer * len(model.model.layers)


@pytest.fixture(scope="module", params=["convert", "gptq"])
def granite_swa_checkpoint(granite_swa_source, request):
    source, family, count = granite_swa_source
    mode = request.param
    if mode == "gptq":
        mode = "calibrate_gptq_v2" if family == "granite_swa" else "convert_gptq_v2"
    return convert_sharded(source, source.parent / request.param, mode), count


@pytest.mark.parametrize("device", DEVICES)
def test_granite_swa_packed_logits_and_interleaved_generation(granite_swa_checkpoint, tmp_path, device):
    packed, projection_count = granite_swa_checkpoint
    check_packed_moe(packed, tmp_path, device, projection_count)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sink_attention_matches_explicit_zero_value(device, dtype):
    from gptqmodel_torch.attention import eager_gqa

    generator = torch.Generator(device=device).manual_seed(284)
    query = torch.randn(1, 4, 3, 8, device=device, generator=generator).to(dtype)
    key, value = torch.randn(2, 1, 2, 5, 8, device=device, generator=generator).to(dtype)
    mask = torch.tensor(
        [[False, False, False, False, False], [True, True, True, False, False], [False, True, True, True, True]],
        device=device,
    )
    sinks = torch.tensor([-3, -1, 1, 3], device=device, dtype=dtype)
    scale = 0.375

    heads = torch.tensor([0, 0, 1, 1], device=device)
    scores = ((query @ key[:, heads].transpose(-1, -2)) * scale).float().masked_fill(~mask, -torch.inf)
    sink_column = sinks[None, :, None, None].expand(1, -1, query.size(-2), -1)
    probabilities = torch.cat((scores, sink_column), dim=-1).softmax(dim=-1)[..., :-1]
    share = probabilities.sum(dim=-1, keepdim=True)
    # Keep the native rounding points at the conditional softmax and the final scale.
    conditional = probabilities / torch.where(share > 0, share, 1)
    expected = ((conditional.to(dtype) @ value[:, heads]) * share.to(dtype)).transpose(1, 2)
    for attention_mask in (mask, torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, -torch.inf)):
        actual, _ = eager_gqa(query, key, value, attention_mask, scale, 2, 0.0, False, sinks=sinks)
        tolerance = 1e-6 if dtype == torch.float32 else 2e-3
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_granite_swa_attention_matches_reference(device, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.native.granite_swa.configuration_granite_swa import GraniteSWAConfig
    from gptqmodel.models.ports.native.granite_swa.modeling_granite_swa import GraniteSWAAttn

    options = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "attention_multiplier": 0.25,
        "layer_types": ["full_attention"],
        "sliding_window": 8,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "rms_norm_eps": 1e-5,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "max_position_embeddings": 16,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    local_config = GraniteSWAConfig(**options)
    reference_config = transformers.GraniteSWAConfig(**options)
    local_config._attn_implementation = "eager"
    reference_config._attn_implementation = "eager"

    torch.manual_seed(1234)
    local = GraniteSWAAttn(local_config, layer_idx=0).eval()
    reference = transformers.models.granite_swa.modeling_granite_swa.GraniteSWAAttention(
        reference_config, layer_idx=0
    ).eval()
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
    local = local.to(device=device, dtype=dtype)
    reference = reference.to(device=device, dtype=dtype)
    hidden = hidden.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=dtype)

    actual, _ = local(hidden, None, attention_mask=mask)
    expected, _ = reference(hidden, None, attention_mask=mask)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)
