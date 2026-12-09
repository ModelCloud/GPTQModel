# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise standalone K2-Horizon conversion, cache rounding, and sparse values."""

import pytest
import torch

from tests.test_k2_horizon_local_port import variant_config
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=[
    ("yarn", "convert"),
    ("moe", "convert_gptq_v2"),
    ("mova", "calibrate_gptq_v2"),
], ids=["dense-yarn-awq", "sparse-partial-gptq", "mova-calibrated-gptq"])
def horizon_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.k2_horizon import K2HorizonForCausalLM

    variant, mode = request.param
    source = tmp_path_factory.mktemp(variant) / "dense"
    settings = {"rope_head_dim": 8 if variant == "moe" else 16}
    if variant == "mova":
        settings["query_key_norm"] = True
    config = variant_config(variant, vocab_size=96, hidden_size=64, intermediate_size=96, head_dim=16,
                            moe_intermediate_size=64, **settings)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(1717)
        model = K2HorizonForCausalLM(config).eval()
        for name, param in model.named_parameters():
            if name.endswith(("mlp.gate.bias", "self_attn.v_router.bias")):
                param.copy_(torch.linspace(-0.1, 0.1, param.numel()))
        model.to(torch.bfloat16).save_pretrained(source)
    save_tokenizer(source)
    packed = source.with_name("packed")
    _worker(mode, source, "cpu", packed)
    return packed, variant


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_horizon_packed_parity_and_cached_logits(horizon_checkpoint, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    packed, variant = horizon_checkpoint
    compare_decoding(packed, tmp_path, device)
    model = load_checkpoint(packed, device=device, dtype=torch.bfloat16)
    if variant == "mova":
        layer = model.model.layers[1]
        assert layer.self_attn.v_router.bias.dtype == layer.mlp.gate.bias.dtype == torch.float32
        assert "v_proj" not in dict(layer.self_attn.named_children())

    ids = torch.arange(19, device=device).mul(43).remainder(model.config["vocab_size"])[None]
    end = model.config["max_position_embeddings"]
    positions = torch.arange(end - ids.size(1), end, device=device)[None]
    full = model(ids, position_ids=positions).logits
    prefix = model(ids[:, :7], position_ids=positions[:, :7], use_cache=True)
    tail = model(ids[:, 7:], position_ids=positions[:, 7:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(tail.logits, full[:, 7:], rtol=0, atol=0)
    assert prefix.cache is tail.cache
    assert all(key.shape[-2] == ids.size(1) for key, _ in tail.cache.layers.values())
