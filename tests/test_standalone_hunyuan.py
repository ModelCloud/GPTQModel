# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Hunyuan packed text conversion, reload, and paged generation."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


RELEASED_ROPE = {"type": "dynamic", "alpha": 1000.0, "factor": 1.0, "beta_fast": 32,
                 "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0}


@pytest.fixture(scope="module", params=["hunyuan_v1_dense", "hunyuan_v1_moe"])
def source(request, tmp_path_factory):
    from gptqmodel.models.local import local_model_loader
    from gptqmodel.models.ports.native.auto import NativeConfig
    from tests.test_llama_local_port import save_tokenizer

    family = request.param
    settings = {
        "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "max_position_embeddings": 16, "tie_word_embeddings": True, "attention_bias": True,
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    }
    if family.endswith("_moe"):
        settings.update(num_experts=4, moe_topk=[2, 3])
    else:
        settings["hidden_act"] = "gelu"
    torch.manual_seed(76)
    model = local_model_loader(family).build(NativeConfig.build(family, **settings)).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.query_layernorm.weight.uniform_(0.4, 1.6)
            layer.self_attn.key_layernorm.weight.uniform_(0.4, 1.6)
            if family.endswith("_moe"):
                layer.mlp.router.wg.float()
                layer.mlp.router.wg.weight.add_(torch.linspace(-2e-5, 2e-5, settings["hidden_size"]))
    path = tmp_path_factory.mktemp(family) / "source"
    model.save(path, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")), save_original_format=False)
    save_tokenizer(path)
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("rope_parameters", None)
    config.update(rope_scaling=RELEASED_ROPE, rope_theta=10000.0, use_qk_norm=True)
    config_path.write_text(json.dumps(config))
    return path, family


@pytest.fixture(scope="module", params=["awq", "gptq"])
def packed(source, request):
    path, family = source
    moe = family.endswith("_moe")
    mode = "convert" if request.param == "awq" else ("convert_gptq_v2" if moe else "calibrate_gptq_v2")
    return convert_sharded(path, path.parent / mode, mode), 2 * (7 + 12 * moe)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_hunyuan_packed_cached_and_interleaved(packed, tmp_path, device):
    path, count = packed
    check_packed_moe(path, tmp_path, device, count, attention="sdpa")


def test_hunyuan_fixed_alpha_matches_published_rotary_rule(packed):
    from gptqmodel_torch import load_checkpoint

    path, _ = packed
    model = load_checkpoint(path)
    positions = torch.tensor([[1, 15, 16, 32], [0, 4, 56, 128]])
    powers = torch.arange(0, 16, 2, dtype=torch.float32) / 16
    base = 10000 * 1000 ** (16 / 14)
    angles = positions.unsqueeze(-1).float() / base ** powers
    phase = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    cos, sin = model.rotary_embeddings(positions, torch.float32)
    torch.testing.assert_close(cos, phase.cos(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin, phase.sin(), atol=1e-6, rtol=1e-6)
    if model.family == "hunyuan_v1_moe":
        assert [layer.mlp.top_k for layer in model.model.layers] == [2, 3]
        assert all(layer.mlp.router.wg.weight.dtype == torch.float32 for layer in model.model.layers)
