# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def packed(request, tmp_path_factory):
    from transformers import FlintConfig, FlintForCausalLM

    root = tmp_path_factory.mktemp("flint")
    config = FlintConfig(
        vocab_size=96, hidden_size=64, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=5,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        mlp_only_layers=[0], num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, eos_token_id=None,
    )
    torch.manual_seed(601)
    model = FlintForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.sinks.copy_(torch.tensor([-0.5, 0.1, 0.8, 1.1]))
    source = root / "dense"
    model.save_pretrained(source, max_shard_size="48KB", save_original_format=True)
    write_tokenizer(source)
    names = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    assert "model.layers.0.self_attn.softmax_offset" in names
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in names
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_flint_cached_and_paged_decode(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device, atol=3e-3, rtol=4e-3)

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device=device, dtype=torch.float16)
    assert model.layer_windows == (None, 5, None)
    assert [layer.self_attn.use_rope for layer in model.model.layers] == [False, True, False]
    assert all(layer.self_attn.sinks.dtype == torch.float32 for layer in model.model.layers)
    assert model.model.layers[1].mlp.router.weight.dtype == torch.float32


def test_published_flint_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.flint import StandaloneFlint

    config = {"model_type": "flint", "quantization_config": {
        "quant_method": "awq", "bits": 4, "group_size": 128,
    }}
    with torch.device("meta"):
        model = StandaloneFlint(config)
        shapes, projections = _source_shapes(model)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "315914b789066c78f8acbf3ee1cc7aa8d1eae8278fde765a88d1fddc86ab91f4"
    assert (len(shapes), len(projections), model.layer_windows.count(513)) == (36734, 36439, 35)
