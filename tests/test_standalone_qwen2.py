# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen2 checkpoint bias and mixed-context cache regressions."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint
from tests.test_standalone_checkpoint_io import _dense, legacy_attention_names


@pytest.fixture
def dense_qwen(tmp_path):
    torch.manual_seed(257)
    source, weights = _dense(tmp_path)
    weights = legacy_attention_names(weights)
    config_file = source / "config.json"
    config = json.loads(config_file.read_text())
    config.update(model_type="qwen2", architectures=["Qwen2ForCausalLM"], num_hidden_layers=2,
                  use_sliding_window=True, sliding_window=3, layer_types=["sliding_attention", "full_attention"])
    for proj in ("q_proj", "k_proj", "v_proj"):
        name = f"model.layers.0.self_attn.{proj}"
        weights[name + ".bias"] = torch.randn(weights[name + ".weight"].shape[0])
    for name, weight in list(weights.items()):
        if name.startswith("model.layers.0."):
            weights[name.replace("layers.0.", "layers.1.")] = torch.randn_like(weight)
    config_file.write_text(json.dumps(config))
    return source, weights


@pytest.mark.parametrize("problem", ["missing_bias", "output_bias", "moe_head", "bad_schedule"])
def test_incompatible_qwen2_checkpoint_is_not_published(dense_qwen, tmp_path, problem):
    source, weights = dense_qwen
    config_file = source / "config.json"
    config = json.loads(config_file.read_text())
    if problem == "missing_bias":
        del weights["model.layers.0.self_attn.k_proj.bias"]
    elif problem == "output_bias":
        weights["model.layers.0.self_attn.o_proj.bias"] = torch.zeros(config["hidden_size"])
    elif problem == "moe_head":
        config["architectures"] = ["Qwen2MoeForCausalLM"]
    else:
        config["layer_types"] = ["full_attention", "linear_attention"]
    config_file.write_text(json.dumps(config))
    save_file(weights, source / "model.safetensors")
    destination = tmp_path / "packed"
    with pytest.raises(ValueError):
        quantize_checkpoint(source, destination, group_size=16)
    assert not destination.exists()


@torch.inference_mode()
def test_qwen2_mixed_cache_keeps_only_visible_tokens_per_layer(dense_qwen, tmp_path):
    source, weights = dense_qwen
    save_file(weights, source / "model.safetensors")
    model = load_checkpoint(quantize_checkpoint(source, tmp_path / "packed", group_size=16))
    ids = torch.randint(0, 16, (2, 20))
    padding = torch.ones_like(ids, dtype=torch.bool)
    padding[0, :4] = False
    positions = (padding.long().cumsum(-1) - 1).clamp_min(0)
    expected = model(ids, position_ids=positions, attention_mask=padding).logits
    start = 0
    cache = None
    for end in (7, 8, 17, 20):
        output = model(ids[:, start:end], position_ids=positions[:, start:end],
                       attention_mask=padding[:, :end], cache=cache, use_cache=True)
        torch.testing.assert_close(output.logits, expected[:, start:end], atol=1e-4, rtol=2e-4)
        cache = output.cache
        assert cache.get_seq_length() == end
        for layer, length in ((0, 2), (1, end)):
            for tensor in cache.layers[layer]:
                assert tensor.size(-2) == length
                assert tensor.untyped_storage().nbytes() == tensor.nbytes
        start = end


def test_qwen2_yarn_uses_context_ratio_when_factor_is_unspecified(dense_qwen, tmp_path):
    source, weights = dense_qwen
    save_file(weights, source / "model.safetensors")
    path = source / "config.json"
    config = json.loads(path.read_text())
    config.update(max_position_embeddings=256, rope_parameters={
        "rope_type": "yarn", "original_max_position_embeddings": 64, "factor": None,
    })
    path.write_text(json.dumps(config))
    model = load_checkpoint(quantize_checkpoint(source, tmp_path / "derived", group_size=16))
    assert model.rope["factor"] == 4
    config["rope_parameters"]["attention_factor"] = 0
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="attention_factor"):
        quantize_checkpoint(source, tmp_path / "invalid", group_size=16)
