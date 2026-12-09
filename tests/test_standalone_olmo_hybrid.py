# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Olmo Hybrid checkpoint ownership and standalone mixed-cache inference."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


_TINY = {
    "model_type": "olmo_hybrid", "architectures": ["OlmoHybridForCausalLM"],
    "hidden_size": 64, "intermediate_size": 128, "vocab_size": 96, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "linear_num_key_heads": 4, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
    "layer_types": ["linear_attention", "full_attention"], "rope_parameters": {"rope_theta": None},
    "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "max_position_embeddings": 128,
}
_PACKED = {"quant_method": "gptq", "bits": 4, "group_size": 32, "checkpoint_format": "gptq_v2"}
_CONV = "model.layers.0.linear_attn."


@pytest.fixture(scope="module")
def dense_release(tmp_path_factory):
    from gptqmodel.models.ports.native.olmo_hybrid.configuration_olmo_hybrid import OlmoHybridConfig
    from gptqmodel.models.ports.native.olmo_hybrid.modeling_olmo_hybrid import OlmoHybridForCausalLM

    torch.manual_seed(356)
    model = OlmoHybridForCausalLM(OlmoHybridConfig(**_TINY)).eval().half()
    weights = dict(model.state_dict())
    conv = weights.pop(_CONV + "conv1d.weight")
    for branch, tensor in zip(("q", "k", "v"), conv.split((32, 32, 64)), strict=True):
        weights[_CONV + branch + "_conv1d.weight"] = tensor.clone()
    source = tmp_path_factory.mktemp("olmo-hybrid-release")
    mapping = {}
    names = sorted(weights)
    for i in range(3):
        filename = f"model-{i:05d}.safetensors"
        shard = {name: weights[name] for name in names[i::3]}
        save_file(shard, source / filename)
        mapping.update(dict.fromkeys(shard, filename))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    (source / "config.json").write_text(json.dumps(_TINY))
    save_tokenizer(source)
    return source, model, weights


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"])
def packed(dense_release, tmp_path_factory, request):
    return convert_sharded(dense_release[0], tmp_path_factory.mktemp("olmo-hybrid-packed") / "packed", request.param)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_olmo_hybrid_packed_reload_and_dispatch(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, projection_count=15, attention="sdpa")


@pytest.mark.parametrize("rope_parameters", [None, {"rope_theta": None}, {"rope_theta": None, "rope_type": "default"}])
@torch.inference_mode()
def test_olmo_hybrid_split_convolution_and_padding(dense_release, rope_parameters):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from gptqmodel_torch.olmo_hybrid import StandaloneOlmoHybrid

    class DenseOlmoHybrid(StandaloneOlmoHybrid):
        dense_projections = True

    source, reference, _ = dense_release
    model = DenseOlmoHybrid({**_TINY, "rope_parameters": rope_parameters}).half()
    state = dict(checkpoint_tensors(source, model=model))
    assert state.keys() == reference.state_dict().keys()
    assert torch.equal(state[_CONV + "conv1d.weight"], reference.state_dict()[_CONV + "conv1d.weight"])
    model.load_state_dict(state)
    assert model.rope is None
    ids = torch.tensor([[0, 0, 1, 7, 11, 16], [0, 1, 7, 11, 16, 29]])
    mask = ids != 0
    reference.config._attn_implementation = "sdpa"
    expected = reference(ids, attention_mask=mask, use_cache=False).logits
    actual = model(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual[mask], expected[mask], rtol=2e-3, atol=1e-3)
    prefill = model(ids[:, :-2], attention_mask=mask[:, :-2], use_cache=True)
    continuation = model(ids[:, -2:], attention_mask=mask, cache=prefill.cache).logits
    torch.testing.assert_close(continuation, actual[:, -2:], rtol=2e-3, atol=1e-3)
    assert prefill.cache.recurrent[0].shape == (2, 4, 8, 16)
    assert prefill.cache.layers[1][0].shape == (2, 2, ids.size(1), 16)


def test_olmo_hybrid_rejects_mixed_convolution(dense_release, tmp_path):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    _, reference, released_weights = dense_release
    source = tmp_path / "mixed"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(_TINY))
    weights = {**released_weights, _CONV + "conv1d.weight": reference.state_dict()[_CONV + "conv1d.weight"]}
    save_file(weights, source / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid Olmo Hybrid convolution layout"):
        quantize_checkpoint(source, tmp_path / "packed", group_size=32)


def test_olmo_hybrid_released_inventory():
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.olmo_hybrid import StandaloneOlmoHybrid

    # AllenAI base 4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf, plus the three SFT/DPO releases.
    config = {
        "model_type": "olmo_hybrid", "hidden_size": 3840, "intermediate_size": 11008, "vocab_size": 100352,
        "num_hidden_layers": 32, "num_attention_heads": 30, "quantization_config": {**_PACKED, "group_size": 128},
        "rope_parameters": {"rope_theta": None},
    }
    with torch.device("meta"):
        model = StandaloneOlmoHybrid(config)
    shapes, projections = _source_shapes(model)
    inventory = hashlib.sha256(json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()).hexdigest()
    assert inventory == "3f0610468254178b49bdb179d6aba503e89048df4b8f35339ca8d370ac82bd4e"
    assert len(shapes) == 475 and len(projections) == 248
    assert calibration_plan("olmo_hybrid").projection_keys(model) == projections
