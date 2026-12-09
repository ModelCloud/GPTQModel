# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise Ripple's independent decode and value-residual calibration routes."""

import hashlib
import json

import pytest
import torch

from tests.test_llama_local_port import save_tokenizer
from tests.test_ricursive_local_port import _model
from tests.test_standalone_llama import _CALIBRATION_IDS, _worker
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_standalone_moe_calibration import _capture_inputs, _column_groups


@pytest.fixture(scope="module")
def ripple_source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ripple") / "source"
    model = _model(vocab_size=96, hidden_size=64, intermediate_size=96, head_dim=16, embed_scale=12).half()
    with torch.no_grad():
        # Make the seed dominate the value stream so sharing the query's
        # activation ordering would alter the stored column groups.
        model.model.layers[1].self_attn.value_res_lambda.fill_(-6)
    model.save_pretrained(folder)
    save_tokenizer(folder)
    return folder


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"],
                ids=["awq", "gptq-v2", "calibrated-gptq-v2"])
def packed_ripple(request, ripple_source):
    result = ripple_source.parent / request.param
    _worker(request.param, ripple_source, "cpu", result)
    return result


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_ripple_packed_cache_and_dispatch(packed_ripple, tmp_path, device):
    check_packed_moe(packed_ripple, tmp_path, device, projection_count=16, attention="sdpa")


@torch.inference_mode()
def test_ripple_calibrates_values_from_original_embeddings(ripple_source, tmp_path):
    from gptqmodel_torch import load_checkpoint

    packed = tmp_path / "calibrated"
    _worker("calibrate_gptq_v2", ripple_source, "cpu", packed)
    model = load_checkpoint(packed)
    names = ("model.layers.1.self_attn.v_proj", "model.layers.1.self_attn.q_proj", "model.layers.1.self_attn.g_proj")
    rows = _capture_inputs(model, names, _CALIBRATION_IDS)
    for name in names:
        assert torch.equal(model.get_submodule(name).g_idx, _column_groups(rows[name], group_size=32)), name
    assert not torch.equal(model.get_submodule(names[0]).g_idx, model.get_submodule(names[1]).g_idx)
    assert torch.equal(model.get_submodule(names[1]).g_idx, model.get_submodule(names[2]).g_idx)


@pytest.mark.parametrize("window", [None, 1, 4])
@pytest.mark.parametrize("use_valres", [True, False])
@torch.inference_mode()
def test_ripple_dense_geometry_and_rotary(window, use_valres):
    from gptqmodel_torch.ricursive import StandaloneRicursive
    from tests.test_ricursive_local_port import _oracle

    reference = _model(sliding_window=window, use_valres=use_valres, use_gated_attention=use_valres)

    class DenseRipple(StandaloneRicursive):
        dense_projections = True

    model = DenseRipple(reference.config.to_dict())
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.arange(3, 24)[None]
    pos = 1048555 + torch.arange(ids.size(-1))[None]
    output = model(ids, position_ids=pos, use_cache=True)
    expected_logits, expected_cache = _oracle(reference, ids, positions=pos)
    torch.testing.assert_close(output.logits, expected_logits, atol=3e-6, rtol=2e-5)
    for index, window in enumerate(model.layer_windows):
        for value, expected in zip(output.cache.layers[index], expected_cache[index], strict=True):
            if window is not None:
                expected = expected[..., expected.size(-2) - (window - 1):, :]
            torch.testing.assert_close(value, expected, atol=3e-6, rtol=2e-5)


def test_ripple_released_shape_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.ricursive import StandaloneRicursive

    config = {
        "model_type": "ricursive", "architectures": ["RicursiveForCausalLM"],
        "hidden_size": 5120, "intermediate_size": 40960, "num_hidden_layers": 80, "head_dim": 128,
        "num_attention_heads": 80, "num_key_value_heads": 8, "vocab_size": 100352, "use_valres": True,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneRicursive(config)
    shapes, projections = _source_shapes(model)
    assert (len(shapes), len(projections)) == (1203, 640)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Both pinned BF16 releases have the same complete physical shape inventory.
    assert digest == "42ea993abc96d415e59d0e3a7c50798541f952a7e9aaa34b45a980fbc9ba715e"
