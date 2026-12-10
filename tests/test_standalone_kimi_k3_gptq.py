# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""K3 sequential calibration compared with dense full-model activation replay."""

import json
from collections import defaultdict
from unittest.mock import patch

import pytest
import torch

from tests.test_standalone_inkling2_gptq import _DAMP, _direct_gptq
from tests.test_standalone_kimi_k3 import _GROUP, _converted_reference, _tiny_source
from tests.test_standalone_kimi_k3_media import _media_requests, _tiny_media_source


_TARGETS = {
    (2, "self_attn.q_proj"): "self_attn.q_proj",
    (3, "self_attn.kv_b_proj"): "self_attn.kv_b_proj",
    (3, "mlp.routed_expert_down_proj"): "block_sparse_moe.routed_expert_down_proj",
}


@pytest.mark.parametrize("media", [False, True])
@torch.inference_mode()
def test_kimi_k3_attention_residual_calibration(tmp_path, media):
    from datashoal import SafeTensors

    from gptqmodel_torch import calibration, load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    torch.manual_seed(418)
    factory = _tiny_media_source if media else _tiny_source
    dense, config, native, original = factory()
    source, packed = tmp_path / "source", tmp_path / "packed"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", native, metadata={"format": "pt"})

    samples = [{"input_ids": torch.randint(1, 31, (1, length))} for length in (9, 12, 14)]
    if media:
        image, video = _media_requests("cpu")[:2]
        video[1]["grid_thws"] = torch.tensor([[2, 2, 2]])
        video[1]["pixel_values"] = video[1]["pixel_values"][:8]
        pair = {"input_ids": torch.cat((image[0], video[0]))}
        pair.update({key: torch.cat((image[1][key], video[1][key])) for key in image[1]})
        calibrating = [*samples, pair]
        samples.extend({"input_ids": ids, **options} for ids, options in (image, video))
    else:
        calibrating = [row["input_ids"] for row in samples]
    captured = {}
    collect_stats = calibration._collect_stats

    def record(layer, groups, hidden, run):
        stats = collect_stats(layer, groups, hidden, run)
        for group, values in zip(groups, stats, strict=True):
            key = (layer.index, group[0])
            if key in _TARGETS:
                assert key not in captured
                captured[key] = values.gram.double() / values.tokens, values.tokens
        return stats

    with patch.object(calibration, "_collect_stats", record):
        quantize_checkpoint(source, packed, group_size=_GROUP, checkpoint_format="gptq_v2",
                            calibration_data=calibrating, desc_act=True, damp_percent=_DAMP)
    assert json.loads((packed / "quantize_config.json").read_text())["true_sequential"]

    text = dense.language_model if media else dense
    q_key = "model.layers.2.self_attn.q_proj"
    q_weight = original[q_key + ".weight"].clone()
    text.load_state_dict(_converted_reference(packed, "gptq_v2", original), strict=True)
    observed = defaultdict(list)

    def hook(key):
        def capture(module, args):
            observed[key].append(args[0].reshape(-1, module.in_features).double())
        return capture

    handles = [
        text.model.layers[index].get_submodule(path).register_forward_pre_hook(hook((index, name)))
        for (index, name), path in _TARGETS.items()
    ]
    try:
        for sample in samples:
            dense(**sample, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert observed.keys() == captured.keys() == _TARGETS.keys()
    for key, rows in observed.items():
        inputs = torch.cat(rows)
        covariance, count = captured[key]
        assert count == inputs.size(0)
        torch.testing.assert_close(covariance, inputs.T @ inputs / count, rtol=5e-4, atol=5e-6)

    inputs = torch.cat(observed[(2, "self_attn.q_proj")])
    values = dict(checkpoint_tensors(packed))
    for key, expected in _direct_gptq(q_weight, inputs.T @ inputs / inputs.size(0)).items():
        assert torch.equal(values[f"language_model.{q_key}.{key}"], expected)

    runtime = load_checkpoint(packed, dtype=torch.float32)
    sample = samples[-1]
    actual = runtime(**sample, use_cache=True)
    expected = dense(**sample, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=2e-4, atol=2e-6)
    token = expected.logits[:, -1:].argmax(-1)
    torch.testing.assert_close(
        runtime(token, cache=actual.cache, use_cache=True).logits,
        dense(token, cache=expected.past_key_values, use_cache=True).logits,
        rtol=2e-4, atol=2e-6,
    )
