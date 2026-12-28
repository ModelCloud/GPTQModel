# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent activation and packed-code oracles for Inkling 2 calibration."""

import json
from collections import defaultdict
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from gptqmodel_torch import calibration, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_inkling2 import _packed_dense_oracle, _reference, _write_source


_ATTN = ("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.gate_proj")
_CANONICAL_ATTN = {
    "q_proj.linear": "q.linear",
    "k_proj.linear": "k.linear",
    "v_proj.linear": "v.linear",
    "o_proj.gate_proj": "out.gate",
}
_DAMP = 0.05
_GROUP = 16


def _calibration_samples(media):
    inputs = [torch.tensor([[1, 7, 3, 6, 9], [4, 6, 2, 7, 8]]), torch.tensor([[3, 4, 9, 11, 5, 8, 2]])]
    if media:
        inputs[1][:, 1:3] = 47
        return [
            {"input_ids": inputs[0]},
            {"input_ids": inputs[1], "image_grid_thw": torch.tensor([[1, 1, 2]]),
             "pixel_values": torch.linspace(-1., 1., 2 * 4 * 4 * 3).reshape(2, 4, 4, 3)},
        ]
    return [{"input_ids": ids} for ids in inputs]


def _capture(model, media, layer_index, samples):
    backbone = model.model.language_model if media else model.model
    attention = backbone.layers[layer_index].self_attn
    visits = defaultdict(list)

    def hook(name):
        def collect(module, args):
            visits[name].append(args[0].flatten(0, 1).clone())
        return collect

    handles = [attention.get_submodule(name).register_forward_pre_hook(hook(name)) for name in _ATTN]
    try:
        for row in samples:
            model(**row, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return visits


def _packed_prefix(source, packed, backbone, limit):
    prefix = backbone + ".layers."
    state = packed.state_dict()
    for name, weight in source.state_dict().items():
        if name.startswith(prefix) and int(name.removeprefix(prefix).split(".")[0]) < limit:
            weight.copy_(state[name])


def _direct_gptq(weight, covariance):
    """Solve the tiny FP32 checkpoint in FP64, emitting codes in logical axes."""
    damping = covariance.diag().mean() * _DAMP
    order = covariance.diag().argsort(descending=True, stable=True)
    regularized = covariance[order][:, order] + torch.eye(len(order), dtype=covariance.dtype) * damping
    factor = torch.linalg.cholesky(torch.linalg.inv(regularized), upper=True)
    source = weight[:, order].clone()
    groups = source.unflatten(-1, (-1, _GROUP))
    low = groups.amin(-1).clamp_max(0)
    high = groups.amax(-1).clamp_min(0)
    # Fit in FP64 and round once to the checkpoint dtype.
    floor = torch.finfo(weight.dtype).tiny * torch.finfo(weight.dtype).eps
    scales = ((high.double() - low.double()) / 15).clamp_min(floor).to(weight.dtype)
    zeros = (-low / scales).round().clamp(0, 15)
    working = source.double()
    q = torch.empty_like(weight, dtype=torch.int64)
    group_index = torch.empty(len(order), dtype=torch.int32)
    for column, target in enumerate(order):
        group = column // _GROUP
        scale, zero = scales[:, group].double(), zeros[:, group].double()
        code = (working[:, column] / scale).round().add(zero).clamp(0, 15)
        decoded = (code - zero) * scale
        error = (working[:, column] - decoded) / factor[column, column]
        working[:, column + 1:] -= error[:, None] * factor[column, column + 1:]
        q[:, target] = code.long()
        group_index[target] = group
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    return {
        "qweight": (q.unflatten(-1, (-1, 8)) << shifts).sum(-1).to(torch.int32).T.contiguous(),
        "qzeros": (zeros.T.long().unflatten(-1, (-1, 8)) << shifts).sum(-1).to(torch.int32),
        "g_idx": group_index,
        "scales": scales.T.contiguous(),
    }


@pytest.mark.parametrize(("looped", "shared"), [(False, False), (True, True), (True, False)])
@pytest.mark.parametrize("media", [False, True])
@torch.inference_mode()
def test_inkling2_calibration_covariance_and_gptq_codes(tmp_path, looped, shared, media):
    source, destination = tmp_path / "source", tmp_path / "packed"
    oracle = _reference(looped, media)
    if looped and not shared:
        text_config = oracle.config.text_config if media else oracle.config
        text_config.loop_num_passes = 1
    _write_source(source, oracle)
    samples = _calibration_samples(media)
    rows = samples if media else [item["input_ids"] for item in samples]

    original = calibration._collect_stats
    captured = {}

    def observe(layer, groups, hidden, run):
        stats = original(layer, groups, hidden, run)
        for group, values in zip(groups, stats, strict=True):
            if group[0].startswith("self_attn."):
                assert (layer.layer_idx, group) not in captured
                captured[(layer.layer_idx, group)] = values.gram.double() / values.tokens, values.tokens
        return stats

    with patch.object(calibration, "_collect_stats", observe):
        quantize_checkpoint(source, destination, group_size=_GROUP, checkpoint_format="gptq_v2",
                            calibration_data=rows, desc_act=True, damp_percent=_DAMP)
    quant = json.loads((destination / "quantize_config.json").read_text())
    assert quant["true_sequential"] is (not shared)
    dense = _packed_dense_oracle(deepcopy(oracle), destination, "gptq_v2")
    # The shared core's snapshots see the packed prefix and original core.
    backbone = "model.language_model" if media else "model"
    prefix = backbone + ".layers.2.self_attn.q_proj.linear."
    q_weight = oracle.state_dict()[prefix + "weight"].clone()
    _packed_prefix(oracle, dense, backbone, 1 if shared else 2)
    visits = _capture(oracle, media, 2, samples)
    assert [t.size(0) for t in visits[_ATTN[0]]] == ([10, 10, 10, 7, 7, 7] if shared else [10, 7])
    assert all(torch.equal(q, gate) for q, gate in zip(visits[_ATTN[0]], visits[_ATTN[3]], strict=True))
    if shared:
        assert torch.equal(visits[_ATTN[0]][0], visits[_ATTN[1]][0])
        assert not torch.equal(visits[_ATTN[0]][1], visits[_ATTN[1]][1])
        assert not torch.equal(visits[_ATTN[1]][1], visits[_ATTN[2]][1])
    q_group = ("self_attn.q.linear", "self_attn.out.gate")
    for name in _ATTN[:3]:
        values = torch.cat(visits[name]).double()
        expected_covariance = values.T @ values / values.size(0)
        group = q_group if name == _ATTN[0] else ("self_attn." + _CANONICAL_ATTN[name],)
        actual_covariance, observed_rows = captured[(2, group)]
        assert observed_rows == values.size(0)
        torch.testing.assert_close(actual_covariance, expected_covariance, rtol=5e-4, atol=5e-6)

    if shared:
        first = torch.cat(visits[_ATTN[0]][::3]).double()
        actual, _ = captured[(2, q_group)]
        first_only = first.T @ first / first.size(0)
        assert not torch.allclose(first_only, actual, atol=1e-4)
        # The suffix sees the final pass through the completed packed core.
        _packed_prefix(oracle, dense, backbone, 4)
        suffix = torch.cat(_capture(oracle, media, 4, samples)[_ATTN[0]]).double()
        suffix_covariance, count = captured[(4, q_group)]
        assert count == suffix.size(0)
        torch.testing.assert_close(suffix_covariance, suffix.T @ suffix / count, rtol=5e-4, atol=5e-6)

    packed_tensors = dict(checkpoint_tensors(destination))
    inputs = torch.cat(visits[_ATTN[0]]).double()
    expected_codes = _direct_gptq(q_weight, inputs.T @ inputs / inputs.size(0))
    packed_prefix = backbone + ".layers.2.self_attn.q.linear."
    for key, bytes_or_values in expected_codes.items():
        assert torch.equal(packed_tensors[packed_prefix + key], bytes_or_values)

    reloaded = load_checkpoint(destination, dtype=torch.float32)
    sample = samples[-1]
    actual = reloaded(**sample, use_cache=True)
    expected = dense(**sample, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=2e-5, atol=3e-6)
    next_id = expected.logits[:, -1:].argmax(-1)
    torch.testing.assert_close(
        reloaded(next_id, cache=actual.cache, use_cache=True).logits,
        dense(next_id, cache=expected.cache, use_cache=True).logits, rtol=2e-5, atol=3e-6,
    )
