# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AWQ scale folding keeps transient scratch bounded without changing values."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.awq.quantize import scale as awq_scale


def _allocations(fn):
    """Return (result, [(op name, output numel, storage ptr), ...]) for one call."""

    class Recorder(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.events: list[tuple[str, int, int]] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            values = out if isinstance(out, tuple) else (out,)
            for value in values:
                if isinstance(value, torch.Tensor):
                    self.events.append(
                        (str(func), value.numel(), value.untyped_storage().data_ptr())
                    )
            return out

    with torch.inference_mode(), Recorder() as recorder:
        result = fn()
    return result, recorder.events


def _clamped_oracle(weight: torch.Tensor, max_val: torch.Tensor) -> torch.Tensor:
    """Independent elementwise clamp oracle that preserves NaN/inf IEEE behavior."""
    view = weight.reshape(*max_val.shape[:2], -1)
    return torch.where(
        view > max_val,
        max_val,
        torch.where(view < -max_val, -max_val, view),
    ).reshape(weight.shape)


def _clip_fixture(dtype, *, noncontiguous):
    out_features, in_features, groups = 8, 24, 3
    max_val = torch.rand(out_features, groups, 1).to(dtype)
    weight = (torch.rand(out_features, in_features) * 4 - 2).to(dtype)
    bound = max_val[0, 0, 0]
    weight[0, 0] = bound
    weight[0, 1] = -bound
    weight[0, 2] = torch.nextafter(bound, torch.tensor(float("inf"), dtype=dtype))
    weight[0, 3] = torch.nextafter(bound, torch.tensor(float("-inf"), dtype=dtype))
    weight[1, 0] = torch.tensor(float("inf"), dtype=dtype)
    weight[1, 1] = torch.tensor(float("-inf"), dtype=dtype)
    weight[1, 2] = torch.tensor(float("nan"), dtype=dtype)
    weight[1, 3] = torch.tensor(-0.0, dtype=dtype)

    layer = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    if noncontiguous:
        layer.weight.data = weight.t().contiguous().t()
    else:
        layer.weight.data = weight
    return nn.Sequential(layer), max_val


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("noncontiguous", [False, True], ids=["contiguous", "strided"])
def test_apply_clip_matches_oracle_in_place(dtype, noncontiguous):
    module, max_val = _clip_fixture(dtype, noncontiguous=noncontiguous)
    layer = module[0]
    original = layer.weight.detach().clone()
    expected = _clamped_oracle(original, max_val)
    before_storage = layer.weight.untyped_storage().data_ptr()

    awq_scale.apply_clip(module, [("0", max_val)])

    assert layer.weight.dtype is dtype
    assert layer.weight.shape == original.shape
    assert layer.weight.untyped_storage().data_ptr() == before_storage
    assert torch.allclose(layer.weight, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.cpu
def test_apply_clip_does_not_allocate_a_full_weight_plane():
    out_features, in_features, groups = 64, 256, 8
    layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    module = nn.Sequential(layer)
    max_val = torch.full((out_features, groups, 1), 0.5, dtype=torch.float16)
    weight_numel = layer.weight.numel()
    weight_ptr = layer.weight.untyped_storage().data_ptr()

    _, events = _allocations(lambda: awq_scale.apply_clip(module, [("0", max_val)]))

    oversized = [
        name for name, numel, ptr in events
        if numel >= weight_numel and ptr != weight_ptr
    ]
    assert oversized == [], f"apply_clip allocated a weight-sized temporary: {oversized}"


def _scale_module(dtype=torch.float32):
    module = nn.Module()
    module.prev = nn.Linear(8, 4, bias=False, dtype=dtype)
    module.fc_a = nn.Linear(4, 4, bias=False, dtype=dtype)
    module.fc_b = nn.Linear(4, 4, bias=False, dtype=dtype)
    with torch.no_grad():
        for linear in (module.prev, module.fc_a, module.fc_b):
            linear.weight.fill_(1.0)
    return module


@pytest.mark.cpu
def test_apply_scale_does_not_clone_a_shared_capture():
    torch.manual_seed(11)
    module = _scale_module(torch.float16)
    first = (torch.rand(4) + 0.5).half()
    second = (torch.rand(4) + 0.5).half()
    shared = torch.randn(4096, 4, dtype=torch.float16)
    original = shared.clone()
    features = {"fc_a": shared, "fc_b": shared}
    scales_list = [
        ("prev", ["fc_a"], first, 0.0),
        ("prev", ["fc_b"], second, 0.0),
    ]

    _, events = _allocations(
        lambda: awq_scale.apply_scale(module, scales_list, input_feat_dict=features)
    )

    cloned = [
        numel
        for name, numel, _ptr in events
        if name.startswith("aten.clone") and numel >= shared.numel()
    ]
    assert cloned == [], f"apply_scale cloned the shared capture: {cloned}"
    assert features["fc_a"] is shared
    assert features["fc_b"] is shared
    assert torch.equal(shared, original / second.view(1, -1))


@pytest.mark.cpu
def test_apply_scale_last_applied_group_wins_when_later_group_skips():
    torch.manual_seed(12)
    module = _scale_module(torch.float16)
    module.skip = nn.Identity()
    first = (torch.rand(4) + 0.5).half()
    second = (torch.rand(4) + 0.5).half()
    shared = torch.randn(32, 4, dtype=torch.float16)
    original = shared.clone()
    features = {"fc_a": shared, "fc_b": shared}
    scales_list = [
        ("prev", ["fc_a"], first, 0.0),
        ("skip", ["fc_b"], second, 0.0),
    ]

    awq_scale.apply_scale(module, scales_list, input_feat_dict=features)

    assert torch.equal(shared, original / first.view(1, -1))
    assert features["fc_a"] is shared
    assert features["fc_b"] is shared


@pytest.mark.cpu
@pytest.mark.parametrize("source", ["prev", "skip"])
def test_apply_scale_matches_unshared_control(source):
    torch.manual_seed(13)
    module = _scale_module(torch.float16)
    module.skip = nn.Identity()
    scales = (torch.rand(4) + 0.5).half()
    first = torch.randn(16, 4, dtype=torch.float16)
    second = torch.randn(16, 4, dtype=torch.float16)
    first_original = first.clone()
    second_original = second.clone()
    features = {"fc_a": first, "fc_b": second}

    awq_scale.apply_scale(
        module,
        [(source, ["fc_a", "fc_b"], scales, 0.0)],
        input_feat_dict=features,
    )

    if source == "prev":
        assert torch.equal(first, first_original / scales.view(1, -1))
        assert torch.equal(second, second_original / scales.view(1, -1))
    else:
        assert torch.equal(first, first_original)
        assert torch.equal(second, second_original)


@pytest.mark.cpu
def test_finite_fold_check_does_not_scan_the_whole_parameter_at_once():
    # 4 Mi elements is the production scan budget; exceed it with one layer.
    budget = 4 * 1024 * 1024
    out_features = 1024
    in_features = budget // out_features + 1025
    module = nn.Module()
    # scale_fc_fc needs fc1.weight rows == len(scales) and fc2.weight cols == len(scales).
    module.fc1 = nn.Linear(out_features, in_features, bias=False, dtype=torch.float16)
    module.fc2 = nn.Linear(out_features, in_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        module.fc1.weight.fill_(1.0)
    scales = torch.ones(out_features, dtype=torch.float16) * 2
    parameter_numel = module.fc1.weight.numel()
    assert parameter_numel > budget

    _, events = _allocations(
        lambda: awq_scale.scale_fc_fc(module.fc1, module.fc2, scales)
    )

    finite_planes = [
        numel for name, numel, _ptr in events if "isfinite" in name and numel >= parameter_numel
    ]
    assert finite_planes == [], (
        f"the finiteness check materialized the whole {parameter_numel}-element weight"
    )


def _parameter_module(parameter):
    module = nn.Module()
    module.weight = nn.Parameter(parameter)
    return module


@pytest.mark.cpu
@pytest.mark.parametrize("position", ["first", "boundary", "last"])
def test_finite_fold_check_checks_every_tile(position):
    rows = 64
    cols = 80_000  # 5.12M elements, larger than the 4 Mi element scan budget.
    parameter = torch.ones((rows, cols), dtype=torch.float16)
    # Each row is smaller than the tile budget; the whole tensor is larger.
    assert parameter.numel() > 4 * 1024 * 1024
    if position == "first":
        parameter[0, 0] = float("nan")
    elif position == "boundary":
        parameter[rows // 2, 0] = float("inf")
    else:
        parameter[-1, -1] = float("-inf")

    with pytest.raises(ValueError, match="non-finite parameter"):
        awq_scale._require_finite_fold([_parameter_module(parameter)], "test fold")


@pytest.mark.cpu
def test_finite_fold_check_accepts_finite_control():
    rows = 64
    cols = 80_000  # 5.12M elements, larger than the 4 Mi element scan budget.
    parameter = torch.ones((rows, cols), dtype=torch.float16)
    # The control must be larger than one tile yet finite.
    assert parameter.numel() > 4 * 1024 * 1024
    awq_scale._require_finite_fold([_parameter_module(parameter)], "test fold")
