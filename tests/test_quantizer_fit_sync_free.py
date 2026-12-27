# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Weight-grid fits must not stall the device stream once per group.

``find_params`` runs once per quantization group. Materializing a Python
scalar or list as a CUDA tensor inside it performs a synchronous host-to-device
copy, which drains every queued kernel before the fit can continue. The
overflow-safe code bounds and the MSE shrink factors are pure functions of the
grid configuration, so they must stay scalar/device-resident and produce the
same bits as the explicit-tensor reference.
"""

import pytest
import torch

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.qqq import Quantizer as QQQQuantizer
from gptqmodel.quantization.quantizer import Quantizer, _finite_code_bounds


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _legacy_bounds(scale, zero, maxq_value, groupwise, value_limit):
    """The explicit-device-tensor implementation the fast paths must match."""

    if value_limit is None or maxq_value < 0:
        return None, None
    limit = torch.as_tensor(value_limit, dtype=scale.dtype, device=scale.device)
    usable = (
        torch.isfinite(scale) & (scale > 0)
        & torch.isfinite(limit) & (limit >= 0)
    )
    safe_scale = torch.where(usable, scale, torch.ones_like(scale))
    safe_limit = torch.where(usable, limit, torch.zeros_like(limit))
    steps = torch.floor(safe_limit / safe_scale).clamp_min(0)
    steps = torch.where(safe_scale * steps > safe_limit, steps - 1, steps).clamp_min(0)
    steps = torch.where(usable, steps, torch.full_like(steps, float(maxq_value)))
    if groupwise:
        lo = torch.clamp(-steps, min=-maxq_value)
        hi = torch.clamp(steps, max=maxq_value)
    else:
        lo = torch.clamp(zero - steps, 0, maxq_value)
        hi = torch.clamp(zero + steps, 0, maxq_value)
    return torch.minimum(lo, hi), hi


def _assert_same_bits(actual, expected, context):
    assert (actual is None) == (expected is None), context
    if actual is None:
        return
    assert actual.dtype == expected.dtype, (context, actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (context, actual.shape, expected.shape)
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ), context


@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("groupwise", [False, True])
@pytest.mark.parametrize(
    "limit",
    [
        65504.0,
        torch.finfo(torch.bfloat16).max,
        1e39,
        1.0,
        0.0,
        -0.0,
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_code_bounds_scalar_limit_matches_device_tensor_reference(scale_dtype, groupwise, limit):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = torch.tensor(
        [0.0, -1.0, 1e-30, 1e-5, 0.5, 1.0, 2.0, 1e10, float("inf"), float("nan"), -0.0, 1e38],
        dtype=scale_dtype,
        device=device,
    )
    zero = torch.tensor(
        [0.0, 7.0, -3.0, 15.0, 1.5, 8.0, 7.0, 0.0, 5.0, 5.0, 7.0, 7.0],
        dtype=scale_dtype,
        device=device,
    )
    expected = _legacy_bounds(scale, zero, 15, groupwise, limit)
    actual = _finite_code_bounds(scale, zero, 15, groupwise, limit)
    _assert_same_bits(actual[0], expected[0], "lo")
    _assert_same_bits(actual[1], expected[1], "hi")

    # A two-dimensional candidate grid, as the MSE shrink search builds, must
    # take the same scalar path without broadcasting the bound into rows x rows.
    wide_scale = scale.unsqueeze(0).repeat(3, 1)
    wide_zero = zero.unsqueeze(0).repeat(3, 1)
    wide_expected = _legacy_bounds(wide_scale, wide_zero, 15, groupwise, limit)
    wide_actual = _finite_code_bounds(wide_scale, wide_zero, 15, groupwise, limit)
    _assert_same_bits(wide_actual[0], wide_expected[0], "wide lo")
    _assert_same_bits(wide_actual[1], wide_expected[1], "wide hi")


def _record_host_scalar_transfers(monkeypatch):
    transfers = []
    original_tensor = torch.tensor
    original_as_tensor = torch.as_tensor

    def _is_cuda(device):
        return device is not None and torch.device(device).type == "cuda"

    def recording_tensor(*args, **kwargs):
        value = args[0] if args else kwargs.get("data")
        if not torch.is_tensor(value) and _is_cuda(kwargs.get("device")):
            transfers.append(("tensor", value))
        return original_tensor(*args, **kwargs)

    def recording_as_tensor(*args, **kwargs):
        value = args[0] if args else kwargs.get("data")
        if not torch.is_tensor(value) and _is_cuda(kwargs.get("device")):
            transfers.append(("as_tensor", value))
        return original_as_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", recording_tensor)
    monkeypatch.setattr(torch, "as_tensor", recording_as_tensor)
    return transfers


@CUDA
@pytest.mark.parametrize("mse", [0.0, 2.0])
def test_gptq_group_fit_does_not_transfer_host_scalars(monkeypatch, mse):
    device = torch.device("cuda")
    quantizer = Quantizer(
        QuantizeConfig(bits=4, group_size=128, desc_act=False, act_group_aware=True, mse=mse)
    )
    quantizer.configure(perchannel=True)
    weight = torch.randn(64, 128, device=device)
    limit = float(torch.finfo(torch.bfloat16).max)

    # The first MSE fit builds the constant shrink grid once; subsequent groups
    # must reuse it without another host transfer.
    quantizer.find_params(weight, weight=True, scale_min=2.0**-24, value_limit=limit)
    torch.cuda.synchronize()

    transfers = _record_host_scalar_transfers(monkeypatch)
    quantizer.find_params(weight, weight=True, scale_min=2.0**-24, value_limit=limit)
    torch.cuda.synchronize()

    assert not transfers, transfers


@CUDA
@pytest.mark.parametrize("mse", [False, True])
def test_qqq_group_fit_does_not_transfer_host_scalars(monkeypatch, mse):
    device = torch.device("cuda")
    quantizer = QQQQuantizer(
        QuantizeConfig(bits=4, group_size=128, desc_act=False, act_group_aware=False, mse=2.0 if mse else 0.0)
    )
    quantizer.configure(4, perchannel=True, sym=True, groupsize=128, mse=mse, norm=2.4)
    weight = torch.randn(64, 128, device=device)
    limit = float(torch.finfo(torch.bfloat16).max)

    quantizer.find_params(weight, weight=True, value_limit=limit)
    torch.cuda.synchronize()

    transfers = _record_host_scalar_transfers(monkeypatch)
    quantizer.find_params(weight, weight=True, value_limit=limit)
    torch.cuda.synchronize()

    assert not transfers, transfers
