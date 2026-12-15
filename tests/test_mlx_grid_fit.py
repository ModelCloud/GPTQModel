# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The fused Metal grid fit must reproduce ``Quantizer.find_params`` exactly.

Accuracy is the contract: the kernel replaces ``aminmax``, ``_affine_scale``,
``_floor_scale_for_storage`` and ``_finite_code_bounds`` in one dispatch, so
every one of those has to come out bit-identical or the grid silently changes.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn


mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="the grid fit kernel needs Metal"
)

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.mlx_grid_fit import grid_fit_available
from gptqmodel.quantization.quantizer import Quantizer
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


@pytest.fixture(autouse=True)
def _fresh_kernel_policy():
    configure_kernel(None)
    try:
        yield
    finally:
        configure_kernel(None)


SCALE_FLOOR = 1e-8
VALUE_LIMIT = 65504.0
ROWS = 4096


def _identical(left, right) -> bool:
    """Bitwise equality that also treats ``NaN`` as equal to itself."""

    return bool(
        torch.equal(torch.nan_to_num(left, nan=0.0), torch.nan_to_num(right, nan=0.0))
        and torch.equal(left.isnan(), right.isnan())
    )


def _fit(bits, sym, group, x, *, scale_min=SCALE_FLOOR, value_limit=VALUE_LIMIT, disable):
    configure_kernel(KernelConfig(mlx_grid_fit=disable != "1"))
    quantizer = Quantizer(QuantizeConfig(bits=bits, group_size=group, sym=sym))
    quantizer.configure(perchannel=True)
    quantizer.find_params(
        x, weight=True, scale_min=scale_min, value_limit=value_limit
    )
    return (
        quantizer.scale.clone(),
        quantizer.zero.clone(),
        quantizer.code_lo.clone() if quantizer.code_lo is not None else None,
        quantizer.code_hi.clone() if quantizer.code_hi is not None else None,
    )


@pytest.mark.parametrize("bits", (2, 3, 4, 8))
@pytest.mark.parametrize("sym", (True, False))
@pytest.mark.parametrize("group", (128, 64))
@pytest.mark.parametrize("magnitude", (0.02, 1e-30, 6e4))
def test_grid_matches_the_torch_fit(bits, sym, group, magnitude):
    torch.manual_seed(0)
    x = (torch.randn(ROWS, group) * magnitude).to("mps")

    expected = _fit(bits, sym, group, x, disable="1")
    actual = _fit(bits, sym, group, x, disable="0")

    for name, want, got in zip(("scale", "zero", "code_lo", "code_hi"), expected, actual):
        if want is None:
            assert got is None, name
        else:
            assert torch.equal(want, got), name


@pytest.mark.parametrize("sym", (True, False))
def test_grid_matches_on_degenerate_rows(sym):
    torch.manual_seed(0)
    nan_row = torch.full((1, 128), float("nan"))
    inf_row = torch.full((1, 128), float("inf"))
    bf16_row = torch.tensor([[2.0**127] * 64 + [-(2.0**127)] * 64])
    cases = {
        "zeros": torch.zeros(ROWS, 128),
        "all_negative": -torch.rand(ROWS, 128),
        "nan": torch.cat([torch.randn(ROWS - 1, 128), nan_row], 0),
        "inf": torch.cat([torch.randn(ROWS - 1, 128), inf_row], 0),
        "bf16_extremes": torch.cat([torch.randn(ROWS - 1, 128), bf16_row], 0),
        "subnormal": torch.randn(ROWS, 128) * 1e-45,
    }

    for label, x in cases.items():
        x = x.to("mps")
        expected = _fit(4, sym, 128, x, disable="1")
        actual = _fit(4, sym, 128, x, disable="0")
        for name, want, got in zip(("scale", "zero", "code_lo", "code_hi"), expected, actual):
            assert _identical(want, got), f"{label}:{name}"


def test_grid_accepts_a_per_row_limit():
    torch.manual_seed(0)
    x = (torch.randn(ROWS, 128) * 6e4).to("mps")
    limits = (torch.rand(ROWS) * 70000).to("mps")

    expected = _fit(4, True, 128, x, value_limit=limits, disable="1")
    actual = _fit(4, True, 128, x, value_limit=limits, disable="0")

    for name, want, got in zip(("scale", "zero", "code_lo", "code_hi"), expected, actual):
        assert torch.equal(want, got), name


def test_grid_without_a_limit_returns_no_code_bounds():
    torch.manual_seed(0)
    x = (torch.randn(ROWS, 128) * 0.02).to("mps")

    expected = _fit(4, True, 128, x, value_limit=None, disable="1")
    actual = _fit(4, True, 128, x, value_limit=None, disable="0")

    assert expected[2] is None and actual[2] is None
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])


def test_gate_leaves_small_and_activation_fits_on_torch():
    configure_kernel(KernelConfig(mlx_grid_fit=True))
    quantizer = Quantizer(QuantizeConfig(bits=4, group_size=128))
    quantizer.configure(perchannel=True)

    small = torch.randn(64, 128, device="mps")
    assert quantizer._mlx_grid_fit_supported(small, True) is False

    large = torch.randn(ROWS, 128, device="mps")
    assert quantizer._mlx_grid_fit_supported(large, True) is True
    # Activation fits transpose and reshape differently, so they stay eager.
    assert quantizer._mlx_grid_fit_supported(large, False) is False

    configure_kernel(KernelConfig(mlx_grid_fit=False))
    assert grid_fit_available() is False
    assert quantizer._mlx_grid_fit_supported(large, True) is False


def _solve(size, *, disable, iters=1):
    configure_kernel(KernelConfig(mlx_grid_fit=disable != "1"))
    torch.manual_seed(0)
    device = torch.device("mps")
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device=device).eval()
    layer.weight.data.copy_(
        torch.randn(
            size, size, dtype=torch.float16, generator=torch.Generator().manual_seed(1)
        )
    )
    x = torch.randn(
        32, size, dtype=torch.float16, generator=torch.Generator().manual_seed(2)
    ).to(device)
    x[:, 0] *= 30.0
    solver = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=128))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    weight, _s, _z, _g, _e, avg_loss, *_ = solver.quantize()
    return weight.clone(), avg_loss


def test_layer_is_bit_identical_without_the_fused_fit():
    eager = _solve(1024, disable="1")
    fused = _solve(1024, disable="0")

    assert torch.equal(fused[0], eager[0])
    assert fused[1] == eager[1]


def test_mse_grid_keeps_the_torch_fit():
    """The kernel fits the plain grid, so an ``mse`` config must not take it.

    ``find_params`` returns as soon as the fused fit has run, which would skip
    the MSE shrink entirely and silently ignore the configured objective.
    """

    from gptqmodel.quantization.quantizer import Quantizer

    torch.manual_seed(0)
    x = torch.randn(4096, 128) * 3
    fitted = {}
    for device in ("cpu", "mps"):
        quantizer = Quantizer(QuantizeConfig(bits=4, group_size=128, mse=2.5))
        quantizer.configure(perchannel=True)
        source = x.clone() if device == "cpu" else x.clone().to(device)
        assert quantizer._mlx_grid_fit_supported(source, True) is False
        quantizer.find_params(source, weight=True)
        fitted[device] = quantizer.scale.cpu()

    assert torch.equal(fitted["mps"], fitted["cpu"])
