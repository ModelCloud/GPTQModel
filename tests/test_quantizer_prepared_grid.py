# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The cached quantizer grid must be the grid the sanitizing entry point builds."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.qqq import Quantizer as QQQQuantizer
from gptqmodel.quantization.quantizer import (
    FitLimits,
    Quantizer,
    _replace_zero_scale,
    quantize,
)


BITS = (2, 3, 4, 8)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def _quantizer(bits: int, *, sym: bool = True, group_size: int = 128) -> Quantizer:
    quantizer = Quantizer(QuantizeConfig(bits=bits, sym=sym, group_size=group_size))
    quantizer.configure(perchannel=True)
    return quantizer


def _state_transfer_quantizer(quantizer_cls):
    if quantizer_cls is QQQQuantizer:
        quantizer = quantizer_cls(
            QuantizeConfig(bits=4, group_size=128, sym=True)
        )
        quantizer.configure(4, perchannel=True, sym=True, groupsize=128)
    else:
        quantizer = quantizer_cls(
            QuantizeConfig(bits=4, group_size=128, sym=True)
        )
        quantizer.configure(perchannel=True)
    return quantizer


@pytest.mark.parametrize("bits", BITS)
def test_quantize_matches_the_sanitizing_entry_point(bits):
    generator = torch.Generator().manual_seed(bits)
    x = torch.randn(256, 1, generator=generator)
    quantizer = _quantizer(bits)

    for trial in range(4):
        quantizer.find_params(x)
        if trial == 2:
            # Exercise the zero-scale replacement the cache hoists.
            quantizer.scale[0] = 0.0

        actual = quantizer.quantize(x)
        expected = quantize(
            x,
            quantizer.scale,
            quantizer.zero,
            quantizer._maxq_value,
            quantizer.requires_groupwise_processing(),
            code_lo=quantizer.code_lo,
            code_hi=quantizer.code_hi,
        )

        assert torch.equal(actual, expected)


def test_prepared_grid_is_reused_within_a_group():
    quantizer = _quantizer(4)
    quantizer.find_params(torch.randn(256, 1, generator=torch.Generator().manual_seed(0)))

    first = quantizer._prepared_grid()
    second = quantizer._prepared_grid()

    assert first[0] is second[0]
    assert first[1] is second[1]


def test_find_params_invalidates_the_prepared_grid():
    quantizer = _quantizer(4)
    generator = torch.Generator().manual_seed(0)
    quantizer.find_params(torch.randn(256, 1, generator=generator))
    before = quantizer._prepared_grid()[0]

    quantizer.find_params(torch.randn(256, 1, generator=generator) * 4.0)
    after = quantizer._prepared_grid()[0]

    assert not torch.equal(before, after)


def test_state_dict_load_invalidates_the_prepared_grid():
    """A copy into the existing buffers keeps their ids but changes the grid."""

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(256, 1, generator=generator)

    source = _quantizer(4)
    source.find_params(x)
    # Force a zero scale so the sanitized grid differs from the raw one.
    source.scale[0] = 0.0

    target = _quantizer(4)
    target.find_params(x * 3.0)
    target.quantize(x)  # populate the cache for the stale grid
    target.load_state_dict(source.state_dict())

    assert torch.equal(target.quantize(x), source.quantize(x))


def _reference_quantize(quantizer: Quantizer, x: torch.Tensor) -> torch.Tensor:
    return quantize(
        x,
        quantizer.scale,
        quantizer.zero,
        quantizer._maxq_value,
        quantizer.requires_groupwise_processing(),
        code_lo=quantizer.code_lo,
        code_hi=quantizer.code_hi,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_in_place_scale_update_invalidates_the_prepared_grid(device):
    """A direct mutation keeps the buffer ids but changes the fitted grid."""

    quantizer = _quantizer(4, group_size=16)
    generator = torch.Generator().manual_seed(11124)
    x = torch.randn(64, 16, generator=generator).to(device)
    quantizer.find_params(x, weight=True)
    before = quantizer.quantize(x).clone()
    expected_before = _reference_quantize(quantizer, x)
    assert torch.equal(before, expected_before)

    quantizer.scale.mul_(2.0)
    expected = _reference_quantize(quantizer, x)

    assert not torch.equal(before, expected)
    assert torch.equal(quantizer.quantize(x), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_in_place_zero_update_invalidates_the_prepared_grid(device):
    """The cached sanitized zero must follow an in-place zero-point update."""

    quantizer = _quantizer(4, sym=False, group_size=16)
    generator = torch.Generator().manual_seed(11124)
    x = torch.randn(64, 16, generator=generator).to(device)
    quantizer.find_params(x, weight=True)
    before = quantizer.quantize(x).clone()
    expected_before = _reference_quantize(quantizer, x)
    assert torch.equal(before, expected_before)

    quantizer.zero.add_(1.0)
    expected = _reference_quantize(quantizer, x)

    assert not torch.equal(before, expected)
    assert torch.equal(quantizer.quantize(x), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_in_place_updates_under_inference_mode_invalidate_the_grid(device):
    """GPTQ runs under inference mode; mutations there must still invalidate."""

    quantizer = _quantizer(4, sym=False, group_size=16)
    generator = torch.Generator().manual_seed(11124)
    x = torch.randn(64, 16, generator=generator).to(device)

    with torch.inference_mode():
        quantizer.find_params(x, weight=True)
        before = quantizer.quantize(x).clone()
        assert torch.equal(before, _reference_quantize(quantizer, x))

        quantizer.zero.add_(1.0)
        zero_expected = _reference_quantize(quantizer, x)
        assert not torch.equal(before, zero_expected)
        assert torch.equal(quantizer.quantize(x), zero_expected)

        quantizer.scale.mul_(2.0)
        scale_expected = _reference_quantize(quantizer, x)
        assert not torch.equal(zero_expected, scale_expected)
        assert torch.equal(quantizer.quantize(x), scale_expected)


@pytest.mark.parametrize("device", DEVICES)
def test_prepared_grid_is_reused_under_inference_mode(device):
    """Inference-mode fits keep the group cache instead of rebuilding per column."""

    quantizer = _quantizer(4)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 16, generator=generator).to(device)

    with torch.inference_mode():
        quantizer.find_params(x, weight=True)
        first = quantizer._prepared_grid()
        second = quantizer._prepared_grid()

    assert first[0] is second[0]
    assert first[1] is second[1]


@pytest.mark.parametrize("device", DEVICES)
def test_inference_tensors_without_version_counters_are_not_cached(device):
    """A tensor without a version counter must never return a stale grid."""

    quantizer = _quantizer(4)
    with torch.inference_mode():
        quantizer.scale = torch.ones(1, device=device)
        quantizer.zero = torch.zeros(1, device=device)
        first = quantizer._prepared_grid()
        quantizer.scale.mul_(2.0)
        second = quantizer._prepared_grid()

    assert not torch.equal(first[0], second[0])


def _same_code_bounds(left, right) -> bool:
    if left.code_lo is None or right.code_lo is None:
        return (
            left.code_lo is None
            and left.code_hi is None
            and right.code_lo is None
            and right.code_hi is None
        )
    return torch.equal(left.code_lo, right.code_lo) and torch.equal(
        left.code_hi, right.code_hi
    )


@pytest.mark.parametrize(
    "quantizer_cls",
    [Quantizer, QQQQuantizer],
    ids=["gptq", "qqq"],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "source_magnitude,target_magnitude",
    [
        pytest.param(-61440.0, -61408.0, id="tight-to-loose"),
        pytest.param(-61408.0, -61440.0, id="loose-to-tight"),
    ],
)
def test_state_dict_load_transfers_fitted_code_bounds(
    quantizer_cls,
    device,
    source_magnitude,
    target_magnitude,
):
    limits = FitLimits.for_dtype(torch.float16)
    source_weight = torch.full((1, 128), source_magnitude, device=device)
    target_weight = torch.full((1, 128), target_magnitude, device=device)
    source = _state_transfer_quantizer(quantizer_cls)
    source.fit_weight(source_weight, limits)
    target = _state_transfer_quantizer(quantizer_cls)
    target.fit_weight(target_weight, limits)

    probe = torch.full((1, 128), -61440.0, device=device)
    target.quantize(probe)  # populate any cached grid for the stale bounds

    assert not _same_code_bounds(source, target)
    assert "code_lo" not in source.state_dict()
    assert "code_hi" not in source.state_dict()
    target.load_state_dict(source.state_dict())

    assert _same_code_bounds(source, target)
    assert torch.equal(target.quantize(probe), source.quantize(probe))
    assert torch.isfinite(target.quantize(probe).to(torch.float16)).all()


@pytest.mark.parametrize("bits", BITS)
def test_gptq_layer_is_bit_identical_without_the_cache(monkeypatch, bits):
    """The whole column loop must produce the same weights either way."""

    generator = torch.Generator().manual_seed(bits)
    in_features, out_features, samples = 128, 32, 32
    weight = torch.randn(out_features, in_features, generator=generator)
    x = torch.randn(samples, in_features, generator=generator)
    x[:, 0] *= 20.0

    def solve():
        layer = torch.nn.Linear(in_features, out_features, bias=False)
        layer.weight.data.copy_(weight)
        layer.eval()
        solver = GPTQ(layer, qcfg=QuantizeConfig(bits=bits, group_size=32))
        solver.quantizer.configure(perchannel=True)
        solver.add_batch(x, None)
        quantized, _scale, _zero, _g_idx, _elapsed, avg_loss, *_ = solver.quantize()
        return quantized.clone(), avg_loss

    cached = solve()
    monkeypatch.setattr(Quantizer, "_prepared_grid", lambda self: _replace_zero_scale(self.scale, self.zero))
    uncached = solve()

    assert torch.equal(cached[0], uncached[0])
    assert cached[1] == uncached[1]
