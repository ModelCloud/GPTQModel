# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import FITQConfig
from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.quantization.config import METHOD, fitq_code_name
from gptqmodel.quantization.fitq import FITQ, refit_row_scales


def test_config_maps_rates_to_code_types():
    assert FITQConfig().bits == 3
    assert fitq_code_name(2.5) == "t2p5"
    assert fitq_code_name("3.5") == "t3p5"
    assert FITQConfig(bits=6).method == METHOD.FITQ
    for bad in (1, 7, 2.75, True):
        with pytest.raises(ValueError):
            FITQConfig(bits=bad)
    with pytest.raises(ValueError):
        FITQConfig(group_size=128)
    with pytest.raises(ValueError):
        FITQConfig(keep=0)
    with pytest.raises(ValueError):
        FITQConfig(scale_grid=(1.0, -1.0))


def test_dynamic_overrides_only_bits():
    cfg = FITQConfig(bits=3, dynamic={r"+:.*down.*": {"bits": 3.5}})
    assert cfg.dynamic[r"+:.*down.*"]["bits"] == 3.5
    with pytest.raises(ValueError):
        FITQConfig(bits=3, dynamic={r"+:.*down.*": {"group_size": 64}})


def _linear(n=64, k=128, seed=0):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(k, n, bias=True)
    x = torch.randn(512, k) @ (0.1 * torch.randn(k, k) + torch.eye(k))
    return lin, x


@pytest.mark.parametrize("bits", (2.5, 3, 3.5))
def test_quantize_and_module_forward_agree(bits):
    lin, x = _linear()
    q = FITQ(lin, FITQConfig(bits=bits, keep=32), bits=bits)
    q.add_batch(x)
    result, _, loss = q.quantize()
    assert 0 < loss < 0.1
    module = FITQLinear(bits=bits, in_features=128, out_features=64, bias=True)
    module.pack(lin, fitq_result=result)
    module.validate_meta()
    expected = torch.nn.functional.linear(x[:8], result.quantized_weight.float(), lin.bias)
    torch.testing.assert_close(module(x[:8]), expected, rtol=1e-5, atol=1e-5)
    # Integer buffers keep the fp16 row scales and the fp32 unit bit-exact.
    assert torch.equal(module.s_row_f16(), result.s_row)
    assert module.unit == result.unit


def test_row_scale_refit_is_optimal_for_fixed_codes():
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.float64)
    # Real codes approximate the weight; keep each row's optimal scale positive.
    codes = w / 0.4 + 0.3 * torch.randn(32, 64, dtype=torch.float64)
    s_row = torch.full((32,), 0.5, dtype=torch.float16)
    a = torch.randn(64, 64, dtype=torch.float64)
    h = a @ a.t() + torch.eye(64, dtype=torch.float64)
    fit = refit_row_scales(w, codes * 0.5, s_row, h).to(torch.float64)

    def err(scale):
        e = w - codes * scale[:, None]
        return ((e @ h) * e).sum(1)

    assert bool((err(fit) <= err(torch.full((32,), 0.5, dtype=torch.float64)) + 1e-9).all())
    assert bool((err(fit) <= err(fit * 1.01) + 1e-9).all())
    assert bool((err(fit) <= err(fit * 0.99) + 1e-9).all())


def test_row_scale_refit_does_not_saturate():
    w = torch.full((2, 16), 70000.0, dtype=torch.float64)
    codes = torch.ones_like(w)
    s_row = torch.ones(2, dtype=torch.float16)
    fit = refit_row_scales(w, codes, s_row, torch.eye(16, dtype=torch.float64))
    assert not bool(torch.isfinite(fit).all())


@pytest.mark.parametrize("weight", (65000.0, 100000.0, 1e6, 3e38))
def test_row_scale_overflow_is_rejected(weight):
    """A row scale beyond fp16 must fail, not silently saturate at 65504."""

    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 32, bias=False)
    lin.weight.data.fill_(weight)
    x = torch.randn(64, 32)
    q = FITQ(lin, FITQConfig(bits=4), bits=4)
    q.add_batch(x)
    with pytest.raises(ValueError, match="fp16 maximum") as excinfo:
        q.quantize()
    if weight == 3e38:
        # The rotated RMS overflows before it can be compared with the fp16 limit.
        assert "non-finite" in str(excinfo.value)


def test_representable_row_scale_stays_finite():
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 32, bias=False)
    lin.weight.data.fill_(1.0)
    x = torch.randn(64, 32)
    q = FITQ(lin, FITQConfig(bits=4), bits=4)
    q.add_batch(x)
    result, _, loss = q.quantize()
    assert bool(torch.isfinite(result.s_row.float()).all())
    assert 0 < loss < 0.1


def test_metadata_cache_follows_state_dict_loads():
    lin, x = _linear()
    q = FITQ(lin, FITQConfig(bits=3, keep=32), bits=3)
    q.add_batch(x)
    result, _, _ = q.quantize()
    packed = FITQLinear(bits=3, in_features=128, out_features=64, bias=True)
    packed.pack(lin, fitq_result=result)
    fresh = FITQLinear(bits=3, in_features=128, out_features=64, bias=True)
    # The first forward caches the default (unrotated) metadata ...
    fresh(x[:2])
    assert fresh.rot_in == 1
    # ... and a checkpoint load must replace it, not serve the stale entry.
    fresh.load_state_dict(packed.state_dict())
    assert (fresh.rot_in, fresh.rot_out, fresh.unit) == (packed.rot_in, packed.rot_out, packed.unit)
    torch.testing.assert_close(fresh(x[:8]), packed(x[:8]))


def test_forward_keeps_no_decoded_weight_cache():
    """The Torch path must not retain a dense decoded weight between calls."""

    lin, x = _linear()
    q = FITQ(lin, FITQConfig(bits=3, keep=32), bits=3)
    q.add_batch(x)
    result, _, _ = q.quantize()
    module = FITQLinear(bits=3, in_features=128, out_features=64, bias=True)
    module.pack(lin, fitq_result=result)

    module(x[:8])
    module(x[:8])

    # A persistent dense W~ is forbidden; the packed tiles are the only weight.
    assert not hasattr(module, "_weight_cache")
    dense = [
        name
        for name, value in vars(module).items()
        if isinstance(value, torch.Tensor)
        and value.dim() == 2
        and tuple(value.shape) == (module.out_features, module.in_features)
    ]
    assert dense == []
    assert tuple(module.iter_runtime_weight_tensors()) == ()


def test_tiled_forward_matches_full_decode_across_tiles():
    """Tile-row decode must reproduce the full-matrix product, without a cache."""

    module = FITQLinear(bits=3, in_features=512, out_features=1024, bias=False)
    # Shrink the tile so the fixture crosses several boundaries cheaply.
    module.DECODE_TILE_VALUES = 1 << 15
    generator = torch.Generator().manual_seed(0)
    module.fitq_streams.copy_(
        torch.randint(-(2**31), 2**31 - 1, module.fitq_streams.shape, generator=generator, dtype=torch.int32)
    )
    module.fitq_s_row.copy_(torch.full((module.out_features,), 1.0, dtype=torch.float16).view(torch.int16))

    calls = []
    decode = module._rotated_rows

    def record(start, end):
        calls.append((start, end))
        return decode(start, end)

    module._rotated_rows = record
    x = torch.randn(2, module.in_features)
    expected = torch.nn.functional.linear(x, module.dequantize_weight())
    actual = module(x)

    # The fixture must cross a tile boundary, otherwise tiling is not exercised.
    assert len(calls) > 1
    assert not hasattr(module, "_weight_cache")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
