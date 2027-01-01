# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pcre
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import FITQConfig, OffloadConfig, QuantizeConfig, RuntimeConfig
from gptqmodel.nn_modules.qlinear.fitq import FITQCpuLinear, FITQCudaLinear, FITQLinear
from gptqmodel.quantization import fitq as fitq_quant
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.quantization.config import FITQ_VALID_BITS, METHOD, Fallback, fitq_code_name
from gptqmodel.quantization.fitq import (
    FITQ,
    FITQQuantResult,
    fitq_rotation_blocks,
    fitq_signs,
    hessian_error,
    refit_row_scales,
)
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config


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


@pytest.mark.parametrize("bits", FITQ_VALID_BITS)
def test_supported_bit_widths_reports_every_valid_rate(bits):
    config = FITQConfig(bits=bits)
    assert config.bits == bits
    assert config.supported_bit_widths() == FITQ_VALID_BITS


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


def test_config_rejects_invalid_weight_error_threshold():
    assert FITQConfig().max_weight_relative_error == pytest.approx(0.3)
    for bad in (0.0, -0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            FITQConfig(max_weight_relative_error=bad)


@pytest.mark.parametrize("isa", [None, 0])
def test_kernel_config_selects_cpu_isa(monkeypatch, isa):
    lin, x = _linear(n=32, k=64, seed=11)
    seen = []
    original = fitq_quant.fitq_ldlq

    def record(*args, **kwargs):
        seen.append(kwargs.get("isa"))
        return original(*args, **kwargs)

    monkeypatch.setattr(fitq_quant, "fitq_ldlq", record)
    runtime = RuntimeConfig(fitq_cpu_isa=isa) if isa is not None else None
    q = FITQ(lin, FITQConfig(bits=3, keep=16, scale_grid=(1.0,), runtime=runtime), bits=3)
    q.add_batch(x)
    previous_policy = get_kernel_config()
    configure_kernel(KernelConfig(fitq_cpu_isa=2))
    try:
        q.quantize()
    finally:
        configure_kernel(previous_policy)
    assert seen and set(seen) == {isa}


def test_config_round_trips_weight_error_threshold():
    config = FITQConfig(bits=3, keep=64, max_weight_relative_error=0.75)

    payload = config.to_dict()
    reloaded = QuantizeConfig.from_quant_config(payload)

    assert isinstance(reloaded, FITQConfig)
    assert reloaded.keep == 64
    assert reloaded.max_weight_relative_error == pytest.approx(0.75)
    assert reloaded.to_dict() == payload


def test_bad_scale_candidate_is_rejected_by_weight_error_guard():
    # A 0.1x row scale makes the decoder reproduce only a fraction of each row.
    # The resulting weight error (~0.7) is finite and would have passed the old
    # 1.0 guard, so this is the constructive case for the tightened default.
    lin, x = _linear()
    q = FITQ(lin, FITQConfig(bits=4, keep=32, scale_grid=(0.1,)), bits=4)
    q.add_batch(x)
    with pytest.raises(RuntimeError, match="weight relative error") as excinfo:
        q.quantize()
    match = pcre.search(r"weight relative error ([0-9.eE+-]+) exceeds", str(excinfo.value))
    assert match is not None
    assert 0.5 <= float(match.group(1)) <= 0.9


def test_weight_error_guard_is_configurable():
    # The same failed layer is accepted when the caller raises the limit, which
    # proves the config field drives the guard rather than a module constant.
    lin, x = _linear()
    q = FITQ(
        lin,
        FITQConfig(bits=4, keep=32, scale_grid=(0.1,), max_weight_relative_error=1.0),
        bits=4,
    )
    q.add_batch(x)
    result, _, _ = q.quantize()
    assert 0.5 <= result.stats["weight_relative_error"] <= 0.9


def test_default_weight_error_guard_accepts_two_bit():
    # 2-bit is the noisiest supported rate; the default must not reject it.
    lin, x = _linear()
    q = FITQ(lin, FITQConfig(bits=2, keep=32), bits=2)
    q.add_batch(x)
    result, _, _ = q.quantize()
    assert 0 < result.stats["weight_relative_error"] < FITQConfig().max_weight_relative_error


def test_fallback_threshold_skips_hessian_compensation(monkeypatch):
    lin, _ = _linear(n=32, k=64, seed=5)
    q = FITQ(lin, FITQConfig(bits=3, keep=16), bits=3)
    q.fallback = Fallback()
    q.expected_nsamples = 10000.0
    q.nsamples = 1

    calls = []
    original = fitq_quant.recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fitq_quant, "recover_damped_hessian_factor", record)
    result, err = q.quantize_weight(
        lin.weight.data.float(), torch.eye(64, dtype=torch.float64)
    )

    assert result.stats["fallback"] is True
    assert q.fallback_used is True
    assert calls == []
    assert math.isfinite(err)
    assert float(result.quantized_weight.abs().max()) > 0

    # The fallback payload must still pack into the FITQ runtime.
    module = FITQLinear(bits=3, in_features=64, out_features=32, bias=True)
    module.pack(lin, fitq_result=result)
    x = torch.randn(4, 64)
    expected = torch.nn.functional.linear(x, result.quantized_weight.float(), lin.bias)
    torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-5)


def test_fallback_threshold_keeps_hessian_path_when_covered(monkeypatch):
    lin, _ = _linear(n=32, k=64, seed=5)
    q = FITQ(lin, FITQConfig(bits=3, keep=16), bits=3)
    q.fallback = Fallback()
    q.expected_nsamples = 10000.0
    q.nsamples = 9000

    calls = []
    original = fitq_quant.recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fitq_quant, "recover_damped_hessian_factor", record)
    result, err = q.quantize_weight(
        lin.weight.data.float(), torch.eye(64, dtype=torch.float64)
    )

    assert result.stats["fallback"] is False
    assert q.fallback_used is False
    assert len(calls) == 1
    assert math.isfinite(err)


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


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class _MaxFp64Allocation(TorchDispatchMode):
    """Largest fresh FP64 tensor produced by one call."""

    def __init__(self):
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if tensor.dtype == torch.float64 and tensor._base is None:
                self.max_numel = max(self.max_numel, tensor.numel())
        return output


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_row_scale_refit_uses_bounded_fp64_workspace(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(fitq_quant, "_REFIT_CHUNK_ELEMS", 256, raising=False)
    torch.manual_seed(0)
    rows, columns = 67, 16
    weight = torch.randn(rows, columns, device=device)
    codes = weight / 0.3 + 0.05 * torch.randn(rows, columns, device=device)
    s_row = torch.full((rows,), 0.3, dtype=torch.float16, device=device)
    decoded = codes * s_row.float().unsqueeze(1)
    # Exercise both fallbacks: zero numerator and zero denominator.
    weight[0].zero_()
    decoded[1].zero_()
    a = torch.randn(columns, columns, dtype=torch.float64, device=device)
    hessian = a @ a.t() + torch.eye(columns, dtype=torch.float64, device=device)

    # Independent full-matrix FP64 oracle.
    codes64 = decoded.to(torch.float64) / s_row.to(torch.float64).unsqueeze(1)
    hessian64 = hessian.to(torch.float64)
    ch = codes64 @ hessian64
    num = (weight.to(torch.float64) * ch).sum(1)
    den = (codes64 * ch).sum(1)
    base = s_row.to(torch.float64)
    expected = torch.where(den > 0, num / den.clamp_min(1e-300), base)
    expected = torch.where(expected > 0, expected, base)
    expected = expected.clamp_min(2.0**-24).to(torch.float16)

    tracker = _MaxFp64Allocation()
    with tracker:
        actual = refit_row_scales(weight, decoded, s_row, hessian)

    assert tracker.max_numel > 0
    assert tracker.max_numel <= 256
    assert torch.equal(actual, expected)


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


def _float64_hessian_error(error, hessian, reference):
    error64 = error.double()
    hessian64 = hessian.double()
    reference64 = reference.double()
    num = ((error64 @ hessian64) * error64).sum()
    den = ((reference64 @ hessian64) * reference64).sum().clamp_min(1e-30)
    return float(num / den)


@pytest.mark.parametrize("scale", (1e18, 1.9e19, 1e25))
def test_hessian_error_stays_finite_for_large_operands(scale):
    torch.manual_seed(0)
    error = torch.randn(16, 32) * scale
    reference = torch.randn(16, 32) * scale
    a = torch.randn(32, 32)
    hessian = a @ a.t() + torch.eye(32)
    value = hessian_error(error, hessian, reference)
    expected = _float64_hessian_error(error, hessian, reference)
    assert math.isfinite(value)
    assert value == pytest.approx(expected, rel=1e-5)


def _record_hessian_errors(monkeypatch):
    records = []
    original = fitq_quant.hessian_error_delta

    def wrapped(actual, expected, hessian, reference):
        value = original(actual, expected, hessian, reference)
        records.append(
            (value, _float64_hessian_error(actual - expected, hessian, reference))
        )
        return value

    monkeypatch.setattr(fitq_quant, "hessian_error_delta", wrapped)
    return records


@pytest.mark.parametrize("calibration_scale", (1e17, 1e18, 1e19))
def test_scale_grid_evaluates_every_candidate_with_overflowing_hessian(
    monkeypatch, calibration_scale
):
    weight_scale = 1e4
    lin = torch.nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        lin.weight.fill_(weight_scale)
    q = FITQ(
        lin,
        FITQConfig(bits=3, keep=32, scale_grid=(1.0, 2.0), refit_scales=False),
        bits=3,
    )
    # The weight row scales fit fp16, but these Hessians overflow the raw FP32
    # quadratic forms.
    q.add_batch(torch.eye(32) * calibration_scale)
    records = _record_hessian_errors(monkeypatch)
    result, _, loss = q.quantize()
    assert len(records) == 2
    assert all(math.isfinite(value) for value, _ in records)
    assert math.isfinite(result.stats["hessian_relative_error"])
    assert math.isfinite(loss)


def test_scale_grid_selects_the_finite_best_candidate(monkeypatch):
    weight_scale = 1e4
    calibration_scale = 1e17
    grid = (0.5, 1.0)
    lin = torch.nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        lin.weight.fill_(weight_scale)
    q = FITQ(
        lin,
        FITQConfig(bits=3, keep=32, scale_grid=grid, refit_scales=False),
        bits=3,
    )
    # The raw FP32 quadratic forms overflow on this Hessian even though the
    # weights themselves are representable.
    q.add_batch(torch.eye(32) * calibration_scale)
    records = _record_hessian_errors(monkeypatch)
    result, _, loss = q.quantize()
    assert len(records) == len(grid)
    actual = [value for value, _ in records]
    expected = [value for _, value in records]
    assert all(math.isfinite(value) for value in actual)
    assert len(set(expected)) == len(grid)
    best = min(range(len(grid)), key=expected.__getitem__)
    # The finite winner is the second candidate; the NaN path selected the first.
    assert best == 1
    assert result.stats["scale_factor"] == grid[best]
    assert result.stats["hessian_relative_error"] == pytest.approx(expected[best], rel=1e-5)
    assert math.isfinite(loss)


def _record_encodes(monkeypatch):
    calls = []
    original = fitq_quant.fitq_ldlq

    def wrapped(weight_rot, factor, s_row, code, unit, keep, **kwargs):
        calls.append(int(keep))
        return original(weight_rot, factor, s_row, code, unit, keep, **kwargs)

    monkeypatch.setattr(fitq_quant, "fitq_ldlq", wrapped)
    return calls


def test_scale_search_config_validation():
    config = FITQConfig()
    assert config.scale_search == "two-stage"
    assert config.scale_topk == 4
    assert FITQConfig(scale_search="full", scale_topk=2).scale_topk == 2
    for bad in ("", "fast", None):
        with pytest.raises(ValueError):
            FITQConfig(scale_search=bad)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            FITQConfig(scale_topk=bad)


def test_two_stage_scale_search_matches_full_grid(monkeypatch):
    lin, x = _linear()
    grid = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    calls = _record_encodes(monkeypatch)

    full = FITQ(lin, FITQConfig(bits=3, keep=32, scale_grid=grid, scale_search="full"), bits=3)
    full.add_batch(x)
    full_result, _, _ = full.quantize()
    assert calls == [32] * len(grid)
    calls.clear()

    two_stage = FITQ(
        lin,
        FITQConfig(bits=3, keep=32, scale_grid=grid, scale_search="two-stage", scale_topk=4),
        bits=3,
    )
    two_stage.add_batch(x)
    two_result, _, _ = two_stage.quantize()

    assert two_result.stats["scale_search"] == "two-stage"
    assert two_result.stats["scale_candidates"] == len(grid)
    assert 0 < two_result.stats["scale_evaluated"] <= len(grid)
    # The reduced-beam proxy runs for every point; only the selected points run
    # the full beam. The fallback may add more full points when the proxy loses.
    assert calls.count(4) == len(grid)
    assert calls.count(32) == two_result.stats["scale_evaluated"]
    assert two_result.stats["scale_factor"] == full_result.stats["scale_factor"]
    assert two_result.stats["hessian_relative_error"] == pytest.approx(
        full_result.stats["hessian_relative_error"], rel=1e-6
    )


def test_two_stage_scale_search_skips_full_scores_when_proxy_wins(monkeypatch):
    lin, x = _linear()
    grid = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    calls = _record_encodes(monkeypatch)

    q = FITQ(
        lin,
        FITQConfig(bits=3, keep=32, scale_grid=grid, scale_search="two-stage", scale_topk=4),
        bits=3,
    )
    q.add_batch(x)
    result, _, _ = q.quantize()

    assert result.stats["scale_evaluated"] == 4
    assert calls.count(32) == 4
    assert result.stats["scale_factor"] == 1.0


def test_two_stage_scale_search_falls_back_when_proxy_loses(monkeypatch):
    lin, x = _linear()
    grid = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
    calls = _record_encodes(monkeypatch)

    # Rank the largest row scale first. It loses its full score, so the search
    # must distrust the proxy and score the rest of the grid.
    monkeypatch.setattr(
        fitq_quant,
        "_proxy_scale_error",
        lambda weight_rot, factor, s_row, code, unit, keep, hessian_diagonal, isa=None: -float(
            s_row.float().mean()
        ),
    )

    q = FITQ(
        lin,
        FITQConfig(bits=3,
                   keep=32,
                   scale_grid=grid,
                   scale_search="two-stage",
                   scale_topk=2,
                   refit_scales=False),
        bits=3,
    )
    q.add_batch(x)
    result, _, _ = q.quantize()

    assert result.stats["scale_evaluated"] == len(grid)
    assert calls.count(32) == len(grid)

    calls.clear()
    full = FITQ(
        lin,
        FITQConfig(bits=3,
                   keep=32,
                   scale_grid=grid,
                   scale_search="full",
                   refit_scales=False),
        bits=3,
    )
    full.add_batch(x)
    full_result, _, _ = full.quantize()
    assert result.stats["scale_factor"] == full_result.stats["scale_factor"]
    assert result.stats["hessian_relative_error"] == pytest.approx(
        full_result.stats["hessian_relative_error"], rel=1e-6
    )


def test_two_stage_single_candidate_skips_proxy(monkeypatch):
    lin, x = _linear()
    calls = _record_encodes(monkeypatch)
    q = FITQ(lin, FITQConfig(bits=3,
                            keep=32,
                            scale_grid=(1.0,),
                            scale_search="two-stage"), bits=3)
    q.add_batch(x)
    result, _, _ = q.quantize()

    assert result.stats["scale_candidates"] == 1
    assert result.stats["scale_evaluated"] == 1
    assert calls == [32]


def test_two_stage_uses_full_grid_when_proxy_beam_is_not_cheaper(monkeypatch):
    lin, x = _linear()
    grid = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    calls = _record_encodes(monkeypatch)
    q = FITQ(
        lin,
        FITQConfig(bits=3,
                   keep=4,
                   scale_grid=grid,
                   scale_search="two-stage",
                   scale_topk=2),
        bits=3,
    )
    q.add_batch(x)
    result, _, _ = q.quantize()

    assert result.stats["scale_evaluated"] == len(grid)
    assert calls == [4] * len(grid)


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fitq_solve_retains_packed_streams_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator().manual_seed(8683)
    module = torch.nn.Linear(64, 32, bias=False, device=device)
    module.weight.data.copy_(torch.randn(32, 64, generator=generator) * 0.12)
    samples = torch.randn(129, 64, generator=generator)
    samples[:, :16] += 1.1 * samples[:, 20:36]
    config = FITQConfig(bits=3, keep=16, offload=OffloadConfig(enabled=False), refit_scales=True)

    def solve(enabled):
        task = FITQ(module, config)
        task.add_batch(samples.to(device))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            return task.quantize()[0]

    actual, expected = solve(True), solve(False)
    for name in ("streams", "s_row", "quantized_weight"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)


def _constant_linear(value, size=32):
    lin = torch.nn.Linear(size, size, bias=False)
    with torch.no_grad():
        lin.weight.fill_(float(value))
    return lin


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("refit", [False, True])
def test_fitq_subnormal_scale_round_trips_packed_weight(device, refit):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    source = _constant_linear(1e-6).to(device)
    config = FITQConfig(bits=4, keep=32, refit_scales=refit, offload=OffloadConfig(enabled=False))
    solver = FITQ(source, config)
    solver.add_batch(torch.eye(32, device=device))
    result, _, loss = solver.quantize()
    assert loss < 0.02
    assert ((result.s_row > 0) & (result.s_row < torch.finfo(torch.float16).tiny)).all()

    packed = FITQLinear(bits=4, in_features=32, out_features=32, bias=False)
    packed.pack(source, fitq_result=result)
    packed.to(device)
    x = torch.full((1, 32), 2.0**15, device=device)
    actual = packed(x)
    expected_dense = x.double() @ source.weight.double().mT
    expected_packed = x.double() @ result.quantized_weight.double().mT
    torch.testing.assert_close(actual.double(), expected_packed, rtol=1e-5, atol=1e-7)
    assert (actual.double() - expected_dense).norm() / expected_dense.norm() < 0.05
    assert torch.equal(packed.s_row_f16().cpu(), result.s_row)


@pytest.mark.parametrize("bits", [3, 4])
def test_constant_weight_below_scale_floor_is_rejected(bits):
    # A row below the smallest FP16 subnormal is still subject to the error guard.
    lin = _constant_linear(1e-12)
    q = FITQ(lin, FITQConfig(bits=bits, keep=32), bits=bits)
    q.add_batch(torch.eye(32, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="fp16 scale floor"):
        q.quantize()


def test_constant_weight_below_scale_floor_is_rejected_with_refit():
    lin = _constant_linear(1e-12)
    q = FITQ(lin, FITQConfig(bits=4, keep=32, refit_scales=True), bits=4)
    q.add_batch(torch.eye(32, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="fp16 scale floor"):
        q.quantize()


def test_constant_weight_above_scale_floor_stays_bounded():
    value = 1e-4
    lin = _constant_linear(value)
    q = FITQ(lin, FITQConfig(bits=4, keep=32), bits=4)
    q.add_batch(torch.eye(32, dtype=torch.float32))
    result, _, loss = q.quantize()
    assert 0 < loss < 1.0
    assert result.quantized_weight.abs().max().item() < 10 * value


def test_zero_weight_quantizes_to_an_exact_zero_record():
    lin = _constant_linear(0.0)
    q = FITQ(lin, FITQConfig(bits=4, keep=32), bits=4)
    q.add_batch(torch.eye(32, dtype=torch.float32))
    result, _, loss = q.quantize()
    assert loss == 0.0
    assert not bool(torch.count_nonzero(result.s_row))
    assert not bool(torch.count_nonzero(result.quantized_weight))

    module = FITQLinear(bits=4, in_features=32, out_features=32, bias=False)
    module.pack(lin, fitq_result=result)
    x = torch.randn(8, 32)
    torch.testing.assert_close(module(x), torch.zeros_like(x))


def test_fitq_inference_checkpoint_assignment_and_reload():
    layer = FITQLinear(bits=3, in_features=16, out_features=16)
    with torch.inference_mode():
        state = {key: tensor.clone() for key, tensor in layer.state_dict().items()}
        state["fitq_meta"][1:3] = 16
        state["fitq_s_row"].view(torch.float16).fill_(1)
        layer.load_state_dict(state, assign=True)
        x = torch.eye(16)
        before = layer(x)
        updated = {key: tensor.clone() for key, tensor in state.items()}
        updated["fitq_sign_in"].bitwise_not_()
        layer.load_state_dict(updated)
        torch.testing.assert_close(layer(x), -before)
        assert before.abs().max() > 0


def test_fitq_preserves_checkpoint_bias_through_pre_forward_cast():
    layer = FITQLinear(bits=3, in_features=16, out_features=16, bias=True)
    layer.bias.fill_(1.001)
    expected = layer.bias.clone()
    layer.bfloat16()
    torch.testing.assert_close(layer.state_dict()["bias"], expected, rtol=0, atol=0)
    torch.testing.assert_close(layer(torch.zeros(1, 16)), expected[None], rtol=0, atol=0)


@pytest.mark.parametrize("field,value", [(0, -1), (0, 99), (1, 3), (3, 0x7FC00000)])
def test_fitq_checkpoint_metadata_checked_by_first_forward(field, value):
    layer = FITQLinear(bits=6, in_features=16, out_features=16)
    layer.fitq_meta[field] = value
    with pytest.raises(ValueError, match="FITQLinear"):
        layer(torch.ones(1, 16))


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_post_init_rejects_non_finite_row_scale(bad):
    layer = FITQLinear(bits=3, in_features=16, out_features=16)
    layer.post_init()

    layer.fitq_s_row.view(torch.float16)[0] = bad
    with pytest.raises(ValueError, match="buffer `fitq_s_row`"):
        layer.post_init()


def test_post_init_rejects_negative_row_scale():
    layer = FITQLinear(bits=3, in_features=16, out_features=16)
    layer.fitq_s_row.view(torch.float16)[0] = -1.0
    with pytest.raises(ValueError, match="buffer `fitq_s_row`"):
        layer.post_init()


def test_post_init_accepts_zero_row_scale():
    layer = FITQLinear(bits=3, in_features=16, out_features=16)
    assert torch.equal(layer.s_row_f16(), torch.zeros(16, dtype=torch.float16))
    layer.post_init()
    assert bool(torch.isfinite(layer(torch.ones(1, 16))).all())


def test_checkpoint_load_rejects_non_finite_row_scale():
    source = FITQLinear(bits=3, in_features=16, out_features=16)
    state = {key: value.clone() for key, value in source.state_dict().items()}
    state["fitq_s_row"].view(torch.float16)[0] = float("nan")

    restored = FITQLinear(bits=3, in_features=16, out_features=16)
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="buffer `fitq_s_row`"):
        restored.post_init()


@pytest.mark.parametrize("field,value", [(0, -1), (0, 99), (1, 3), (3, 0x7FC00000)])
def test_fitq_checkpoint_metadata_checked_at_post_init(field, value):
    layer = FITQLinear(bits=6, in_features=16, out_features=16)
    layer.fitq_meta[field] = value
    with pytest.raises(ValueError, match="FITQLinear"):
        layer.post_init()


UNSUPPORTED_FITQ_ROTATIONS = (
    (8192, 16, 1, 8192),
    (16, 256, 2, 256),
)


@pytest.mark.parametrize("layer_cls", (FITQLinear, FITQCpuLinear, FITQCudaLinear))
@pytest.mark.parametrize(
    "in_features,out_features,field,value",
    UNSUPPORTED_FITQ_ROTATIONS,
)
def test_fitq_checkpoint_rejects_unsupported_rotation_blocks(
    layer_cls, in_features, out_features, field, value
):
    source = layer_cls(bits=3, in_features=in_features, out_features=out_features)
    state = {key: tensor.clone() for key, tensor in source.state_dict().items()}
    state["fitq_meta"][field] = value

    restored = layer_cls(bits=3, in_features=in_features, out_features=out_features)
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="rotation"):
        restored.post_init()


@pytest.mark.parametrize(
    "in_features,out_features,field,value",
    UNSUPPORTED_FITQ_ROTATIONS,
)
def test_fitq_first_forward_rejects_unsupported_rotation_blocks(
    in_features, out_features, field, value
):
    layer = FITQLinear(bits=3, in_features=in_features, out_features=out_features)
    layer.fitq_meta[field] = value
    with pytest.raises(ValueError, match="rotation"):
        layer(torch.zeros(1, in_features))


@pytest.mark.parametrize(
    "in_features,out_features,rot_in,rot_out",
    [
        (16, 16, 1, 1),
        (8192, 16, 4096, 1),
        (16, 256, 1, 128),
        (32, 32, 16, 16),
        # Smaller power-of-two blocks remain valid for the portable path.
        (128, 64, 4, 2),
    ],
)
def test_fitq_checkpoint_accepts_supported_rotation_blocks(
    in_features, out_features, rot_in, rot_out
):
    layer = FITQLinear(bits=3, in_features=in_features, out_features=out_features)
    layer.fitq_meta[1] = rot_in
    layer.fitq_meta[2] = rot_out
    layer.post_init()
    assert (layer.rot_in, layer.rot_out) == (rot_in, rot_out)
    assert torch.count_nonzero(layer(torch.zeros(1, in_features))) == 0


@pytest.mark.parametrize(
    "name,bad",
    [
        ("fitq_streams", lambda layer: layer.fitq_streams[:1]),
        ("fitq_streams", lambda layer: layer.fitq_streams.to(torch.int64)),
        ("fitq_s_row", lambda layer: layer.fitq_s_row[:-1]),
        ("fitq_s_row", lambda layer: layer.fitq_s_row.to(torch.int32)),
        ("fitq_sign_in", lambda layer: layer.fitq_sign_in[:1]),
        ("fitq_sign_in", lambda layer: layer.fitq_sign_in.to(torch.float32)),
        ("fitq_sign_out", lambda layer: layer.fitq_sign_out[:1]),
        ("fitq_sign_out", lambda layer: layer.fitq_sign_out.to(torch.float32)),
        ("fitq_meta", lambda layer: layer.fitq_meta[:3]),
        ("fitq_meta", lambda layer: layer.fitq_meta.to(torch.float32)),
    ],
    ids=[
        "streams-shape",
        "streams-dtype",
        "s-row-shape",
        "s-row-dtype",
        "sign-in-shape",
        "sign-in-dtype",
        "sign-out-shape",
        "sign-out-dtype",
        "meta-shape",
        "meta-dtype",
    ],
)
def test_post_init_rejects_invalid_buffer_layout(name, bad):
    layer = FITQLinear(bits=3, in_features=64, out_features=64)
    setattr(layer, name, bad(layer))
    with pytest.raises(ValueError, match=rf"buffer `{name}`"):
        layer.post_init()


def test_post_init_rejects_buffer_dtype_after_assign_load():
    source = FITQLinear(bits=3, in_features=64, out_features=64)
    state = {key: value.clone() for key, value in source.state_dict().items()}
    state["fitq_streams"] = state["fitq_streams"].to(torch.int64)

    restored = FITQLinear(bits=3, in_features=64, out_features=64)
    restored.load_state_dict(state, assign=True)
    assert restored.fitq_streams.dtype == torch.int64
    with pytest.raises(ValueError, match="buffer `fitq_streams`"):
        restored.post_init()


@pytest.mark.parametrize("compensate", (True, False))
@pytest.mark.parametrize("shape", ((32, 64), (64, 128), (96, 96)))
def test_ldlq_decoded_matches_stream_decode(shape, compensate):
    """The encoder's in-place working buffer must not corrupt the decoded output."""

    torch.manual_seed(0)
    rows, columns = shape
    weight = torch.randn(rows, columns)
    if compensate:
        a = torch.randn(columns, columns)
        factor = torch.linalg.cholesky(a @ a.t() + torch.eye(columns)).contiguous()
    else:
        factor = None
    s_row = weight.square().mean(1).sqrt().to(torch.float16)
    code = codec.get_code("t3")

    streams, decoded = fitq_quant.fitq_ldlq(
        weight, factor, s_row, code, code.default_unit, 16, compensate=compensate
    )
    expected = codec.dequantize_rotated(streams, code, code.default_unit, s_row, rows, columns)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def _require_native_fitq():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    from gptqmodel.utils.fitq import native_ops

    if native_ops(torch.device("cuda", 0)) is None:
        pytest.skip("FITQ native kernels unsupported on this device")


def test_ldlq_scratch_stays_bounded():
    """The encoder must not keep a second full-size working matrix."""

    _require_native_fitq()
    device = torch.device("cuda", 0)
    rows = columns = 4096
    code = codec.get_code("t3")
    torch.manual_seed(0)
    weight = torch.randn(rows, columns, device=device)
    a = torch.randn(columns, columns, device=device)
    factor = torch.linalg.cholesky(a @ a.t() + torch.eye(columns, device=device)).contiguous()
    s_row = weight.square().mean(1).sqrt().to(torch.float16)
    del a

    # Warm up the native encoder before measuring the allocator peak.
    warm = torch.randn(64, 64, device=device)
    fitq_quant.fitq_ldlq(
        warm,
        torch.eye(64, device=device),
        torch.ones(64, device=device, dtype=torch.float16),
        code,
        code.default_unit,
        8,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)

    streams, decoded = fitq_quant.fitq_ldlq(
        weight, factor, s_row, code, code.default_unit, 8
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    del streams, decoded
    torch.cuda.empty_cache()

    matrix_bytes = rows * columns * 4
    # One matrix is the decoded output itself; the old separate `working`
    # clone and full-size feedback product needed more than three matrices.
    assert peak - base < 3.0 * matrix_bytes, (
        f"FITQ encoder peak scratch {(peak - base) / 2**20:.1f} MiB exceeds "
        f"3x the {matrix_bytes / 2**20:.1f} MiB decoded matrix"
    )


def _sample_fitq_result():
    torch.manual_seed(10532)
    linear = torch.nn.Linear(16, 16, bias=True)
    x = torch.randn(32, 16)
    quantizer = FITQ(linear, FITQConfig(bits=3, keep=16), bits=3)
    quantizer.add_batch(x)
    result, _, _ = quantizer.quantize()
    return result


@pytest.mark.parametrize("register_buffers", [True, False], ids=["eager", "deferred"])
@pytest.mark.parametrize("bad_value", [1.0 + 2.0**-30, 1e300, 1e-300])
def test_fitq_pack_rejects_inexact_fp64_bias(bad_value, register_buffers):
    result = _sample_fitq_result()
    module = FITQLinear(bits=3, in_features=16, out_features=16, bias=True, register_buffers=register_buffers)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}

    source = torch.nn.Linear(16, 16, dtype=torch.float64)
    with torch.no_grad():
        source.bias.fill_(bad_value)
    with pytest.raises(ValueError, match="cannot be stored exactly as float32"):
        module.pack(source, fitq_result=result)

    after = module.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        torch.testing.assert_close(after[name], tensor, rtol=0, atol=0)

    exact = 1.0 + 2.0**-23
    with torch.no_grad():
        source.bias.fill_(exact)
    module.pack(source, fitq_result=result)
    torch.testing.assert_close(module.bias, torch.full((16,), exact, dtype=torch.float32), rtol=0, atol=0)
    assert torch.equal(module.fitq_streams, result.streams)


@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_fitq_pack_accepts_exact_bias(bias_dtype):
    result = _sample_fitq_result()
    exact = torch.linspace(-2.0, 1.75, 16, dtype=bias_dtype)
    module = FITQLinear(bits=3, in_features=16, out_features=16, bias=True)
    source = type("BiasHolder", (), {"bias": exact})()

    module.pack(source, fitq_result=result)

    assert module.bias.dtype == torch.float32
    assert torch.equal(module.bias.to(torch.float64), exact.to(torch.float64))


def _rotated_fitq_result(name, rows, columns, seed=0):
    code = codec.get_code(name)
    generator = torch.Generator().manual_seed(seed)
    rot_in, rot_out = fitq_rotation_blocks(rows, columns)
    return FITQQuantResult(
        code=name,
        unit=code.default_unit,
        streams=torch.randint(
            -(2**31),
            2**31 - 1,
            ((rows // 16) * (columns // 16), code.W),
            generator=generator,
            dtype=torch.int64,
        ).to(torch.int32),
        s_row=(torch.rand(rows, generator=generator) * 0.04 + 0.01).to(torch.float16),
        sign_in=codec.pack_signs(fitq_signs(columns, seed, "in")),
        sign_out=codec.pack_signs(fitq_signs(rows, seed, "out")),
        rot_in=rot_in,
        rot_out=rot_out,
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_fitq_forward_keeps_extreme_finite_activation_finite(device, dtype):
    rows = columns = 64
    result = _rotated_fitq_result("t3", rows, columns)
    module = FITQLinear(bits=3, in_features=columns, out_features=rows, bias=False)
    module.pack(torch.nn.Linear(columns, rows, bias=False), fitq_result=result)
    module = module.to(device)
    signs = module.signs("in").float().to(device)
    # Both the input and the rotated pre-output peak exceed the unnormalized
    # butterfly range while the final inverse-rotated activation stays finite.
    x = (signs.unsqueeze(0).expand(8, -1).clone() * 2.0**123).to(dtype=dtype)

    weight = module.dequantize_weight().to(device=device, dtype=torch.float64)
    expected = x.double() @ weight.t()
    assert torch.isfinite(expected).all()

    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    rel = ((actual.double() - expected).norm() / expected.norm()).item()
    assert rel < (1e-4 if dtype == torch.float32 else 2e-2), rel
