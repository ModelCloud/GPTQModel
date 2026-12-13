# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pure AWQ scale-search math against independent loop oracles."""

import pytest
import torch

from gptqmodel.quantization.awq.search import (
    AWQ_SCALE_GRID,
    ScaleSearchError,
    activation_mean,
    candidate_scales,
    search,
    weight_mean,
    wide_float64,
)


pytestmark = [pytest.mark.cpu]


def _activation_mean_oracle(x, chunk_rows):
    """Row loop in float64: no tensor reduction over more than one row at a time."""

    flat = x.reshape(-1, x.shape[-1]).to(torch.float64)
    rows = flat.shape[0]
    chunk_rows = max(min(chunk_rows, rows), 1)
    total = torch.zeros(flat.shape[1], dtype=torch.float64, device=x.device)
    for start in range(0, rows, chunk_rows):
        total += flat[start:start + chunk_rows].abs().sum(dim=0)
    return (total / rows).to(x.dtype)


def _weight_mean_oracle(weights, group_sizes):
    """Group loop in float64 over the same normalized-magnitude definition."""

    total = None
    rows = 0
    for weight, configured_group_size in zip(weights, group_sizes):
        weight = weight.detach().to(torch.float64)
        group_size = (
            configured_group_size if configured_group_size > 0 else weight.shape[1]
        )
        view = weight.abs().reshape(weight.shape[0], -1, group_size)
        normalized = view / (view.amax(dim=2, keepdim=True) + 1e-6)
        channel_sum = normalized.reshape(weight.shape).sum(dim=0)
        total = channel_sum if total is None else total + channel_sum
        rows += weight.shape[0]
    return (total / rows).to(weights[0].dtype)


@pytest.mark.parametrize("chunk_rows", [1, 3, 7, 64])
@pytest.mark.parametrize("shape", [(5, 4), (2, 3, 4)])
def test_activation_mean_matches_row_loop(shape, chunk_rows):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float32)

    actual = activation_mean(x, chunk_rows)
    expected = _activation_mean_oracle(x, chunk_rows)

    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_activation_mean_is_independent_of_the_chunk_boundary():
    torch.manual_seed(1)
    x = torch.randn(11, 6, dtype=torch.float16)

    reference = activation_mean(x, 11)
    for chunk_rows in (1, 2, 5, 11):
        torch.testing.assert_close(
            activation_mean(x, chunk_rows), reference, rtol=1e-3, atol=1e-3
        )


def test_weight_mean_matches_group_loop():
    torch.manual_seed(2)
    weights = [
        torch.randn(7, 16, dtype=torch.float32),
        torch.randn(3, 16, dtype=torch.float32),
    ]

    actual = weight_mean(weights, 8)
    expected = _weight_mean_oracle(weights, [8, 8])

    assert actual.dtype == weights[0].dtype
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_weight_mean_int_and_list_group_sizes_agree():
    torch.manual_seed(3)
    weights = [torch.randn(4, 12), torch.randn(2, 12)]

    torch.testing.assert_close(weight_mean(weights, 4), weight_mean(weights, [4, 4]))


def test_weight_mean_uses_the_first_members_device_and_dtype():
    weights = [torch.randn(5, 8), torch.randn(2, 8)]

    mean = weight_mean(weights, [4, 4])

    assert mean.device == weights[0].device
    assert mean.dtype == weights[0].dtype
    assert mean.shape == (8,)


def test_weight_mean_rejects_bad_members():
    with pytest.raises(ValueError, match="at least one"):
        weight_mean([], 4)
    with pytest.raises(ValueError, match="one AWQ group size"):
        weight_mean([torch.randn(2, 8)], [4, 4])
    with pytest.raises(ValueError, match="consistent in_features"):
        weight_mean([torch.randn(2, 8), torch.randn(2, 16)], 4)
    with pytest.raises(ValueError, match="divisible by group_size"):
        weight_mean([torch.randn(2, 12)], 8)


@pytest.mark.parametrize("duo_scaling", [True, False])
def test_candidate_scales_match_closed_form(duo_scaling):
    x_mean = torch.tensor([0.5, 2.0, 8.0, 1.0])
    w_mean = torch.tensor([0.1, 0.2, 0.4, 0.8])
    candidates = list(
        candidate_scales(x_mean, w_mean, n_grid=5, duo_scaling=duo_scaling)
    )

    assert len(candidates) == 5
    wide_x = x_mean.to(torch.float64)
    wide_w = w_mean.to(torch.float64)
    for index, actual in enumerate(candidates):
        ratio = index / 5
        if duo_scaling:
            expected = (wide_x.pow(ratio) / (wide_w.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
        else:
            expected = wide_x.pow(ratio).clamp(min=1e-4).view(-1)
        expected = expected / (expected.max() * expected.min()).sqrt()
        expected = expected.to(x_mean.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_candidate_scales_defaults_to_the_awq_grid():
    x_mean = torch.linspace(0.5, 2.0, 8)
    w_mean = torch.linspace(0.1, 0.9, 8)

    assert len(list(candidate_scales(x_mean, w_mean))) == AWQ_SCALE_GRID == 20


def _losses(values):
    return [torch.tensor(value, dtype=torch.float64) for value in values]


def test_search_keeps_the_first_minimum_on_ties():
    candidates = [torch.full((2,), float(index)) for index in range(3)]
    seen = []

    def objective(scales):
        seen.append(int(scales[0]))
        return _losses([0.5, 0.5, 0.25])[int(scales[0])]

    best, best_error, history = search(objective, candidates)

    assert seen == [0, 1, 2]
    assert best_error == 0.25
    assert torch.equal(best, candidates[2].cpu())
    assert [loss.item() for loss in history] == [0.5, 0.5, 0.25]


def test_search_first_candidate_wins_an_all_tie_grid():
    candidates = [torch.full((2,), float(index)) for index in range(4)]

    best, best_error, _history = search(
        lambda _scales: torch.zeros((), dtype=torch.float64),
        candidates,
    )

    assert best_error == 0.0
    assert torch.equal(best, candidates[0].cpu())


def test_search_ignores_nan_losses():
    candidates = [torch.full((2,), float(index)) for index in range(3)]

    def objective(scales):
        return _losses([1.0, float("nan"), 0.5])[int(scales[0])]

    best, best_error, _history = search(objective, candidates)

    assert best_error == 0.5
    assert torch.equal(best, candidates[2].cpu())


def test_search_raises_when_every_loss_is_non_finite():
    candidates = [torch.full((2,), float(index)) for index in range(3)]

    def objective(scales):
        return _losses([float("inf"), float("nan"), float("inf")])[int(scales[0])]

    with pytest.raises(ScaleSearchError) as excinfo:
        search(objective, candidates)

    assert len(excinfo.value.history) == 3
    assert all(not torch.isfinite(loss) for loss in excinfo.value.history)


@pytest.mark.parametrize(
    "dtype,value",
    [
        (torch.float16, 1.0),
        (torch.bfloat16, 1.0),
        (torch.bfloat16, 3e38),
    ],
    ids=["fp16-unit", "bf16-unit", "bf16-max"],
)
@pytest.mark.parametrize("duo_scaling", [True, False])
def test_candidate_scales_stay_finite_and_positive(dtype, value, duo_scaling):
    """A dead weight row must not overflow the geometric-mean normalization.

    ``max * min`` reaches 1e8 for FP16 and more for BF16, so normalizing in the
    activation dtype divided every channel by infinity and yielded zeros.
    """

    x_mean = torch.full((4,), value, dtype=dtype)
    w_mean = torch.zeros(4, dtype=dtype)

    candidates = list(candidate_scales(x_mean, w_mean, duo_scaling=duo_scaling))

    assert len(candidates) == AWQ_SCALE_GRID
    for scales in candidates:
        assert scales.dtype == dtype
        assert bool(torch.isfinite(scales).all())
        assert bool((scales > 0).all())


def test_scale_search_survives_a_dead_layer_in_fp16():
    """The next consumer must not see an all-zero grid for a dead weight row."""

    weight = torch.zeros((4, 4), dtype=torch.float16)
    activation = torch.ones((2, 4), dtype=torch.float16)
    reference = activation @ weight.t()

    def objective(scales):
        # Nearest rounding stands in for the AWQ quantizer; ``W * s / s`` is
        # undefined when the candidate scale collapses to zero.
        replay = activation @ ((weight * scales).round() / scales).t()
        return (replay - reference).square().mean().double()

    best, best_error, history = search(
        objective,
        candidate_scales(
            torch.ones(4, dtype=torch.float16),
            torch.zeros(4, dtype=torch.float16),
        ),
    )

    assert best_error == 0.0
    assert bool(torch.isfinite(best).all())
    assert bool((best > 0).all())
    assert all(bool(torch.isfinite(loss)) for loss in history)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_replay_mse_preserves_finite_dtype_extrema(device, dtype):
    from gptqmodel_torch.awq_search import replay_mse

    endpoint = float(torch.finfo(dtype).max)
    reference = torch.tensor([endpoint, -endpoint], dtype=dtype, device=device)
    candidate = -reference

    loss = replay_mse(
        [(reference[:1], candidate[:1]), (reference[1:], candidate[1:])],
        device=device,
        denominator_floor=1,
    )

    assert loss.item() == pytest.approx((2.0 * endpoint) ** 2, rel=1e-7, abs=1e-6)
    assert reference.tolist() == [endpoint, -endpoint]
    assert candidate.tolist() == [-endpoint, endpoint]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_search_chooses_lower_bfloat16_loss_before_rounding(device):
    from gptqmodel_torch.awq_search import replay_mse

    reference = torch.ones(1, device=device, dtype=torch.bfloat16)
    candidates = [torch.tensor([value], device=device) for value in (-0.01, -0.009)]
    expected = [(1.0 - value.to(torch.bfloat16).item()) ** 2 for value in candidates]
    assert expected[1] < expected[0]

    def objective(value):
        output = value.to(torch.bfloat16)
        return replay_mse([(reference, output)], device=device, denominator_floor=1)

    selected, loss, history = search(objective, candidates)

    assert selected.item() == candidates[1].item()
    assert loss == expected[1]
    assert [score.item() for score in history] == expected


def test_shared_search_and_packed_replay_with_frameworks_blocked():
    import subprocess
    import sys
    from pathlib import Path

    program = """
import math
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('transformers', 'gptqmodel'):
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())

import torch
from gptqmodel_torch.awq import awq_linear
from gptqmodel_torch.awq_quantize import quantize_awq_weight
from gptqmodel_torch.awq_search import activation_mean, candidate_scales, replay_mse, search, weight_mean

for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
    torch.manual_seed(43)
    w = torch.randn(24, 32, device=device, dtype=torch.float16)
    x = torch.randn(12, 32, device=device, dtype=torch.float16)
    ref = x @ w.T
    scales = list(candidate_scales(activation_mean(x, 3), weight_mean([w], 16)))
    independent = []
    def objective(s):
        packed = quantize_awq_weight(w * s, group_size=16)
        replay = awq_linear(x / s, **packed, group_size=16, bits=4)
        chunks = list(zip(ref.split(5), replay.split(5)))
        expected = sum((a.double() - b.double()).square().sum().item() for a,b in chunks) / ref.numel()
        independent.append((expected, s.clone()))
        loss = replay_mse(iter(chunks), device=device, denominator_floor=1)
        assert loss.dtype == torch.float64
        assert math.isclose(loss.item(), expected, rel_tol=1e-7, abs_tol=1e-8)
        return loss
    actual, loss, history = search(objective, scales)
    best, expected = min(independent, key=lambda item: item[0])
    assert math.isclose(loss, best, rel_tol=1e-7, abs_tol=1e-8)
    assert torch.equal(actual, expected.cpu()) and len(history) == 20
    assert replay_mse([], device=device, denominator_floor=1).item() == 0
    assert replay_mse([], device=device, denominator_floor=0).isnan()
"""
    subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parents[1], check=True)


def test_wide_float64_is_a_plain_cast_on_host_devices():
    """The MPS host fallback must not change CPU or CUDA arithmetic."""

    value = torch.randn(16, dtype=torch.float32)

    wide = wide_float64(value)

    assert wide.dtype == torch.float64
    assert wide.device == value.device
    assert torch.equal(wide, value.to(torch.float64))



@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("chunk_rows", [1, 2])
def test_activation_mean_keeps_extreme_finite_rows_on_the_scale_grid(device, dtype, chunk_rows):
    hi = torch.finfo(dtype).max
    rows = torch.tensor([[hi, 1.0], [hi, -1.0]], dtype=dtype, device=device)
    expected = rows.double().abs().mean(dim=0).to(dtype)
    actual = activation_mean(rows, chunk_rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    weights = torch.ones_like(expected)
    candidate = list(candidate_scales(actual, weights))[1]
    ratio = 1 / 20
    expected_grid = torch.tensor([float(hi) ** (ratio / 2), float(hi) ** (-ratio / 2)],
                                 dtype=dtype, device=device)
    torch.testing.assert_close(candidate, expected_grid, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_awq_search_preserves_caller_grid_between_objectives(device):
    first_candidate = torch.tensor([1.0], device=device)
    second_candidate = torch.tensor([2.0], device=device)
    grid = [first_candidate, second_candidate]
    first, first_loss, _ = search(lambda scale: (scale - 2).square().sum(), grid)
    second, second_loss, _ = search(lambda scale: (scale - 1).square().sum(), grid)

    assert first_candidate.item() == 1.0
    assert second_candidate.item() == 2.0
    assert (first.item(), first_loss) == (2.0, 0.0)
    assert (second.item(), second_loss) == (1.0, 0.0)
    if device == "cpu":
        assert second.data_ptr() != first_candidate.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("dtype, group_size", [(torch.bfloat16, 128), (torch.float16, -1)])
def test_large_cuda_weight_statistics_use_bounded_reductions_and_exact_sums(dtype, group_size):
    from torch.utils._python_dispatch import TorchDispatchMode

    class RowReductions(TorchDispatchMode):
        def __init__(self):
            self.sizes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.sum.dim_IntList:
                self.sizes.append(args[0].numel())
            return func(*args, **(kwargs or {}))

    weight = torch.randn(4096, 4096, generator=torch.Generator().manual_seed(8928)).to(dtype)
    chunks = weight.float().abs().reshape(4096, -1, 4096 if group_size < 0 else group_size)
    normalized = chunks / (chunks.amax(dim=2, keepdim=True) + 1e-6)
    reference = (normalized.reshape_as(weight).double().mean(dim=0)).to(dtype)
    cuda_weight = weight.cuda()

    with RowReductions() as reduction:
        stats = weight_mean([cuda_weight], group_size)

    assert reduction.sizes and max(reduction.sizes) <= 2 * 1024 * 1024
    torch.testing.assert_close(stats.cpu(), reference, rtol=0, atol=0)
    activation_stats = torch.ones_like(stats)
    expected = candidate_scales(activation_stats, reference.cuda())
    actual = candidate_scales(activation_stats, stats)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
