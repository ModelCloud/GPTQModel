# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ grid construction reuses the widened channel statistics (#8561)."""

import pytest
import torch

from gptqmodel.quantization.awq.search import candidate_scales, wide_float64


pytestmark = [pytest.mark.cpu]


def _per_candidate_oracle(x_mean, w_mean, *, n_grid, duo_scaling):
    """The previous loop: widen both statistics again for every candidate."""

    grid = []
    for ratio in range(n_grid):
        ratio = ratio / n_grid
        device = x_mean.device
        wide_x = wide_float64(x_mean)
        if duo_scaling:
            dtype = torch.result_type(x_mean, w_mean)
            scales = (
                wide_x.pow(ratio) / (wide_float64(w_mean).pow(1 - ratio) + 1e-4)
            ).clamp(min=1e-4)
        else:
            dtype = x_mean.dtype
            scales = wide_x.pow(ratio).clamp(min=1e-4).view(-1)
        scales = scales / (scales.max() * scales.min()).sqrt()
        scales = scales.to(device=device, dtype=dtype)
        grid.append(
            torch.where(
                torch.isfinite(scales) & (scales > 0),
                scales,
                torch.ones_like(scales),
            )
        )
    return grid


@pytest.mark.parametrize("duo_scaling", [True, False])
def test_grid_is_bit_identical_to_the_per_candidate_oracle(duo_scaling: bool):
    generator = torch.Generator().manual_seed(0)
    x_mean = torch.rand(257, generator=generator, dtype=torch.bfloat16) + 0.5
    w_mean = torch.rand(257, generator=generator, dtype=torch.bfloat16) + 0.5

    expected = _per_candidate_oracle(x_mean, w_mean, n_grid=17, duo_scaling=duo_scaling)
    actual = list(candidate_scales(x_mean, w_mean, n_grid=17, duo_scaling=duo_scaling))

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_statistics_are_widened_once_per_grid(monkeypatch: pytest.MonkeyPatch):
    import gptqmodel_torch.awq_search as impl

    calls: list[torch.Tensor] = []
    real_wide = impl.wide_float64

    def _counting_wide(value: torch.Tensor) -> torch.Tensor:
        calls.append(value)
        return real_wide(value)

    monkeypatch.setattr(impl, "wide_float64", _counting_wide)

    generator = torch.Generator().manual_seed(1)
    x_mean = torch.rand(64, generator=generator, dtype=torch.bfloat16)
    w_mean = torch.rand(64, generator=generator, dtype=torch.bfloat16)

    list(impl.candidate_scales(x_mean, w_mean, n_grid=20, duo_scaling=True))
    assert len(calls) == 2
    assert calls[0] is x_mean
    assert calls[1] is w_mean

    calls.clear()
    list(impl.candidate_scales(x_mean, w_mean, n_grid=20, duo_scaling=False))
    assert len(calls) == 1
    assert calls[0] is x_mean
