# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The NVFP4 group kernel addresses each row independently (#4551)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear import w4a_nvfp4_cuda as native
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = pytest.mark.skipif(IS_ROCM or not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("columns", [4, 257])
@pytest.mark.parametrize("portable", [False, True])
def test_accumulate_mask_stops_at_the_row_limit(columns, portable, monkeypatch):
    """A partial output tile must leave trailing storage untouched."""
    if portable:
        monkeypatch.setattr(native, "driver", None)
    rows = 3
    both = torch.zeros((rows, columns * 2), device="cuda")
    scale = torch.ones(columns, device="cuda")
    global_scale = torch.ones((), device="cuda")
    acc = torch.empty(rows, columns, device="cuda")
    storage = torch.full((rows * columns + 256,), float("nan"), device="cuda")
    output = storage[:-256].view(rows, columns)
    native.nvfp4_accumulate_group(both, scale, global_scale, None, acc, output, first=True, last=True)
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isnan(storage[-256:]).all()


def test_accumulate_mask_covers_indices_past_the_int32_product(monkeypatch):
    """The launch passes rows and columns separately, avoiding a 32-bit product."""
    if native.driver is None:
        pytest.skip("CUDA Python bindings unavailable")
    columns = 14336
    rows = (2**31) // columns + 1
    # Simulate large buffers with real device pointers and intercept the launch to
    # avoid committing tens of GiB. Only the first tile is executed.
    both = torch.zeros((1, 2 * columns), device="cuda")
    scale = torch.ones(columns, device="cuda")
    global_scale = torch.ones((), device="cuda")
    acc = torch.empty(1, columns, device="cuda")
    output = torch.full_like(acc, float("nan"))
    launch = native.driver.cuLaunchKernel

    def first_tile(kernel, grid_x, grid_y, grid_z, *args):
        assert grid_x * 256 == columns and grid_y * grid_z >= rows
        return launch(kernel, 1, 1, 1, *args)

    class LogicalRows:
        def __init__(self, data):
            self.shape = (rows, data.shape[1])
            self.device, self.dtype = data.device, data.dtype
            self.data_ptr, self.is_contiguous = data.data_ptr, data.is_contiguous
            self.is_cuda = True

        def numel(self):
            return rows * self.shape[1]

    monkeypatch.setattr(native.driver, "cuLaunchKernel", first_tile)
    native.nvfp4_accumulate_group(
        LogicalRows(both), scale, global_scale, None, LogicalRows(acc), LogicalRows(output), first=True, last=True,
    )
    assert torch.equal(output[0, :256], torch.zeros(256, device="cuda"))
    assert torch.isnan(output[0, 256:]).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_accumulate_output_matches_torch_oracle(dtype):
    """Preserve separate FP32 rounding over first, middle and final groups."""
    rows, columns = 3, 259
    torch.manual_seed(0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        group_scales = torch.rand(columns, device="cuda", dtype=dtype)
        global_scale = torch.tensor(0.75, device="cuda")
        bias = torch.randn(columns, device="cuda", dtype=dtype)
        token_scale = torch.rand(rows, device="cuda")
        accumulator = torch.empty(rows, columns, device="cuda")
        output = torch.empty_like(accumulator, dtype=dtype)
        total = torch.zeros_like(accumulator)
        for group in range(3):
            both = torch.randn(rows, 2 * columns, device="cuda")
            native.nvfp4_accumulate_group(
                both, group_scales, global_scale, bias, accumulator, output,
                first=group == 0, last=group == 2, token_scale=token_scale,
            )
            total += (both[:, :columns] + 4 * both[:, columns:]) * group_scales
        expected = (total * global_scale * token_scale[:, None] + bias).to(dtype)
        assert torch.equal(output, expected)


def test_decode_matches_portable_unswizzle(monkeypatch):
    if torch.cuda.get_device_capability() < (8, 9) or native.driver is None or not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("native E4M3 conversion requires SM89+ and CUDA bindings")
    # Include a second row tile and every possible E2M1 code.
    codes = torch.arange(129 * 128, device="cuda").byte().reshape(129, 128).view(torch.float4_e2m1fn_x2)
    scales = torch.rand((2, 2048), device="cuda").to(torch.float8_e4m3fn)
    factor = torch.tensor(0.75, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = native.nvfp4_decode(codes, scales, factor, 256, torch.float32)
        monkeypatch.setattr(native, "driver", None)
        expected = native.nvfp4_decode(codes, scales, factor, 256, torch.float32)
        assert torch.equal(actual, expected)
