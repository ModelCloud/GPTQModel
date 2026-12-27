# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import w4a_nvfp4_triton as native


@pytest.mark.cuda
@pytest.mark.parametrize(("recipe", "kernel_name"), [
    ("nvidia_headroom", "_quantize_nvfp4_input_nvidia"),
    ("four_six", "_quantize_nvfp4_input_four_six"),
    ("least_squares", "_quantize_nvfp4_input"),
    ("least_squares_grid", "_quantize_nvfp4_input"),
])
@pytest.mark.parametrize("rows", [3, 128])
@torch.inference_mode()
def test_nvfp4_pack_launches_only_real_rows_when_padding_dominates(recipe, kernel_name, rows, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("PTX FP8 conversion for NVFP4 carrier packing is required")

    width = 4096
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    global_scale = torch.full((), 0.125, dtype=torch.float32, device=x.device)
    kernel = getattr(native, kernel_name)
    codes = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((width // 128, 1024), dtype=torch.float8_e4m3fn, device=x.device)
    options = {"GRID_SEARCH": recipe == "least_squares_grid"} if kernel_name == "_quantize_nvfp4_input" else {}
    kernel[(128, width // 128)](x, global_scale, codes, scales, rows, width, 128, num_warps=4, **options)
    grids = []

    class ObserveGrid:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    monkeypatch.setattr(native, kernel_name, ObserveGrid())
    actual_codes, actual_scales = native.nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe)
    torch.testing.assert_close(actual_codes.view(torch.uint8), codes, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.view(torch.uint8), scales.view(torch.uint8), rtol=0, atol=0)
    assert grids == [(rows, width // 128)]
