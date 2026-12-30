# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import w4a_nvfp4_cuda as native


@pytest.mark.cuda
@pytest.mark.parametrize("recipe", ["nvidia_headroom", "four_six", "least_squares", "least_squares_grid"])
@pytest.mark.parametrize("rows", [3, 128])
@torch.inference_mode()
def test_nvfp4_pack_launches_only_real_rows_when_padding_dominates(recipe, rows, monkeypatch):
    if native.driver is None or not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("PTX FP8 conversion for NVFP4 carrier packing is required")

    width = 4096
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    global_scale = torch.full((), 0.125, dtype=torch.float32, device=x.device)
    grids = []
    launch = native.driver.cuLaunchKernel

    def observe(kernel, gx, gy, gz, *args):
        grids.append((gx, gy, gz))
        return launch(kernel, gx, gy, gz, *args)

    monkeypatch.setattr(native.driver, "cuLaunchKernel", observe)
    actual_codes, actual_scales = native.nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe)
    assert grids == [(width // 128, rows, 1)]
    padded = torch.nn.functional.pad(x, (0, 0, 0, 128 - rows))
    codes, scales = native.nvfp4_pack_and_swizzle(padded, global_scale, recipe=recipe)
    # Encoded zero blocks have unit scale. Unused rows must have zero scale.
    view = scales.view(torch.uint8).view(width // 128, 2, 32, 4, 4)
    for row in range(rows, 128):
        view[:, :, row % 32, row // 32, :] = 0
    torch.testing.assert_close(actual_codes.view(torch.uint8), codes[:rows].view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.view(torch.uint8), scales.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("recipe", ["nvidia", "four_six", "least_squares", "least_squares_grid"])
def test_nvfp4_pack_matches_portable_and_poisons_nonfinite_blocks(recipe, monkeypatch):
    if native.driver is None or not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires native CUDA E4M3 conversion")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(129, 256, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor(0.003, device="cuda")
        actual = native.nvfp4_pack_and_swizzle(x, scale, recipe=recipe)
        with monkeypatch.context() as patch:
            patch.setattr(native, "driver", None)
            reference = native.nvfp4_pack_and_swizzle(x, scale, recipe=recipe)
        for a, b in zip(actual, reference):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        x[0, 0] = float("nan")
        x[-1, -1] = float("inf")
        codes, scales = native.nvfp4_pack_and_swizzle(x, scale, recipe=recipe)
        decoded = native.nvfp4_decode(codes, scales, scale, 256, torch.float32)
        assert torch.isnan(decoded[0, :16]).all()
        assert torch.isnan(decoded[-1, -16:]).all()
        assert torch.isfinite(decoded[1:-1]).all()
