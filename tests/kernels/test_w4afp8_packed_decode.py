# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_cuda import fp8_linear_prepacked, fp8_pack
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.utils.arch import cuda_capability
from tests.w4a_hardware_marks import CUDA_FP8, FP8_HARDWARE


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("encoded", [False, True])
@torch.inference_mode()
def test_w4afp8_consumes_packed_weights_without_staging(encoded, monkeypatch):
    capability = cuda_capability(torch.device("cuda"))
    if capability < (8, 9):
        pytest.skip("W4A FP8 kernels require Ada or newer")
    k = n = 4096
    layer = W4AFP8Linear(bits=4, group_size=128, sym=True, desc_act=False,
                        in_features=k, out_features=n, bias=True).cuda().eval()
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.03125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    native = layer.fp8_weight_operand
    staging = []

    def observe():
        staging.append(True)
        return native()

    monkeypatch.setattr(layer, "fp8_weight_operand", observe)
    for rows, expected_staging in [(1, []), (32, []), (512, [])]:
        x = torch.zeros((rows, k), device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 0.5
        out = layer(pack_activation(x, "w4afp8") if encoded else x)
        torch.testing.assert_close(out, torch.full_like(out, 0.078125), rtol=0, atol=0)
        assert staging == expected_staging


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4afp8_prefill_does_not_stage_the_full_weight_plane():
    if cuda_capability(torch.device("cuda")) < (8, 9):
        pytest.skip("W4A FP8 kernels require Ada or newer")
    k = n = 4096
    rows = 512
    layer = W4AFP8Linear(bits=4, group_size=128, sym=True, desc_act=False,
                        in_features=k, out_features=n, bias=True).cuda().eval()
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.03125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    generator = torch.Generator(device="cuda").manual_seed(1977)
    x = torch.randn((rows, k), generator=generator, device="cuda", dtype=torch.bfloat16)

    def run():
        return layer(x)

    actual = run()
    q, row_scale = fp8_pack(x)
    staged = fp8_linear_prepacked(
        q, row_scale, layer.fp8_weight_operand(), layer.scales, layer.bias, torch.bfloat16,
    )
    assert torch.equal(actual, staged)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    # Staging the 4096x4096 E4M3 plane adds 16 MiB to the 6 MiB
    # activation/output pair; the packed path must stay below that.
    assert peak < 12 * 1024 * 1024, (
        f"W4AFP8 prefill forward peaked at {peak / 1024**2:.2f} MiB, expected below 12 MiB"
    )
