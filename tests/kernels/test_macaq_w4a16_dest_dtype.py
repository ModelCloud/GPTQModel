# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.utils import macaq_triton


@pytest.mark.cuda
@pytest.mark.parametrize("wide_weight", [False, True])
@torch.inference_mode()
def test_macaq_w4a16_decodes_once_in_the_consuming_dtype(wide_weight):
    if not torch.cuda.is_available() or torch.version.hip is not None or not macaq_triton.macaq_cuda.supported(torch.device("cuda"), torch.float16):
        pytest.skip("NVIDIA CUDA bindings required")
    n, k = 128, 256
    packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((n, k // 32), 123, dtype=torch.uint8, device=packed.device)
    x = torch.zeros((16, k), dtype=torch.float16, device=packed.device)
    x[:, 0] = 0.5
    bias = torch.full((n,), 0.0625, dtype=torch.float32, device=packed.device)

    def run():
        return macaq_triton.mxfp4_w4a16_linear(x, packed, scales, bias=bias, wide_weight=wide_weight)

    run()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result = run()
    torch.testing.assert_close(result, torch.full_like(result, 0.09375), rtol=0, atol=0)
    weight_casts = [event for event in profile.key_averages(group_by_input_shape=True)
                    if event.key == "aten::_to_copy" and event.input_shapes[0] == [n, k]]
    assert not weight_casts


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("offset", [0, 1])
@torch.inference_mode()
def test_native_macaq_every_code_and_scale(dtype, offset, monkeypatch):
    """Decode all byte pairs at every E8M0 exponent, including padded scales."""
    from gptqmodel.quantization.macaq import dequantize_mxfp4
    from gptqmodel.utils import macaq_cuda

    if not torch.cuda.is_available() or not macaq_cuda.supported(torch.device("cuda"), dtype):
        pytest.skip("NVIDIA CUDA bindings required")
    monkeypatch.setattr(macaq_triton, "TRITON_AVAILABLE", False)
    with torch.cuda.stream(torch.cuda.Stream()):
        packed = torch.arange(256 * 256 + offset, device="cuda").byte()[offset:].reshape(256, 256)
        scales = torch.arange(256, device="cuda").byte()[:, None].repeat(1, 17)
        expected = dequantize_mxfp4(packed, scales, 512, dtype=dtype)
        actual = macaq_triton._dequant_w4(packed, scales, dtype=dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(torch.signbit(actual[actual == 0]), torch.signbit(expected[expected == 0]))


def test_macaq_native_offsets_widen_before_multiplication():
    from gptqmodel.utils import macaq_cuda

    assert "(long long)blockIdx.x * blockDim.x" in macaq_cuda._SOURCE.read_text()


@pytest.mark.cuda
@torch.inference_mode()
def test_macaq_w4a16_eager_without_triton(monkeypatch):
    from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
    from gptqmodel.quantization import macaq
    from gptqmodel.utils import macaq_cuda

    if not torch.cuda.is_available() or not macaq_cuda.supported(torch.device("cuda"), torch.float16):
        pytest.skip("NVIDIA CUDA bindings required")
    layer = MacaqLinear(
        bits=4, group_size=32, in_features=64, out_features=16, activation_precision="w4a16",
        rotation="none", pre_mode="none", dtype=torch.float16,
    ).cuda().eval()
    layer.W_packed.fill_(0x22)
    layer.W_scales.fill_(127)
    layer.post_init()
    monkeypatch.setattr(macaq_triton, "TRITON_AVAILABLE", False)
    monkeypatch.setattr(macaq, "dequantize_mxfp4", lambda *a, **kw: pytest.fail("unexpected portable decode"))
    x = torch.ones((2, 64), dtype=torch.float16, device="cuda")
    torch.testing.assert_close(layer(x), x.new_full((2, 16), 64.0), rtol=0, atol=0)
