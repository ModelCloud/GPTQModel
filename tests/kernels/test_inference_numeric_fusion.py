# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from .test_inference_numeric_range import check


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("columns", [129, 1024, 4096, 32768])
@pytest.mark.parametrize("power", [0, 8, 120, -20, -130])
def test_qqq_fused_quantization_thresholds(dtype, columns, power):
    import gptqmodel.nn_modules.qlinear.qqq as qqq

    if dtype == torch.float16 and power in (-130, 120):
        pytest.skip("FP16 cannot represent this input range")
    # Exact half-steps and one input ULP either side, including both signs.
    midpoints = torch.arange(-126.5, 127., dtype=torch.float64).to(dtype)
    neighbors = torch.stack((
        torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf"))),
        midpoints,
        torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
    ), -1).flatten()
    values = neighbors.repeat((columns + neighbors.numel() - 1) // neighbors.numel())[:columns]
    values[:2] = torch.tensor([-127., 127.], dtype=dtype)
    source = torch.stack((values, -values, torch.zeros_like(values)))
    source = (source.double() * 2.**power).to(dtype)
    # Independent arithmetic with explicit FP32 scale and quotient rounding.
    scale = (source.double().abs().amax(-1, keepdim=True) / 127).float()
    scale[scale == 0] = 1
    expected = (source.double() / scale.double()).float().double().round().clamp(-128, 127).to(torch.int8)
    x = source.cuda()
    before = x.clone()
    codes, actual_scale = qqq.QQQLinear.dynamic_quant(None, x)
    torch.testing.assert_close(codes.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_fused_random_and_fallback(dtype, monkeypatch):
    import gptqmodel.nn_modules.qlinear.qqq as qqq

    x = torch.randn((7, 4096), generator=torch.Generator().manual_seed(67), dtype=dtype).cuda()
    fused_q, fused_s = qqq.QQQLinear.dynamic_quant(None, x)
    monkeypatch.setattr(qqq, "_qqq_gpu_quantizer", lambda: None)
    eager_q, eager_s = qqq.QQQLinear.dynamic_quant(None, x)
    torch.testing.assert_close(fused_q, eager_q, rtol=0, atol=0)
    torch.testing.assert_close(fused_s, eager_s, rtol=1e-6, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_qqq_quantization_layout_and_empty(monkeypatch):
    import gptqmodel.nn_modules.qlinear.qqq as qqq

    codes, scales = qqq.QQQLinear.dynamic_quant(None, torch.empty((0, 128), device="cuda"))
    assert codes.shape == (0, 128) and scales.shape == (0, 1)

    # A strided 2-D view now dispatches to the native kernel, which reads the
    # caller's row and column strides without materializing a contiguous copy.
    from gptqmodel.nn_modules.qlinear import qqq_cuda

    real = qqq_cuda.dynamic_quant
    dispatched = []

    def spy(x):
        dispatched.append(x.shape)
        return real(x)

    monkeypatch.setattr(qqq, "_qqq_gpu_quantizer", lambda: spy)
    strided = torch.ones((128, 3), device="cuda").t()
    assert not strided.is_contiguous()
    codes, scales = qqq.QQQLinear.dynamic_quant(None, strided)
    assert dispatched == [strided.shape]
    assert codes.is_contiguous()
    torch.testing.assert_close(codes, torch.full_like(codes, 127), rtol=0, atol=0)
    torch.testing.assert_close(scales, torch.full_like(scales, 1 / 127), rtol=0, atol=0)

    def unexpected_fusion():
        raise AssertionError("oversized rows must use the Torch path")

    monkeypatch.setattr(qqq, "_qqq_gpu_quantizer", unexpected_fusion)
    x = torch.ones((1, 32769), device="cuda")
    codes, scales = qqq.QQQLinear.dynamic_quant(None, x)
    torch.testing.assert_close(codes, torch.full_like(codes, 127), rtol=0, atol=0)
    torch.testing.assert_close(scales, torch.full_like(scales, 1 / 127), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["padded_rows", "column_stride"])
def test_qqq_direct_cuda_quantizes_strided_views(dtype, layout):
    from gptqmodel.nn_modules.qlinear.qqq_cuda import dynamic_quant

    generator = torch.Generator(device="cuda").manual_seed(536)
    storage_width = 136 if layout == "padded_rows" else 256
    storage = torch.randn((7, storage_width), device="cuda", dtype=dtype, generator=generator)
    x = storage[:, :128] if layout == "padded_rows" else storage[:, ::2]
    assert not x.is_contiguous()
    expected_scale = x.float().abs().amax(dim=-1, keepdim=True).div(127.0)
    expected_codes = (x.float() / expected_scale).round().clamp(-128, 127).to(torch.int8)

    codes, scales = dynamic_quant(x)
    torch.cuda.synchronize()
    assert codes.shape == x.shape and scales.shape == (7, 1)
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scale, rtol=1e-6, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", ["q4_0", "q8_0", "q4_k", "q5_k", "q6_k"])
def test_gguf_fused_chunk_accumulation(dtype, bits):
    from .test_gguf_torch_cpu import _build_module, _oracle_dequantize

    _, module = _build_module(bits, in_features=513, out_features=65, seed=73)
    weight = torch.from_numpy(_oracle_dequantize(module.qweight, bits.upper())[:, :513]).double()
    source = torch.randn((7, 513), generator=torch.Generator().manual_seed(91), dtype=dtype)
    expected = source.double() @ weight.t() + module.bias.double()
    module = module.cuda()
    module.gguf_fused_chunk_blocks = 1
    for _ in range(2):
        actual = module._forward_fused_k(source.cuda(), bias=module.bias)
        assert actual.dtype == dtype and actual.isfinite().all()
        torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=2e-3, atol=2e-3)
    assert set(dict(module.named_buffers())) == {"qweight", "bias"}


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="Native AWQ requires CUDA")
@pytest.mark.parametrize("rows", [32, 33, 64, 65, 128, 129, 192, 193, 256])
@pytest.mark.parametrize("columns", [256, 512])
def test_awq_prefill_fused_store(rows, columns):
    from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear

    k = 2048
    generator = torch.Generator().manual_seed(41)
    codes = torch.randint(0, 16, (columns, k), generator=generator)
    # Powers of two make source weights and their packed reconstruction exact.
    weights = (codes - 8).double() / 128
    linear = torch.nn.Linear(k, columns, bias=False, dtype=torch.float16)
    linear.weight.data.copy_(weights)
    module = AwqGEMVFastLinear(bits=4, group_size=128, sym=False, desc_act=False,
                             in_features=k, out_features=columns, bias=False,
                             register_buffers=True, pack_dtype=torch.int16)
    module.pack(linear, torch.full((columns, k // 128), 1 / 128, dtype=torch.float16),
                torch.full((columns, k // 128), 8, dtype=torch.float16))
    module = module.cuda().eval()
    module.post_init()
    source = torch.randn((rows, k), generator=generator, dtype=torch.float16)
    expected = source.double() @ weights.t()
    check(module, source.cuda(), expected.cuda())


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="Native AWQ requires CUDA")
@pytest.mark.parametrize("cls_name", ["gemv", "gemv_fast"])
@pytest.mark.parametrize("rows", [1, 2, 9])
def test_awq_bias_add_preserves_bf16_output_dtype(cls_name, rows):
    """A packed FP16 bias must not promote a BF16 result to FP32.

    Both native AWQ GEMV paths keep ``bias`` in FP16 because the kernel is FP16
    only. Adding it to the result *after* the result is cast back to BF16
    promotes that sum to FP32 (BF16 + FP16 -> FP32), so the epilogue must
    restore the input dtype after adding the bias.

    The fixture keeps every value an exact multiple of 2**-7 with magnitude
    below 16, which BF16 represents exactly. The oracle is independent FP64
    arithmetic over the same quantized weights, so the comparison is exact and
    isolates the dtype regression from output rounding.
    """
    if cls_name == "gemv":
        from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear as cls
    else:
        from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear as cls

    k, n = 2048, 256
    generator = torch.Generator().manual_seed(17)
    codes = torch.full((n, k), 8, dtype=torch.int64)
    choices = torch.tensor([7, 8, 9], dtype=torch.int64)
    codes.copy_(choices[torch.randint(0, 3, (n, k), generator=generator)])
    weights = (codes.double() - 8) / 128
    bias = torch.randint(-2, 13, (n,), generator=generator).double() / 128

    linear = torch.nn.Linear(k, n, bias=True, dtype=torch.float16)
    linear.weight.data.copy_(weights)
    linear.bias.data.copy_(bias)

    kwargs = {"pack_dtype": torch.int16} if cls_name == "gemv_fast" else {}
    module = cls(bits=4, group_size=128, sym=True, desc_act=False, in_features=k,
                 out_features=n, bias=True, register_buffers=True, **kwargs)
    module.pack(linear, torch.full((n, k // 128), 1 / 128, dtype=torch.float16),
                torch.full((n, k // 128), 8, dtype=torch.float16))
    module = module.cuda().eval()
    module.post_init()

    assert module.bias.dtype == torch.float16
    values = torch.tensor([-1.0, 0.0, 1.0])
    source = values[torch.randint(0, 3, (rows, k), generator=generator)]
    source = source.to(torch.bfloat16)
    expected = source.double() @ weights.t() + bias
    with torch.inference_mode():
        actual = module(source.cuda())

    assert actual.dtype == torch.bfloat16
    # Every value above is exact in BF16, so this is not a rounding tolerance.
    torch.testing.assert_close(actual.cpu(), expected.to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="Native AWQ requires CUDA")
@pytest.mark.parametrize("cls_name", ["gemv", "gemv_fast"])
@pytest.mark.parametrize("shape", [(1, 2048), (2, 1, 2048), (9, 2048)])
def test_awq_bf16_bias_cancellation(cls_name, shape):
    """Do not round either FP16 operand to BF16 before adding the bias."""
    if cls_name == "gemv":
        from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear as cls
    else:
        from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear as cls

    k, n = 2048, 256
    weights = torch.zeros((n, k), dtype=torch.float64)
    signs = torch.arange(n).remainder(2).double().mul(2).sub(1)
    weights[:, 0] = signs
    weights[n // 2:, 1] = signs[n // 2:]
    bias = -signs * 255.5
    bias[n // 2:] = -signs[n // 2:] * 256
    linear = torch.nn.Linear(k, n, bias=True, dtype=torch.float16)
    linear.weight.data.copy_(weights)
    linear.bias.data.copy_(bias)
    kwargs = {"pack_dtype": torch.int16} if cls_name == "gemv_fast" else {}
    module = cls(bits=4, group_size=128, sym=True, desc_act=False, in_features=k,
                 out_features=n, bias=True, register_buffers=True, **kwargs)
    module.pack(linear, torch.ones((n, k // 128), dtype=torch.float16),
                torch.full((n, k // 128), 8, dtype=torch.float16))
    module = module.cuda().eval()
    module.post_init()
    source = torch.zeros(shape, dtype=torch.bfloat16)
    source[..., 0] = 256
    source[..., 1] = 0.5
    expected = source.double() @ weights.t() + bias
    with torch.inference_mode():
        for _ in range(2):
            actual = module(source.cuda())
            assert actual.dtype == source.dtype
            torch.testing.assert_close(actual.cpu().double(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA GPU required")
@pytest.mark.parametrize("width", [129, 2048, 4096, 8193, 11008, 32768])
def test_qqq_native_row_bounds_and_stream(width, monkeypatch):
    from gptqmodel.nn_modules.qlinear import qqq_cuda
    from gptqmodel.quantization.qqq_activation import qqq_activation_quantize

    if qqq_cuda.driver is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 and CUDA bindings required")
    monkeypatch.setattr(qqq_cuda, "qqq_activation_quantize", lambda *_: pytest.fail("unexpected fallback"))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for offset in (0, 1):
            x = torch.randn(3 * width + offset, device="cuda", dtype=torch.float16)[offset:].view(3, width)
            codes, scales = qqq_cuda.dynamic_quant(x)
            expected = qqq_activation_quantize(x)
            torch.testing.assert_close((codes, scales), expected, rtol=0, atol=0)
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_qqq_activation_fullgraph():
    from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
    from gptqmodel.quantization.qqq_activation import qqq_activation_quantize

    x = torch.randn(2, 4096, device="cuda", dtype=torch.float16)
    compiled = torch.compile(QQQLinear.dynamic_quant, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(None, x), qqq_activation_quantize(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_qqq_activation_fullgraph_strided_input():
    from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
    from gptqmodel.quantization.qqq_activation import qqq_activation_quantize

    x = torch.randn(128, 3, device="cuda", dtype=torch.float16).t()
    assert not x.is_contiguous()
    compiled = torch.compile(QQQLinear.dynamic_quant, fullgraph=True, backend="eager")
    codes, scales = compiled(None, x)
    expected_codes, expected_scales = qqq_activation_quantize(x)
    assert codes.is_contiguous()
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)
