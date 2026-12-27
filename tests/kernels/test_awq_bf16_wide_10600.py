# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AWQ GEMM on ROCm must stay packed for BF16 activations and wide scales.

The dense ``AwqTorchLinear`` fallback and the non-FP16-scale dense fallback in
``AwqGemmTritonFn`` reconstruct the full ``[K, N]`` weight on every forward.
A 4096x4096 layer therefore allocates over 100 MiB of transient memory for a
single decode row. These regressions pin the non-materializing path and its
bounded fallback on the selected AWQ GEMM kernel.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.gemm_awq_triton import AwqGEMMTritonLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import clear_validation_cache, select_quant_linear


HAS_ACCELERATOR = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(
    not HAS_ACCELERATOR,
    reason="AWQ Triton GEMM requires a CUDA or ROCm accelerator",
)

IS_ROCM = torch.version.hip is not None
_DEVICE = torch.device("cuda", torch.cuda.current_device() if HAS_ACCELERATOR else None)
_DEVICE_FAMILY = DEVICE.ROCM if IS_ROCM else DEVICE.CUDA

# The classic AWQ INT4 lane order; the oracle and the packed fixture below
# implement it independently of the production packer.
_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack natural-order INT4 codes into AWQ GEMM words."""

    rows, cols = codes.shape
    assert cols % 8 == 0
    packed = torch.zeros((rows, cols // 8), dtype=torch.int32, device=codes.device)
    for lane, source in enumerate(_AWQ_ORDER):
        packed |= (codes[:, source::8].to(torch.int32) & 0xF) << (4 * lane)
    return packed


def _fixture(
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    scale_dtype: torch.dtype,
    device: torch.device,
    seed: int = 0,
    scale_range: tuple[float, float] = (0.01, 0.11),
    uniform_codes: tuple[int, int] | None = None,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // group_size
    if uniform_codes is None:
        codes = torch.randint(
            0, 16, (in_features, out_features),
            generator=generator, dtype=torch.int32,
        )
        zeros = torch.randint(
            0, 16, (groups, out_features),
            generator=generator, dtype=torch.int32,
        )
    else:
        code, zero = uniform_codes
        codes = torch.full((in_features, out_features), code, dtype=torch.int32)
        zeros = torch.full((groups, out_features), zero, dtype=torch.int32)
    low, high = scale_range
    scales = (
        torch.rand(groups, out_features, generator=generator, dtype=torch.float32)
        * (high - low) + low
    ).to(scale_dtype)
    qweight = _pack_codes(codes).to(device)
    qzeros = _pack_codes(zeros).to(device)
    scales = scales.to(device)
    return codes, zeros, scales, qweight, qzeros


def _oracle_weight(codes, zeros, scales, group_size, dtype=torch.float64):
    device = scales.device
    group_index = torch.arange(
        codes.shape[0], device=device, dtype=torch.int64
    ) // group_size
    zeros_wide = zeros.to(device=device, dtype=dtype)[group_index]
    scales_wide = scales.to(dtype)[group_index]
    return (codes.to(device=device, dtype=dtype) - zeros_wide) * scales_wide


def _assert_within_ulp(actual: torch.Tensor, expected: torch.Tensor, ulps: float = 2.0):
    """Compare against an FP64 oracle within ``ulps`` of the peak magnitude.

    A fixed per-element relative tolerance rejects near-zero outputs whose
    cancellation error is a fraction of an output ULP. Scaling the bound by
    the largest oracle output keeps the gate at the activation dtype's
    resolution without hiding a wrong scale or accumulation dtype.
    """

    dtype = actual.dtype
    eps = torch.finfo(dtype).eps
    delta = (actual.to(torch.float64) - expected.to(torch.float64)).abs()
    peak = expected.abs().max().item()
    tolerance = ulps * eps * max(peak, 1.0)
    assert torch.isfinite(actual).all(), "output contains a non-finite value"
    assert delta.max().item() <= tolerance, (
        f"max error {delta.max().item():.3e} exceeds {ulps} ULP of "
        f"{peak:.3e} ({tolerance:.3e}) for {dtype}"
    )


def _module(
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    device: torch.device = _DEVICE,
    fp32_accum: bool = True,
) -> AwqGEMMTritonLinear:
    module = AwqGEMMTritonLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        dtype=torch.float16,
        fp32_accum=fp32_accum,
        register_buffers=True,
    ).to(device).eval()
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    # Assigning a tensor preserves the checkpoint scale dtype instead of
    # narrowing into the FP16 buffer allocated by ``register_buffers``.
    module.scales = scales.clone()
    if bias is not None:
        module.bias = bias.clone()
    module.post_init()
    return module


def test_awq_triton_declares_and_validates_bfloat16():
    assert AwqGEMMTritonLinear.supports_dtype(torch.float16)
    assert AwqGEMMTritonLinear.supports_dtype(torch.bfloat16)
    ok, error = AwqGEMMTritonLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        dtype=torch.bfloat16,
        pack_dtype=torch.int32,
        device=_DEVICE_FAMILY,
        in_features=4096,
        out_features=4096,
    )
    assert ok, error


@pytest.mark.skipif(not IS_ROCM, reason="ROCm AUTO selection regression")
@pytest.mark.parametrize("dtype,backend,expected", [
    (torch.float16, BACKEND.AUTO, AwqGEMMTritonLinear),
    (torch.bfloat16, BACKEND.AUTO, AwqTorchLinear),
    (torch.bfloat16, BACKEND.AWQ_GEMM_TRITON, AwqGEMMTritonLinear),
])
def test_rocm_awq_triton_bfloat16_is_opt_in(dtype, backend, expected):
    clear_validation_cache()
    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.ROCM,
        backend=backend,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        dtype=dtype,
        in_features=4096,
        out_features=4096,
    )
    assert selected is expected, (
        f"{backend} selected {selected.__name__} for {dtype} on ROCm"
    )


@pytest.mark.parametrize("rows", [1, 16, 129])
@pytest.mark.parametrize("act_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "scale_dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["scale-fp16", "scale-bf16", "scale-fp32"],
)
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
def test_awq_triton_forward_matches_oracle(rows, act_dtype, scale_dtype, with_bias):
    in_features, out_features, group_size = 512, 512, 128
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=scale_dtype,
        device=_DEVICE,
        seed=17 + rows,
    )
    bias = (
        torch.randn(
            out_features,
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(3),
        ).to(device=_DEVICE, dtype=scale_dtype)
        if with_bias else None
    )
    module = _module(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bias=bias,
    )
    x = torch.randn(rows, in_features, device=_DEVICE, dtype=act_dtype)
    weight = _oracle_weight(codes, zeros, scales, group_size)
    expected = x.to(torch.float64) @ weight
    if bias is not None:
        expected = expected + bias.to(torch.float64)

    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize(_DEVICE)

    assert actual.dtype == act_dtype
    assert actual.shape == (rows, out_features)
    _assert_within_ulp(actual, expected)


def test_awq_triton_bfloat16_large_activation_stays_finite():
    """A native BF16 path must not narrow values above the FP16 range."""

    in_features, out_features, group_size = 256, 128, 128
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=torch.float16,
        device=_DEVICE,
        uniform_codes=(1, 0),
        scale_range=(0.5, 0.5),
    )
    module = _module(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
    )
    # 2**17 is exactly representable in BF16 and above FP16's 65504 limit.
    x = torch.full((1, in_features), float(2**17), device=_DEVICE, dtype=torch.bfloat16)
    expected = x.to(torch.float64) @ _oracle_weight(codes, zeros, scales, group_size)

    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize(_DEVICE)

    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all(), "BF16 activation overflowed through FP16 compute"
    _assert_within_ulp(actual, expected)


@pytest.mark.parametrize(
    ("rows", "act_dtype", "scale_dtype"),
    [
        (1, torch.float16, torch.float16),
        (1, torch.float16, torch.bfloat16),
        (1, torch.float16, torch.float32),
        (1, torch.bfloat16, torch.float16),
        (1, torch.bfloat16, torch.bfloat16),
        (129, torch.float16, torch.float16),
        (129, torch.float16, torch.bfloat16),
        (129, torch.bfloat16, torch.float16),
        (129, torch.bfloat16, torch.bfloat16),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_awq_triton_large_layer_peak_memory_is_bounded(rows, act_dtype, scale_dtype):
    """Neither the fused decode nor the tiled dense plan materializes the layer."""

    in_features, out_features, group_size = 4096, 4096, 128
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=scale_dtype,
        device=_DEVICE,
        seed=23,
    )
    module = _module(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
    )
    x = torch.randn(rows, in_features, device=_DEVICE, dtype=act_dtype)
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize(_DEVICE)
        torch.cuda.reset_peak_memory_stats(_DEVICE)
        baseline = torch.cuda.memory_allocated(_DEVICE)
        actual = module(x)
        torch.cuda.synchronize(_DEVICE)
        peak = torch.cuda.max_memory_allocated(_DEVICE) - baseline

    assert actual.dtype == act_dtype and torch.isfinite(actual).all()
    # Decode must stay entirely inside the fused tile. The dense plan is only
    # selected for large M; its 32 MiB decoded-weight tile plus the matmul
    # workspace stays below a materialized 64 MiB FP32 layer weight.
    limit = 4 * 1024 * 1024 if rows == 1 else 128 * 1024 * 1024
    assert peak < limit, f"transient peak {peak / 1048576:.2f} MiB exceeds {limit / 1048576:.0f} MiB"
    weight = _oracle_weight(codes, zeros, scales, group_size, dtype=torch.float32)
    expected = x.to(torch.float32) @ weight
    _assert_within_ulp(actual, expected)


@pytest.mark.skipif(not IS_ROCM, reason="ROCm BF16 Triton decode regression")
def test_rocm_explicit_bfloat16_decode_peak_memory_is_bounded():
    in_features, out_features, group_size = 4096, 4096, 128
    clear_validation_cache()
    selected = select_quant_linear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=True,
        device=DEVICE.ROCM,
        backend=BACKEND.AWQ_GEMM_TRITON,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        dtype=torch.bfloat16,
        in_features=in_features,
        out_features=out_features,
    )
    assert selected is AwqGEMMTritonLinear, f"Explicit Triton selected {selected.__name__}"

    _, _, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=torch.bfloat16,
        device=_DEVICE,
        seed=31,
    )
    module = selected(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        dtype=torch.bfloat16,
        register_buffers=True,
    ).to(_DEVICE).eval()
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales = scales.clone()
    module.post_init()

    x = torch.randn(1, in_features, device=_DEVICE, dtype=torch.bfloat16)
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize(_DEVICE)
        torch.cuda.reset_peak_memory_stats(_DEVICE)
        baseline = torch.cuda.memory_allocated(_DEVICE)
        actual = module(x)
        torch.cuda.synchronize(_DEVICE)
        peak = torch.cuda.max_memory_allocated(_DEVICE) - baseline

    assert actual.dtype == torch.bfloat16 and torch.isfinite(actual).all()
    assert peak < 24 * 1024 * 1024, f"transient peak {peak / 1048576:.2f} MiB is not bounded"


@pytest.mark.parametrize("act_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "scale_dtype",
    [torch.bfloat16, torch.float32],
    ids=["scale-bf16", "scale-fp32"],
)
def test_awq_triton_gemm_kernel_accepts_wide_scales(act_dtype, scale_dtype):
    """The low-level GEMM accepts BF16/FP32 scales and BF16 activations."""

    from gptqmodel.quantization.awq.modules.triton.gemm import awq_gemm_triton

    in_features, out_features, group_size = 256, 128, 128
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=scale_dtype,
        device=_DEVICE,
        seed=41,
    )
    x = torch.randn(4, in_features, device=_DEVICE, dtype=act_dtype)
    actual = awq_gemm_triton(
        x, qweight, scales, qzeros, 1, output_dtype=act_dtype
    )
    expected = x.to(torch.float64) @ _oracle_weight(
        codes, zeros, scales, group_size
    )
    assert actual.dtype == act_dtype
    _assert_within_ulp(actual, expected)


@pytest.mark.parametrize(
    ("act_dtype", "scale_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
    ids=["fp16-fp16", "bf16-fp16", "fp16-bf16", "bf16-fp32"],
)
def test_awq_triton_multichunk_dense_matches_oracle(act_dtype, scale_dtype):
    """A layer above the 32 MiB dense tile budget accumulates every chunk."""

    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    in_features, out_features, group_size = 8192, 4096, 128
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scale_dtype=scale_dtype,
        device=_DEVICE,
        seed=53,
    )
    bias = torch.randn(
        out_features,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(7),
    ).to(device=_DEVICE, dtype=scale_dtype)
    module = AwqGEMMTritonLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=torch.float16,
        register_buffers=True,
        schedule=AwqTritonPlan("dense"),
    ).to(_DEVICE).eval()
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales = scales.clone()
    module.bias = bias.clone()
    module.post_init()

    x = torch.randn(33, in_features, device=_DEVICE, dtype=act_dtype)
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize(_DEVICE)

    # Decode only the first rows needed by the oracle so the reference does not
    # allocate the full 128 MiB weight alongside the tiled implementation.
    rows = 33
    expected = torch.zeros((rows, out_features), dtype=torch.float64, device=_DEVICE)
    for start in range(0, in_features, 1024):
        stop = min(start + 1024, in_features)
        groups = slice(start // group_size, stop // group_size)
        weight = _oracle_weight(
            codes[start:stop], zeros[groups], scales[groups], group_size
        )
        expected += x[:, start:stop].to(torch.float64) @ weight
    expected += bias.to(torch.float64)

    assert actual.dtype == act_dtype
    _assert_within_ulp(actual, expected)


@pytest.mark.parametrize("act_dtype,scale_dtype", [
    (torch.float16, torch.bfloat16),
    (torch.bfloat16, torch.float16),
    (torch.bfloat16, torch.float32),
])
def test_awq_triton_wide_input_gradient(act_dtype, scale_dtype):
    k, n, group = 64, 24, 32
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=k, out_features=n, group_size=group,
        scale_dtype=scale_dtype, device=_DEVICE,
    )
    bias = torch.zeros(n, device=_DEVICE, dtype=torch.float32)
    module = _module(
        in_features=k, out_features=n, group_size=group, qweight=qweight,
        qzeros=qzeros, scales=scales, bias=bias,
    )
    module.bias.requires_grad_(True)
    x = torch.ones(2, 3, k, device=_DEVICE, dtype=act_dtype, requires_grad=True)
    grad = torch.arange(n, device=_DEVICE, dtype=act_dtype).expand(2, 3, n)
    module(x).backward(grad)

    weight = _oracle_weight(codes, zeros, scales, group)
    expected = grad.double() @ weight.T
    torch.testing.assert_close(x.grad, expected.to(act_dtype), rtol=0, atol=0)
    torch.testing.assert_close(module.bias.grad, grad.float().sum((0, 1)), rtol=0, atol=0)


@pytest.mark.parametrize("path", ["fused", "dense"])
def test_awq_triton_bf16_range_before_scale_and_bias(path):
    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    k, n, group = 64, 24, 32
    codes = torch.zeros(k, n, dtype=torch.int32, device=_DEVICE)
    codes[0, :8] = 15
    codes[0, 8:16] = 8
    codes[1, 16:] = 1
    zeros = torch.zeros(k // group, n, dtype=torch.int32, device=_DEVICE)
    scales = torch.ones_like(zeros, dtype=torch.float16)
    scales[:, :8] = 2**-10
    scales[:, 8:16] = 0.25
    bias = torch.zeros(n, dtype=torch.float32, device=_DEVICE)
    bias[8:16] = -(2.0**127)
    module = _module(
        in_features=k, out_features=n, group_size=group,
        qweight=_pack_codes(codes), qzeros=_pack_codes(zeros), scales=scales, bias=bias,
    )
    module.awq_triton_schedule = AwqTritonPlan(path, split_k_iters=1)
    x = torch.zeros(2, k, device=_DEVICE, dtype=torch.bfloat16)
    x[0, 0] = 2.0**127
    x[0, 1] = 1
    x[1, :2] = 2
    expected = x.double() @ _oracle_weight(codes, zeros, scales, group) + bias.double()
    torch.testing.assert_close(module(x), expected.bfloat16(), rtol=0, atol=0)


def test_awq_triton_dense_bf16_preserves_fp16_scale_bits():
    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    k, n, group = 64, 24, 32
    codes = torch.ones(k, n, dtype=torch.int32, device=_DEVICE)
    zeros = torch.zeros(k // group, n, dtype=torch.int32, device=_DEVICE)
    scales = torch.ones_like(zeros, dtype=torch.float16)
    scales[0] = 1 + 2**-10
    module = _module(
        in_features=k, out_features=n, group_size=group,
        qweight=_pack_codes(codes), qzeros=_pack_codes(zeros), scales=scales,
    )
    module.awq_triton_schedule = AwqTritonPlan("dense")
    x = torch.zeros(1, k, device=_DEVICE, dtype=torch.bfloat16)
    x[0, 0], x[0, group] = 1, -1
    expected = x.double() @ _oracle_weight(codes, zeros, scales, group)
    torch.testing.assert_close(module(x), expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("path", ["fused", "dense"])
def test_awq_triton_bf16_graph_replay_rechecks_range(path):
    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    k, n, group = 64, 24, 32
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=k, out_features=n, group_size=group,
        scale_dtype=torch.float32, device=_DEVICE, uniform_codes=(8, 0),
        scale_range=(0.25, 0.25),
    )
    module = _module(
        in_features=k, out_features=n, group_size=group, qweight=qweight,
        qzeros=qzeros, scales=scales,
    )
    module.awq_triton_schedule = AwqTritonPlan(path, split_k_iters=1)
    x = torch.zeros(2, k, device=_DEVICE, dtype=torch.bfloat16)
    x[0, 0] = 1
    weight = _oracle_weight(codes, zeros, scales, group)
    with torch.inference_mode():
        torch.testing.assert_close(module(x), (x.double() @ weight).bfloat16(), rtol=0, atol=0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)

        # The same graph must switch to the wide arithmetic when its static
        # input buffer receives an extreme value after the initial capture.
        x[0, 0] = 2.0**125
        graph.replay()
        torch.testing.assert_close(captured, (x.double() @ weight).bfloat16(), rtol=0, atol=0)
        x[0, 0] = 2
        graph.replay()
        torch.testing.assert_close(captured, (x.double() @ weight).bfloat16(), rtol=0, atol=0)


def test_awq_triton_dense_single_group_respects_tile_budget(monkeypatch):
    from gptqmodel.nn_modules.qlinear import gemm_awq_triton
    from gptqmodel.quantization.awq.modules.triton import gemm
    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    k, n = 96, 24
    codes, zeros, scales, qweight, qzeros = _fixture(
        in_features=k, out_features=n, group_size=k,
        scale_dtype=torch.float16, device=_DEVICE,
    )
    module = _module(
        in_features=k, out_features=n, group_size=-1, qweight=qweight,
        qzeros=qzeros, scales=scales,
    )
    module.awq_triton_schedule = AwqTritonPlan("dense")
    budget_rows = 40
    budget = budget_rows * n * torch.float32.itemsize
    monkeypatch.setattr(gemm_awq_triton, "_AWQ_DENSE_TILE_BYTES", budget)
    original_decode = gemm.awq_dequantize_triton
    decoded_rows = []

    def track_decode(*args, **kwargs):
        weight = original_decode(*args, **kwargs)
        decoded_rows.append(weight.shape[0])
        assert weight.nbytes <= budget
        return weight

    monkeypatch.setattr(gemm, "awq_dequantize_triton", track_decode)
    x = torch.ones(1, k, device=_DEVICE, dtype=torch.bfloat16)
    expected = x.double() @ _oracle_weight(codes, zeros, scales, k)
    torch.testing.assert_close(module(x), expected.bfloat16(), rtol=0, atol=0)
    assert decoded_rows == [40, 40, 16]


@pytest.mark.parametrize("path", ["fused", "dense"])
def test_awq_triton_fp32_scale_decode_overflow(path):
    from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan

    k, n, group = 64, 24, 32
    codes = torch.full((k, n), 8, dtype=torch.int32, device=_DEVICE)
    zeros = torch.zeros(k // group, n, dtype=torch.int32, device=_DEVICE)
    scales = torch.ones_like(zeros, dtype=torch.float32)
    scales[0, :8] = 2.0**127
    module = _module(
        in_features=k, out_features=n, group_size=group,
        qweight=_pack_codes(codes), qzeros=_pack_codes(zeros), scales=scales,
    )
    module.awq_triton_schedule = AwqTritonPlan(path, split_k_iters=1)
    x = torch.zeros(3, k, device=_DEVICE, dtype=torch.bfloat16)
    x[0, 0] = 2.0**-12
    x[2, 0] = 2.0**-133
    expected = x.double() @ _oracle_weight(codes, zeros, scales, group)
    torch.testing.assert_close(module(x), expected.bfloat16(), rtol=0, atol=0)


def test_awq_triton_bf16_empty_bias_gradient_and_width():
    k, n, group = 64, 24, 32
    _, _, scales, qweight, qzeros = _fixture(
        in_features=k, out_features=n, group_size=group,
        scale_dtype=torch.bfloat16, device=_DEVICE,
    )
    module = _module(
        in_features=k, out_features=n, group_size=group,
        qweight=qweight, qzeros=qzeros, scales=scales, bias=scales[0],
    )
    module.bias.requires_grad_(True)
    empty = torch.empty(2, 0, k, device=_DEVICE, dtype=torch.bfloat16)
    output = module(empty)
    assert output.shape == (2, 0, n) and output.dtype == empty.dtype
    output.sum().backward()
    torch.testing.assert_close(module.bias.grad, torch.zeros_like(module.bias), rtol=0, atol=0)

    with pytest.raises(ValueError, match="qweight.shape"):
        module(empty[..., :-1])
