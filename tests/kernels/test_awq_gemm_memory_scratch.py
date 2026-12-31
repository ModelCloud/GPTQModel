# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak transient memory bounds for the legacy native AWQ GEMM path.

``AwqGemmFn`` reconstructs the full weight for large-M forwards and for the
input-gradient backward, and ``AwqGEMMLinear`` reconstructs an FP32 weight for
checkpoints whose scales are wider than the activation dtype. The pre-change
code held every reconstructed weight, FP32 product, second FP32 bias product
and cast output simultaneously. These tests bound the peak and check every
path against an independent packed-code FP64 oracle.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.gemm_awq as gemm_awq
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns
from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.awq import awq_runtime_available
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024
GROUP_SIZE = 128

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not requires_nvidia_cuda(),
        reason="AwqGEMMLinear requires an NVIDIA CUDA device",
    ),
]


def _require_runtime():
    if not awq_runtime_available():
        pytest.skip("native AWQ CUDA extension is unavailable")


def _ada_only_reason() -> str | None:
    if not requires_nvidia_cuda():
        return "NVIDIA CUDA device required"
    family = tuning_family(torch.device("cuda", torch.cuda.current_device()))
    if family != "ada":
        return (
            "Output-column forward tiling is enabled on Ada (SM 8.9) only; "
            f"got tuning family {family!r}"
        )
    return None


_ADA_ONLY = pytest.mark.skipif(_ada_only_reason() is not None, reason=_ada_only_reason() or "")


@torch.inference_mode()
def _optimized_forward(module, x, monkeypatch):
    """Measure the split path and check native dispatch on fallback devices."""
    if tuning_family(x.device) in ("ada", "blackwell"):
        return _peak_mib(lambda: module(x)), module(x)

    # Only the performance policy disables these portable PyTorch splits.
    # Keep the measured path and the output checked by the FP64 oracle identical.
    with monkeypatch.context() as patch:
        patch.setattr(gemm_awq, "tuning_family", lambda device: "blackwell")
        peak = _peak_mib(lambda: module(x))
        out = module(x)
    step = max(1, x.shape[0] // 64)
    native = module(x)[::step].cpu()
    assert _relative_error(native, out[::step]) <= _activation_tolerance(x.dtype)
    return peak, out


def _packed_buffers(
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    activation_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    has_bias: bool = True,
    seed: int = 0,
):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // group_size if group_size > 0 else 1
    codes = torch.randint(
        0, 16, (in_features, out_features), generator=generator, dtype=torch.int32
    )
    zeros = torch.randint(
        0, 16, (groups, out_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand((groups, out_features), generator=generator, dtype=torch.float32)
        * 0.5
        + 0.5
    ).to(scale_dtype)
    qweight = pack_awq_columns(codes, 4, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, 4, order=AWQ_ORDER)

    module = AwqGEMMLinear(
        bits=4,
        group_size=group_size,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=has_bias,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight.cuda())
    module.qzeros.copy_(qzeros.cuda())
    module.scales = scales.cuda()
    bias = None
    if has_bias:
        bias = torch.randn(
            out_features, generator=generator, dtype=bias_dtype
        ).cuda()
        module.bias = bias
    return module, codes, zeros, scales, bias


def _oracle_weight(codes, zeros, scales, group_size):
    in_features = codes.shape[0]
    group = in_features if group_size <= 0 else group_size
    group_index = torch.arange(in_features) // group
    return (
        (codes.double() - zeros.double()[group_index])
        * scales.cpu().double()[group_index]
    )


def _forward_oracle(x, codes, zeros, scales, bias, group_size):
    weight = _oracle_weight(codes, zeros, scales, group_size)
    result = x.detach().cpu().double() @ weight
    if bias is not None:
        result = result + bias.detach().cpu().double()
    return result


def _relative_error(actual, reference):
    actual64 = actual.detach().cpu().double()
    reference64 = reference.detach().cpu().double()
    return ((actual64 - reference64).norm() / reference64.norm()).item()


def _sampled_oracle_error(out, x, codes, zeros, scales, bias, group_size, *, sample_rows=64):
    """Relative error against the FP64 oracle on spread-out output rows."""

    rows = out.shape[0]
    if rows == 0:
        return 0.0
    indices = torch.linspace(0, rows - 1, steps=min(rows, sample_rows)).long().unique()
    reference = _forward_oracle(x[indices], codes, zeros, scales, bias, group_size)
    return _relative_error(out[indices], reference)


def _activation_tolerance(dtype):
    # BF16 rounds its output with roughly half an ULP (~3.9e-3 relative), so
    # compare the unrounded FP64 reference with a dtype-aware tolerance.
    return 1e-3 if dtype == torch.float16 else 4e-3


def _peak_mib(fn, *, warmups=3):
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB


def _backward_peak_mib(module, x, grad_output, *, warmups=2):
    """Peak transient allocation during backward only.

    The forward graph and its output are live before the baseline snapshot so
    the measurement attributes weight reconstruction and gradient scratch to
    the backward pass instead of the forward pass. Gradients from the warmup
    are cleared before the snapshot so their storage cannot inflate the
    baseline and hide backward allocations.
    """

    for _ in range(warmups):
        x.grad = None
        module.zero_grad(set_to_none=True)
        module(x).backward(grad_output)
    x.grad = None
    module.zero_grad(set_to_none=True)
    out = module(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out.backward(grad_output)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB


@_ADA_ONLY
@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "has_bias", "limit_mib"),
    [
        # Pre-tile peaks: 72, 104, 180, 72 MiB. Output-column weight tiles
        # and bounded row chunks keep each call under these limits. The last
        # case has no bias and 2048 rows; the 4096-row no-bias shape keeps the
        # legacy full-weight path because it measured faster.
        (2048, 4096, 4096, True, 56.0),
        (4096, 4096, 4096, True, 80.0),
        (2048, 4096, 11008, True, 96.0),
        (2048, 4096, 4096, False, 56.0),
    ],
)
def test_large_m_forward_bounds_fp32_epilogue_scratch(
    rows, in_features, out_features, has_bias, limit_mib
):
    _require_runtime()
    dtype = torch.float16
    module, codes, zeros, scales, bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=dtype,
        scale_dtype=dtype,
        bias_dtype=dtype,
        has_bias=has_bias,
        seed=rows + out_features,
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=dtype)

    peak_mib = _peak_mib(lambda: module(x))
    assert peak_mib <= limit_mib, (
        f"forward peaked at {peak_mib:.2f} MiB; budget is {limit_mib:.0f} MiB"
    )

    with torch.inference_mode():
        out = module(x)
    assert out.shape == (rows, out_features)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    reference = _forward_oracle(x, codes, zeros, scales, bias, GROUP_SIZE)
    assert _relative_error(out, reference) <= _activation_tolerance(dtype)


@_ADA_ONLY
def test_large_m_bfloat16_forward_bounds_fp32_epilogue_scratch():
    _require_runtime()
    dtype = torch.bfloat16
    rows, in_features, out_features = 2048, 4096, 4096
    module, codes, zeros, scales, bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=dtype,
        scale_dtype=dtype,
        bias_dtype=dtype,
        seed=11,
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=dtype)
    peak_mib = _peak_mib(lambda: module(x))
    # The tiled FP16/BF16 weight panel bounds the BF16 prefill as well.
    assert peak_mib <= 56.0, f"BF16 forward peaked at {peak_mib:.2f} MiB"
    with torch.inference_mode():
        out = module(x)
    assert out.dtype == dtype and torch.isfinite(out).all()
    reference = _forward_oracle(x, codes, zeros, scales, bias, GROUP_SIZE)
    assert _relative_error(out, reference) <= _activation_tolerance(dtype)


@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "limit_mib"),
    [
        # Pre-tile peaks: 252, 120 and 147 MiB. The 2048x4096 shape keeps the
        # legacy row-chunked wide path (120 MiB); the larger shapes tile.
        # Limits include the 24 MiB cuBLAS workspace overhead measured on
        # Blackwell (RTX 5090) while still rejecting the pre-tile peaks.
        (2048, 4096, 11008, 160.0),
        (2048, 4096, 4096, 150.0),
        (4096, 4096, 4096, 146.0),
    ],
)
def test_wide_scale_forward_chunks_fp32_epilogue(
    rows, in_features, out_features, limit_mib, monkeypatch
):
    _require_runtime()
    dtype = torch.float16
    module, codes, zeros, scales, bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=dtype,
        scale_dtype=torch.float32,
        bias_dtype=torch.float32,
        seed=31 + out_features,
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=dtype)
    peak_mib, out = _optimized_forward(module, x, monkeypatch)
    assert peak_mib <= limit_mib, (
        f"wide-scale forward peaked at {peak_mib:.2f} MiB; "
        f"budget is {limit_mib:.0f} MiB"
    )
    assert out.shape == (rows, out_features)
    assert out.dtype == dtype and torch.isfinite(out).all()
    reference = _forward_oracle(x, codes, zeros, scales, bias, GROUP_SIZE)
    assert _relative_error(out, reference) <= _activation_tolerance(dtype)


@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "limit_mib"),
    [
        # Old backward-only peaks: 137 and 200 MiB; full weights exceed 64 MiB
        # and each half-tile stays at least as wide as the output dimension.
        # Limits include the 24 MiB cuBLAS workspace overhead measured on
        # Blackwell (RTX 5090).
        (2048, 11008, 4096, 125.0),
        (2048, 16384, 4096, 168.0),
    ],
)
def test_backward_bounds_reconstructed_weight_scratch(
    rows, in_features, out_features, limit_mib
):
    _require_runtime()
    dtype = torch.float16
    module, codes, zeros, scales, _bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=dtype,
        scale_dtype=dtype,
        bias_dtype=dtype,
        seed=51 + out_features,
    )
    x = torch.randn(
        (rows, in_features), device="cuda", dtype=dtype, requires_grad=True
    )
    grad_output = torch.randn((rows, out_features), device="cuda", dtype=dtype)

    peak_mib = _backward_peak_mib(module, x, grad_output)
    assert peak_mib <= limit_mib, (
        f"backward peaked at {peak_mib:.2f} MiB; budget is {limit_mib:.0f} MiB"
    )

    weight = _oracle_weight(codes, zeros, scales, GROUP_SIZE)
    expected = grad_output.detach().cpu().double() @ weight.t()
    assert _relative_error(x.grad, expected) <= _activation_tolerance(dtype)


@pytest.mark.parametrize("rows", [0, 1, 1025])
def test_backward_empty_and_small_shapes_match_oracle(rows):
    _require_runtime()
    in_features, out_features, group_size = 512, 1024, 64
    dtype = torch.float16
    module, codes, zeros, scales, _bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=dtype,
        scale_dtype=dtype,
        bias_dtype=dtype,
        seed=61,
    )
    x = torch.randn(
        (rows, in_features), device="cuda", dtype=dtype, requires_grad=True
    )
    grad_output = torch.randn((rows, out_features), device="cuda", dtype=dtype)
    module(x).backward(grad_output)
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert x.grad.dtype == dtype
    if rows == 0:
        assert x.grad.numel() == 0
        return
    weight = _oracle_weight(codes, zeros, scales, group_size)
    expected = grad_output.detach().cpu().double() @ weight.t()
    assert _relative_error(x.grad, expected) <= _activation_tolerance(dtype)


@pytest.mark.parametrize(
    ("group_size", "in_features", "out_features"),
    [
        (32, 512, 512),
        (64, 512, 512),
        (128, 512, 512),
        (-1, 512, 1024),
    ],
)
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32, torch.float64])
def test_forward_group_sizes_and_bias_dtypes_match_oracle(
    group_size, in_features, out_features, activation_dtype, bias_dtype
):
    _require_runtime()
    rows = 1025  # Above the 640-row full-dequant threshold.
    module, codes, zeros, scales, _bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=activation_dtype,
        scale_dtype=torch.float16,
        bias_dtype=bias_dtype,
        seed=71 + group_size,
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=activation_dtype)
    with torch.inference_mode():
        out = module(x)
    assert out.shape == (rows, out_features)
    assert out.dtype == activation_dtype
    assert torch.isfinite(out).all()
    reference = _forward_oracle(x, codes, zeros, scales, module.bias, group_size)
    assert _relative_error(out, reference) <= _activation_tolerance(
        activation_dtype
    )


@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
def test_forward_empty_and_dispatch_boundaries(activation_dtype):
    _require_runtime()
    in_features, out_features, group_size = 512, 512, 64
    module, codes, zeros, scales, _bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=activation_dtype,
        scale_dtype=activation_dtype,
        bias_dtype=activation_dtype,
        seed=81,
    )
    for rows in (0, 1, 639, 640, 1024, 1025, 2048):
        x = torch.randn((rows, in_features), device="cuda", dtype=activation_dtype)
        with torch.inference_mode():
            out = module(x)
        assert out.shape == (rows, out_features)
        assert out.dtype == activation_dtype
        if rows == 0:
            assert out.numel() == 0
            continue
        assert torch.isfinite(out).all()
        reference = _forward_oracle(x, codes, zeros, scales, module.bias, group_size)
        assert _relative_error(out, reference) <= _activation_tolerance(
            activation_dtype
        )


@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
def test_forward_non_contiguous_and_batched_input_matches_oracle(activation_dtype):
    _require_runtime()
    in_features, out_features, group_size = 512, 512, 64
    module, codes, zeros, scales = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=activation_dtype,
        scale_dtype=activation_dtype,
        bias_dtype=activation_dtype,
        has_bias=False,
        seed=91,
    )[:4]
    base = torch.randn((3, 2048, in_features * 2), device="cuda", dtype=activation_dtype)
    x = base[:, :, ::2]
    assert not x.is_contiguous()
    with torch.inference_mode():
        out = module(x)
    assert out.shape == (3, 2048, out_features)
    assert out.dtype == activation_dtype
    reference = _forward_oracle(x, codes, zeros, scales, None, group_size)
    assert _relative_error(out, reference) <= _activation_tolerance(activation_dtype)


def test_forward_does_not_mutate_or_retain_dense_weight():
    _require_runtime()
    in_features, out_features, group_size = 1024, 1024, 128
    module, _codes, _zeros, _scales, _bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=torch.float16,
        scale_dtype=torch.float16,
        bias_dtype=torch.float16,
        seed=101,
    )
    snapshot = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    x = torch.randn((2048, in_features), device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        out = module(x)
    assert out.shape == (2048, out_features)
    state = module.state_dict()
    assert set(state) == set(snapshot)
    for name, tensor in state.items():
        assert tensor.dtype == snapshot[name].dtype
        assert torch.equal(tensor, snapshot[name])
    # Only the packed buffers and bias may exist; no full dense weight is kept.
    for name, tensor in state.items():
        if name == "bias":
            continue
        assert tensor.shape != (in_features, out_features), (
            f"module retained a dense weight in {name}"
        )


def test_wide_scale_grad_path_matches_oracle():
    _require_runtime()
    in_features, out_features, group_size = 256, 256, 64
    module, codes, zeros, _scales, bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=torch.float16,
        scale_dtype=torch.float32,
        bias_dtype=torch.float32,
        seed=111,
    )
    x = torch.randn(
        (8, in_features), device="cuda", dtype=torch.float16, requires_grad=True
    )
    out = module(x)
    assert out.requires_grad
    out.sum().backward()
    expected = _forward_oracle(
        x.detach(), codes, zeros, module.scales, bias, group_size
    )
    assert _relative_error(out, expected) <= 1e-3
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    ("scale_dtype", "bias_dtype"),
    [
        (torch.float16, torch.float64),
        (torch.float32, torch.float64),
    ],
)
def test_tiled_forward_two_dimensional_bias_matches_oracle(
    scale_dtype, bias_dtype
):
    _require_runtime()
    in_features, out_features, group_size = 512, 512, 64
    rows = 1025
    module, codes, zeros, scales, bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=torch.float16,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
        seed=121,
    )
    module.bias = bias.reshape(1, out_features)
    x = torch.randn((rows, in_features), device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        out = module(x)
    reference = _forward_oracle(
        x, codes, zeros, scales, module.bias, group_size
    )
    assert _relative_error(out, reference) <= _activation_tolerance(
        torch.float16
    )


@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
def test_non_tileable_broadcast_bias_keeps_full_weight_path(scale_dtype):
    _require_runtime()
    in_features, out_features, group_size, rows = 128, 64, 64, 1025
    module, codes, zeros, scales, _bias = _packed_buffers(
        in_features,
        out_features,
        group_size,
        activation_dtype=torch.float16,
        scale_dtype=scale_dtype,
        bias_dtype=scale_dtype,
        seed=131,
    )
    generator = torch.Generator().manual_seed(20261236)
    module.bias = torch.randn(
        (rows, out_features), generator=generator, dtype=scale_dtype
    ).cuda()
    x = torch.randn((rows, in_features), device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        out = module(x)
    reference = _forward_oracle(
        x, codes, zeros, scales, module.bias, group_size
    )
    assert _relative_error(out, reference) <= _activation_tolerance(
        torch.float16
    )


def test_full_weight_chunk_rows_dispatch_boundaries():
    # 4096 output columns give a 2048-row FP32 product budget at 32 MiB.
    budget_rows = gemm_awq._AWQ_GEMM_NATIVE_PRODUCT_CHUNK_BYTES // (4096 * 4)
    assert budget_rows == 2048
    chunk_rows = gemm_awq._awq_full_weight_chunk_rows
    # Short prefills (rows below K), non-Ada/Blackwell families, and shapes
    # at or below two budgets keep the single-GEMM path.
    assert chunk_rows(2048, 4096, 4096, "sm_120", True) == 0
    assert chunk_rows(8192, 4096, 4096, "sm_80", True) == 0
    assert chunk_rows(2 * budget_rows, 4096, 4096, "sm_120", True) == 0
    # With a bias: Ada caps at two chunks, Blackwell at six.
    assert chunk_rows(8192, 4096, 4096, "sm_89", True) == 4096
    assert chunk_rows(8192, 4096, 4096, "sm_120", True) == 2048
    assert chunk_rows(16384, 4096, 4096, "sm_120", True) == 2731
    assert chunk_rows(8192, 4096, 11008, "sm_120", True) == 1366
    assert chunk_rows(4096, 4096, 11008, "sm_120", True) == 683
    # Without a bias, rows must exceed K; Blackwell caps at three chunks and
    # Ada at two.
    assert chunk_rows(4096, 4096, 11008, "sm_120", False) == 0
    assert chunk_rows(4096, 4096, 11008, "sm_89", False) == 0
    assert chunk_rows(8192, 4096, 4096, "sm_120", False) == 2731
    assert chunk_rows(8192, 4096, 11008, "sm_120", False) == 2731
    assert chunk_rows(16384, 4096, 4096, "sm_120", False) == 5462
    assert chunk_rows(8192, 4096, 4096, "sm_89", False) == 4096


@pytest.mark.parametrize(
    ("rows", "out_features", "activation_dtype", "bias_dtype", "has_bias", "limit_mib"),
    [
        # Long-prefill full-weight fallback rows on Ada and Blackwell. Base
        # peaks: 192, 192, 290, 516, 516, 416, 768, 416 and 290 MiB.
        (8192, 4096, torch.float16, torch.float16, True, 175.0),
        (8192, 4096, torch.float16, torch.float16, False, 175.0),
        (4096, 11008, torch.float16, torch.float16, True, 250.0),
        (8192, 11008, torch.float16, torch.float16, True, 360.0),
        (8192, 11008, torch.float16, torch.float16, False, 420.0),
        (4096, 16384, torch.float16, torch.float16, True, 350.0),
        (8192, 16384, torch.float16, torch.float16, True, 520.0),
        (8192, 4096, torch.float16, torch.float64, True, 300.0),
        (4096, 11008, torch.bfloat16, torch.float16, True, 250.0),
    ],
)
def test_full_weight_row_chunks_bound_fp32_product_scratch(
    rows, out_features, activation_dtype, bias_dtype, has_bias, limit_mib, monkeypatch
):
    _require_runtime()
    in_features = 4096
    module, codes, zeros, scales, bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=activation_dtype,
        scale_dtype=activation_dtype,
        bias_dtype=bias_dtype,
        has_bias=has_bias,
        seed=141 + rows + out_features,
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=activation_dtype)

    peak_mib, out = _optimized_forward(module, x, monkeypatch)
    assert peak_mib <= limit_mib, f"full-weight forward peaked at {peak_mib:.2f} MiB; budget is {limit_mib:.0f} MiB"

    assert out.shape == (rows, out_features)
    assert out.dtype == activation_dtype
    assert torch.isfinite(out).all()
    error = _sampled_oracle_error(out, x, codes, zeros, scales, module.bias, GROUP_SIZE)
    assert error <= _activation_tolerance(activation_dtype)


@pytest.mark.parametrize("has_bias", [True, False])
def test_full_weight_row_chunks_cuda_graph_capturable(has_bias):
    _require_runtime()
    in_features, out_features, rows = 1024, 4096, 8192
    module, _codes, _zeros, _scales, _bias = _packed_buffers(
        in_features,
        out_features,
        GROUP_SIZE,
        activation_dtype=torch.float16,
        scale_dtype=torch.float16,
        bias_dtype=torch.float16,
        has_bias=has_bias,
        seed=173 + int(has_bias),
    )
    x = torch.randn((rows, in_features), device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module(x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    static_x = x.clone()
    with torch.cuda.graph(graph):
        static_out = module(static_x)
    new_x = torch.randn_like(x)
    static_x.copy_(new_x)
    graph.replay()
    with torch.inference_mode():
        eager = module(new_x)
    torch.cuda.synchronize()
    assert static_out.dtype == torch.float16
    assert torch.equal(static_out, eager)
