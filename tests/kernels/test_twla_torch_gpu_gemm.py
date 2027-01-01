# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The portable TWLA kernel must fuse ternary decode and GEMM on the GPU.

Before the fused path, ``TwlaTorchLinear.forward`` decoded one input group at a
time and ran a separate matmul per group. A 4096x4096 projection with
``group_size=128`` therefore launched 32 GEMMs and 32 output updates per
forward. These tests drive the real module forward on the target device and
compare it with an independent Torch oracle; they also pin the packed storage
and the portable fallback.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.twla as twla_module
from gptqmodel.nn_modules.qlinear import twla_cuda
from gptqmodel.quantization.twla import pack_trits, unpack_trits
from gptqmodel.utils.arch import tuning_family


pytestmark = pytest.mark.cuda

TwlaTorchLinear = twla_module.TwlaTorchLinear


def _require_fused_family(*, require_triton: bool = True) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")
    family = tuning_family(torch.device("cuda"))
    if family not in twla_module.TWLA_FUSED_FAMILIES:
        pytest.skip(f"the fused TWLA GEMM is not enabled on the {family!r} family")
    if require_triton and twla_module._twla_gpu_gemm() is None:
        pytest.skip("the fused TWLA GEMM requires Triton")


def _build(
    in_features: int,
    out_features: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    bias: bool = False,
    seed: int = 20261207,
) -> TwlaTorchLinear:
    torch.manual_seed(seed)
    kernel = TwlaTorchLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        group_size=group_size,
        sym=False,
        desc_act=False,
        dtype=dtype,
        bias_dtype=dtype,
        register_buffers=False,
    )
    kernel = kernel.to("cuda")
    kernel._allocate_buffers(bias=bias, device=torch.device("cuda"))

    with torch.no_grad():
        trits = torch.randint(
            -1, 2, (out_features, in_features), device="cuda", dtype=torch.int8
        )
        groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
        kernel.qweight.copy_(pack_trits(trits))
        kernel.scales.copy_(
            (torch.randn(groups, out_features, device="cuda") * 0.05).to(torch.float16)
        )
        kernel.shifts.copy_(
            (torch.randn(groups, out_features, device="cuda") * 0.01).to(torch.float16)
        )
        if group_size == -1:
            kernel.g_idx.zero_()
        else:
            kernel.g_idx.copy_(
                (torch.arange(in_features, device="cuda", dtype=torch.int32) // group_size)
                .to(torch.int32)
            )
        kernel.twla_enabled.zero_()
        kernel.act_bits.fill_(16)
        kernel.act_clip.fill_(1.0)
        if bias:
            kernel.bias.copy_(
                (torch.randn(out_features, device="cuda") * 0.02).to(dtype)
            )
    kernel.post_init()
    return kernel.eval()


def _oracle(kernel: TwlaTorchLinear, x: torch.Tensor) -> torch.Tensor:
    """Independent Torch forward built only from the packed checkpoint tensors."""

    codes = unpack_trits(kernel.qweight, kernel.in_features).to(torch.float32)
    g_idx = kernel.g_idx.long()
    weight = (
        codes.t() * kernel.scales.float()[g_idx] + kernel.shifts.float()[g_idx]
    )
    flat = x.reshape(-1, kernel.in_features).double()
    out = flat @ weight.double()
    if kernel.bias is not None:
        out = out + kernel.bias.double()
    return out.reshape(*x.shape[:-1], kernel.out_features)


def _assert_close(actual: torch.Tensor, reference: torch.Tensor, dtype: torch.dtype) -> None:
    expected = reference.to(dtype)
    tolerance = 1e-5 if dtype is torch.float32 else 2e-3
    if dtype != torch.float32:
        # A small accumulation difference can change the rounded value at a
        # midpoint. Allow only adjacent values close to that FP64 midpoint.
        adjacent = torch.nextafter(expected, actual) == actual
        midpoint = (actual.double() + expected.double()) * 0.5
        at_midpoint = torch.isclose(reference, midpoint, rtol=1e-6, atol=1e-6)
        actual = torch.where(adjacent & at_midpoint, expected, actual)
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [128, -1, 32])
@pytest.mark.parametrize("rows", [1, 16, 17, 129])
def test_fused_forward_matches_the_torch_oracle(dtype, group_size, rows):
    _require_fused_family()
    kernel = _build(512, 256, group_size, dtype, bias=True)
    x = torch.randn(rows, 512, device="cuda", dtype=dtype)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x)

    assert actual.dtype is dtype
    _assert_close(actual, expected, dtype)


def test_fused_forward_at_the_reported_projection_shape():
    _require_fused_family()
    kernel = _build(4096, 4096, 128, torch.float16)
    x = torch.randn(2, 4096, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x)

    _assert_close(actual, expected, torch.float16)


def test_fused_forward_is_the_selected_kernel(monkeypatch):
    _require_fused_family()
    kernel = _build(512, 256, 128, torch.float16)
    x = torch.randn(2, 512, device="cuda", dtype=torch.float16)
    real = twla_module._twla_gpu_gemm()
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args[0].dtype, tuple(args[0].shape)))
        return real(*args, **kwargs)

    monkeypatch.setattr(twla_module, "_twla_gpu_gemm", lambda: recorded)
    with torch.inference_mode():
        kernel(x)

    assert calls == [(torch.float16, (2, 512))]


def test_fused_forward_keeps_packed_weight_storage():
    _require_fused_family()
    in_features, out_features = 512, 256
    kernel = _build(in_features, out_features, 128, torch.float16)
    x = torch.randn(1, in_features, device="cuda", dtype=torch.float16)
    before = {
        name: tensor.detach().clone() for name, tensor in kernel.named_buffers()
    }

    with torch.inference_mode():
        kernel(x)

    after = dict(kernel.named_buffers())
    assert set(after) == set(before)
    assert torch.equal(after["qweight"], before["qweight"])
    assert after["qweight"].dtype is torch.int32
    assert after["qweight"].shape == (in_features // 16, out_features)
    assert after["scales"].shape == (in_features // 128, out_features)
    assert "weight" not in kernel._buffers
    for name, tensor in after.items():
        assert not (
            tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and tensor.numel() >= in_features * out_features
        ), f"{name} retains an expanded weight plane"


def test_portable_torch_path_remains_the_control(monkeypatch):
    _require_fused_family(require_triton=False)
    kernel = _build(512, 256, 128, torch.float16)
    x = torch.randn(5, 512, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(twla_module, "_twla_gpu_gemm", lambda: None)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x)

    _assert_close(actual, expected, torch.float16)


def test_fused_forward_keeps_a_wide_bias_once():
    _require_fused_family()
    kernel = _build(512, 256, 128, torch.bfloat16, bias=True)
    with torch.no_grad():
        kernel.scales.zero_()
        kernel.shifts.zero_()
        kernel.bias.fill_(65536.0)
    x = torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        actual = kernel(x)
    assert torch.isfinite(actual).all()
    assert actual[0, 0].item() == 65536.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_forward_preserves_small_term_beside_large_zero_weight(dtype):
    _require_fused_family()
    kernel = _build(128, 2, 128, dtype)
    with torch.no_grad():
        trits = torch.ones(2, 128, device="cuda", dtype=torch.int8)
        trits[0, 0] = -1
        kernel.qweight.copy_(pack_trits(trits))
        kernel.scales.fill_(0.5)
        kernel.shifts.fill_(0.5)
    x = torch.zeros(1, 128, device="cuda", dtype=dtype)
    x[0, 0] = torch.finfo(dtype).max
    x[0, 1] = 2**-10
    assert kernel._can_use_fused(x)

    with torch.inference_mode():
        actual = kernel(x)

    expected = torch.tensor([[2**-10, torch.finfo(dtype).max]], device=x.device, dtype=dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_forward_applies_bias_before_rounding_extreme_product(dtype):
    _require_fused_family()
    kernel = _build(128, 1, 128, dtype, bias=True)
    x = torch.zeros(1, 128, device="cuda", dtype=dtype)
    x[0, 0] = torch.finfo(dtype).max * 0.75
    with torch.no_grad():
        trits = torch.ones(1, 128, device="cuda", dtype=torch.int8)
        kernel.qweight.copy_(pack_trits(trits))
        kernel.scales.fill_(2)
        kernel.shifts.zero_()
        kernel.bias.copy_(-x[0, :1])
    assert kernel._can_use_fused(x)

    with torch.inference_mode():
        actual = kernel(x)

    torch.testing.assert_close(actual, x[:, :1], rtol=0, atol=0)


def test_fused_forward_keeps_wide_and_small_decoded_fp16_weights():
    _require_fused_family()
    kernel = _build(128, 2, 128, torch.float16, bias=True)
    x = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    x[0, 0] = 0.5
    with torch.no_grad():
        trits = torch.ones(2, 128, device="cuda", dtype=torch.int8)
        kernel.qweight.copy_(pack_trits(trits))
        kernel.scales[0, 0] = kernel.shifts[0, 0] = torch.finfo(torch.float16).max
        kernel.scales[0, 1] = 1.0
        kernel.shifts[0, 1] = 2**-12
        kernel.bias[0] = 0.0
        kernel.bias[1] = -0.5
    assert kernel._can_use_fused(x)

    with torch.inference_mode():
        actual = kernel(x)

    expected = torch.tensor([[65504.0, 2**-13]], device=x.device, dtype=x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fused_forward_reads_strided_bias():
    _require_fused_family()
    kernel = _build(128, 3, 128, torch.float16, bias=True)
    with torch.no_grad():
        kernel.bias = torch.arange(6, device="cuda", dtype=torch.float16)[::2]
    x = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    assert kernel._can_use_fused(x)

    with torch.inference_mode():
        actual = kernel(x)

    torch.testing.assert_close(actual, kernel.bias.unsqueeze(0), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size", "rows"),
    [
        (80, 192, 96, 33),
        (48, 192, 48, 9),
    ],
)
def test_fused_forward_handles_partial_k_and_column_tiles(
    in_features, out_features, group_size, rows
):
    _require_fused_family()
    kernel = _build(in_features, out_features, group_size, torch.float16)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x)

    _assert_close(actual, expected, torch.float16)


@pytest.fixture
def triton_gemm_module():
    return pytest.importorskip("gptqmodel.nn_modules.qlinear.twla_gemm_triton")


def test_block_k_never_spans_two_groups(triton_gemm_module):
    for group_size in (-1, 16, 32, 48, 96, 128, 160, 256):
        block_k = triton_gemm_module.twla_gemm_block_k(group_size, 4096)
        assert block_k % 16 == 0
        if group_size > 0:
            assert group_size % block_k == 0


def test_launcher_rejects_unsupported_inputs(triton_gemm_module):
    twla_gemm = triton_gemm_module.twla_gemm
    qweight = torch.zeros((32, 8), dtype=torch.int32)
    scales = torch.zeros((1, 8), dtype=torch.float16)
    shifts = torch.zeros((1, 8), dtype=torch.float16)
    with pytest.raises(ValueError, match="two-dimensional activation"):
        twla_gemm(torch.zeros(512), qweight, scales, shifts, -1)
    with pytest.raises(ValueError, match="CUDA or ROCm"):
        twla_gemm(torch.zeros((1, 512)), qweight, scales, shifts, -1)
    if not torch.cuda.is_available():
        return
    with pytest.raises(ValueError, match="divisible by 16"):
        twla_gemm(torch.zeros((1, 24), device="cuda"), qweight, scales, shifts, -1)


@pytest.mark.parametrize(("rows", "columns"), [(0, 3), (2, 0)])
def test_launcher_returns_empty_output(triton_gemm_module, monkeypatch, rows, columns):
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")

    monkeypatch.setattr(triton_gemm_module, "_twla_ternary_gemm_kernel", None)
    x = torch.empty((rows, 16), device="cuda", dtype=torch.float16)
    qweight = torch.empty((1, columns), device=x.device, dtype=torch.int32)
    scales = shifts = torch.empty((1, columns), device=x.device, dtype=torch.float16)
    actual = triton_gemm_module.twla_gemm(x, qweight, scales, shifts, -1)
    assert actual.shape == (rows, columns)
    assert actual.device == x.device
    assert actual.dtype == x.dtype


def test_fused_fp16_repairs_rotated_activation_that_rounds_to_zero():
    _require_fused_family()
    k, n = 128, 2
    module = _build(k, n, -1, torch.float16)
    device = module.qweight.device
    left = torch.eye(module.dim_l, device=device)
    right = torch.eye(module.dim_r, device=device)
    right[0, 1], right[1, 0] = -2.0**-12, 2.0**-12
    # The diagonal of this small rotation rounds to 1 in checkpoint storage.
    chosen = torch.arange(module.dim_l, device=device) * module.dim_r + 1
    trits = torch.zeros((n, k), device=device, dtype=torch.int8)
    trits[0, chosen], trits[1, chosen] = 1, -1
    with torch.no_grad():
        module.qweight.copy_(pack_trits(trits))
        module.scales.fill_(65504)
        module.shifts.zero_()
        module.twla_l.copy_(left)
        module.twla_r.copy_(right)
        module.twla_enabled.fill_(1)
        module.post_init()
    x = torch.zeros((2, k), device=device, dtype=torch.float16)
    x[0, chosen - 1] = 2.0**-14
    x[1, chosen - 1] = 2.0**-10
    rotation = torch.kron(module.twla_l.double().T.contiguous(), module.twla_r.double())
    coefficients = x.double() @ rotation
    assert coefficients[0, chosen[0]].item() == -2.0**-26
    expected = (coefficients @ (trits.double() * 65504.0).T).to(x.dtype)
    assert module._can_use_fused(x.float())
    with torch.inference_mode():
        actual = module(x)
        assert actual.dtype == x.dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if torch.version.hip is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = module(x)
            x.copy_(x.flip(0))
            graph.replay()
            torch.testing.assert_close(actual, expected.flip(0), rtol=0, atol=0)


def _narrow_reference(x):
    narrowed = x.to(torch.float16)
    outside_range = torch.isinf(narrowed) | (x.ne(0) & narrowed.eq(0))
    return narrowed, outside_range.any(dim=1)


def _wide_activation_rows(columns):
    x = torch.randn((4, columns), device="cuda", dtype=torch.float32)
    x[1, 0] = 1e6
    x[2, columns // 2] = 2.0**-25
    x[3, columns - 1] = 1e6
    return x


@pytest.mark.parametrize("layout", ["aligned", "offset", "strided", "transposed"])
@pytest.mark.parametrize("negative", [False, True])
def test_narrow_rotated_activations_current_stream_and_capture(layout, negative):
    if not torch.cuda.is_available() or torch.version.hip or twla_cuda.driver is None:
        pytest.skip("requires native CUDA narrowing")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = _wide_activation_rows(8192)
        if layout == "offset":
            x = torch.nn.functional.pad(x, (1, 3))[:, 1:-3]
        elif layout == "strided":
            x = x[:, ::2]
        elif layout == "transposed":
            x = x.t().contiguous().t()
        x[0, :4] = torch.tensor([-0.0, 65504., -65504., 2.0**-24], device=x.device)
        if negative:
            x = torch._neg_view(x)
        before = twla_cuda._kernel.cache_info()
        actual = twla_cuda.narrow_rotated_activations(x)
        after = twla_cuda._kernel.cache_info()
        assert after.hits + after.misses == before.hits + before.misses + 1
        torch.testing.assert_close(actual, _narrow_reference(x), rtol=0, atol=0)
        assert torch.signbit(actual[0][0, 0]) == torch.signbit(x[0, 0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replay = twla_cuda.narrow_rotated_activations(x)
        x.copy_(x.flip(0))
        graph.replay()
        torch.testing.assert_close(replay, _narrow_reference(x), rtol=0, atol=0)


@pytest.mark.parametrize("columns", [1, 8192, 32768, 65536, 65537])
def test_narrow_rotated_activations_handles_wide_layers(columns):
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")
    x = _wide_activation_rows(columns)
    actual = twla_cuda.narrow_rotated_activations(x)
    torch.testing.assert_close(actual, _narrow_reference(x), rtol=0, atol=0)


@pytest.mark.parametrize("in_features", [32768, 65536])
def test_wide_fp16_rotation_matches_the_torch_oracle(
    triton_gemm_module, in_features
):
    _require_fused_family()
    out_features = 4
    x = torch.randn((3, in_features), device="cuda", dtype=torch.float32)
    x[1, in_features // 2] = 2.0**-25
    x[2, in_features - 1] = 1e6
    qweight = torch.zeros(
        (in_features // 16, out_features), dtype=torch.int32, device="cuda"
    )
    scales = torch.zeros((1, out_features), dtype=torch.float16, device="cuda")
    shifts = torch.zeros((1, out_features), dtype=torch.float16, device="cuda")
    shifts[0, 0] = 1e-5

    actual = triton_gemm_module.twla_gemm(
        x, qweight, scales, shifts, -1, fp16_rotation=True
    )
    narrowed, wide = _narrow_reference(x)
    weight = shifts.float()[0]
    effective = torch.where(wide[:, None], x, narrowed.float())
    expected = (
        effective.double() @ weight.double().expand(in_features, out_features)
    ).to(torch.float16)

    assert wide.tolist() == [False, True, True]
    assert actual.dtype is torch.float16
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
