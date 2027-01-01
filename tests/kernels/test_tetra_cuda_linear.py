# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra fused CUDA kernel contract.

The kernel applies the activation rotation and the packed 48-bit decode in the
same launch and never writes the rotated activation or a dense weight to
global memory.  These tests pin its numerical agreement with the portable
Torch decoder, the forward-dtype lock, the absence of a retained dense weight,
and the wide-row fallback to the portable path.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.tetra_cuda import (
    TetraCudaLinear,
    tetra_cuda_forward,
)
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import FORMAT, METHOD, TetraConfig
from gptqmodel.quantization.tetra import Tetra, TetraQuantResult, TetraRotation
from gptqmodel.utils.backend import BACKEND


DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SHAPES = ((24, 32), (48, 16), (120, 64), (125, 64), (576, 64), (384, 64))

requires_gpu = pytest.mark.skipif(
    not TetraCudaLinear.validate_once()[0],
    reason="the fused Tetra kernel requires NVIDIA CUDA and NVRTC",
)


def _quantize(in_features=120, out_features=64, seed=0):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features, bias=True)
    weight = layer.weight.data.float()
    generator = torch.Generator().manual_seed(seed + 1)
    hessian = torch.randn(in_features, in_features, generator=generator)
    hessian = hessian @ hessian.t() / in_features + torch.eye(in_features)
    task = Tetra(layer, TetraConfig(search_effort="fast", percdamp=0.05))
    task.nsamples = 256
    result, loss = task.quantize_weight(weight, hessian)
    return layer, result, loss


def _build_pair(linear, result, dtype):
    common = {
        "bits": 2,
        "in_features": linear.in_features,
        "out_features": linear.out_features,
        "bias": linear.bias is not None,
        "register_buffers": False,
        "dtype": dtype,
    }
    reference = TetraLinear(backend=BACKEND.TETRA_TORCH, **common)
    reference.pack(linear=linear, tetra_result=result)
    fused = TetraCudaLinear(backend=BACKEND.TETRA_CUDA, **common)
    fused.pack(linear=linear, tetra_result=result)
    return reference, fused


def _synthetic_result(in_features, out_features, seed=0):
    torch.manual_seed(seed)
    rotation = TetraRotation(in_features, seed)
    return TetraQuantResult(
        codes=torch.randint(
            0,
            256,
            (out_features, in_features // 24, 6),
            dtype=torch.uint8,
        ),
        row_scales=torch.rand(out_features).float() + 0.5,
        gain_centroids=torch.rand(2).float() + 0.5,
        tail=torch.randn(out_features, in_features % 24).float(),
        rotation_signs=rotation.signs,
        rotation_small=rotation.small,
        rotation_m=rotation.m,
        rotation_k=rotation.k,
    )


@requires_gpu
@pytest.mark.parametrize("in_features,out_features", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_kernel_matches_torch_oracle(in_features, out_features, dtype):
    linear, result, _ = _quantize(in_features, out_features)
    reference, fused = _build_pair(linear, result, dtype)
    reference = reference.to("cuda")
    fused = fused.to("cuda")
    x = torch.randn(5, in_features, device="cuda", dtype=dtype)

    with torch.inference_mode():
        expected = reference(x)
        actual = fused(x)

    assert actual.dtype == dtype
    assert actual.shape == (5, out_features)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    # Acceptance is a per-row relative error of at most 1e-3.
    row_scale = expected.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    row_relative = ((actual.float() - expected.float()).abs() / row_scale).max()
    assert float(row_relative) <= 1e-3


@requires_gpu
@pytest.mark.parametrize("in_features", (24, 40, 56))
def test_fused_chunk_mix_respects_rotation_bounds(in_features):
    linear = nn.Linear(in_features, 65, bias=False)
    reference, fused = _build_pair(linear, _synthetic_result(in_features, linear.out_features), torch.float32)
    reference, fused = reference.to("cuda"), fused.to("cuda")

    # The view is a complete, contiguous rotation matrix. The next elements
    # in its allocation belong to a different tensor and cannot affect it.
    small = fused.rotation_small
    padding = small.new_full((8 - fused.rotation_k,), float("nan"))
    storage = torch.cat((small.flatten(), padding))
    fused.rotation_small = storage[: small.numel()].view_as(small)

    x = torch.randn(3, in_features, device="cuda")
    with torch.inference_mode():
        expected = reference(x)
        actual = fused(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices")
def test_fused_launch_uses_input_device(monkeypatch):
    from gptqmodel.nn_modules.qlinear import tetra_cuda

    with torch.cuda.device(0):
        device = torch.device("cuda", 1)
        linear = nn.Linear(32, 65, bias=True)
        reference, fused = _build_pair(linear, _synthetic_result(32, 65), torch.float32)
        reference, fused = reference.to(device), fused.to(device)
        x = torch.randn(3, linear.in_features, device=device)

        def checked_launch(*args, **kwargs):
            assert torch.cuda.current_device() == device.index
            return tetra_cuda_forward(*args, **kwargs)

        monkeypatch.setattr(tetra_cuda, "tetra_cuda_forward", checked_launch)
        with torch.inference_mode():
            torch.testing.assert_close(fused(x), reference(x), rtol=2e-3, atol=2e-3)
        assert torch.cuda.current_device() == 0


@requires_gpu
def test_fused_zero_block_ignores_wide_gain_and_scale():
    linear = nn.Linear(32, 2, bias=True)
    result = _synthetic_result(32, 2)
    result.codes.zero_()
    result.tail.zero_()
    result.row_scales.fill_(torch.finfo(torch.float32).max)
    result.gain_centroids.fill_(2.0)
    _, fused = _build_pair(linear, result, torch.float32)
    fused = fused.to("cuda")
    x = torch.ones(2, linear.in_features, device="cuda")
    expected = linear.bias.detach().to(x.device).expand(x.shape[0], -1)

    with torch.inference_mode():
        actual = fused(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_gpu
def test_fused_forward_covers_large_batches():
    linear = nn.Linear(32, 65, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(32, 65), torch.float32)
    reference, fused = reference.to("cuda"), fused.to("cuda")
    x = torch.randn(2, 32768, linear.in_features, device="cuda")

    with torch.inference_mode():
        expected = reference(x)
        actual = fused(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
def test_fused_forward_does_not_materialize_rotation_or_dense_weight(monkeypatch):
    linear, result, _ = _quantize(576, 64)
    reference, fused = _build_pair(linear, result, torch.float16)
    reference = reference.to("cuda")
    fused = fused.to("cuda")
    x = torch.randn(3, linear.in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        expected = reference(x)

    def forbidden(*args, **kwargs):
        raise AssertionError("the fused path must not call the Torch rotation/decode helpers")

    monkeypatch.setattr(TetraLinear, "_rotate_activations", forbidden)
    monkeypatch.setattr(TetraLinear, "_decode_weights", forbidden)
    monkeypatch.setattr(TetraLinear, "_decode_rows", forbidden)
    with torch.inference_mode():
        actual = fused(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
def test_fused_forward_keeps_the_forward_dtype_lock():
    linear, result, _ = _quantize(120, 64)
    _, fused = _build_pair(linear, result, torch.float16)
    fused = fused.to("cuda")
    fused(torch.randn(2, linear.in_features, device="cuda", dtype=torch.float16))
    with pytest.raises(Exception):
        fused(torch.randn(2, linear.in_features, device="cuda", dtype=torch.bfloat16))


@requires_gpu
def test_fused_forward_retains_no_dense_weight():
    linear, result, _ = _quantize(120, 64)
    _, fused = _build_pair(linear, result, torch.float16)
    fused = fused.to("cuda")
    fused(torch.randn(2, linear.in_features, device="cuda", dtype=torch.float16))

    allowed = {
        "codes",
        "row_scales",
        "gain_centroids",
        "tail",
        "rotation_signs",
        "rotation_small",
        "bias",
    }
    for name, value in fused.__dict__.items():
        if (
            isinstance(value, torch.Tensor)
            and value.dim() == 2
            and value.shape
            == (
                fused.out_features,
                fused.in_features,
            )
        ):
            pytest.fail(f"TetraCudaLinear retained a dense weight in `{name}`")
    for name, _ in fused.named_buffers():
        assert name.split(".")[0] in allowed
    assert fused.clear_weight_cache() is None


def test_declares_explicit_device_families():
    assert TetraCudaLinear.CONSTRAINTS.devices == (DEVICE.CUDA,)
    assert DEVICE.CPU not in TetraCudaLinear.CONSTRAINTS.devices
    assert TetraCudaLinear.CONSTRAINTS.methods == (METHOD.TETRA,)
    assert TetraCudaLinear.CONSTRAINTS.formats == {FORMAT.TETRA: 0}
    assert TetraCudaLinear.CONSTRAINTS.bits == (2,)


def test_fused_shape_checks_row_and_chunk_mix_tiles():
    from gptqmodel.quantization.tetra_cuda_kernel import tetra_cuda_supported

    assert tetra_cuda_supported(4096)
    assert not tetra_cuda_supported(14336)

    # Both rows pad to 2048. Only the odd width needs a 2048 x 2048 mix.
    assert tetra_cuda_supported(2048)
    assert not tetra_cuda_supported(1025)
    assert tetra_cuda_supported(127)
    assert not tetra_cuda_supported(129)


@pytest.mark.parametrize("in_features", [0, -1])
def test_fused_support_probe_rejects_nonpositive_widths(in_features):
    from gptqmodel.quantization.tetra_cuda_kernel import tetra_cuda_supported

    assert not tetra_cuda_supported(in_features)


@requires_gpu
@pytest.mark.parametrize("in_features", [14336, 129])
def test_oversize_tiles_take_the_portable_fallback(in_features):
    from gptqmodel.quantization.tetra_cuda_kernel import tetra_cuda_supported

    assert not tetra_cuda_supported(in_features)
    linear = nn.Linear(in_features, 32, bias=True)
    result = _synthetic_result(in_features, 32)
    reference, fused = _build_pair(linear, result, torch.float16)
    reference, fused = reference.to("cuda"), fused.to("cuda")
    x = torch.randn(2, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        expected = reference(x)
        actual = fused(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_explicit_backend_resolves_to_the_fused_kernel():
    from gptqmodel.utils import importer

    assert importer.get_kernel_for_backend(BACKEND.TETRA_CUDA, METHOD.TETRA, FORMAT.TETRA) is TetraCudaLinear
    from gptqmodel.utils.backend import normalize_backend

    for old in ("tetra_triton", BACKEND.TRITON):
        with pytest.raises(ValueError, match="tetra_cuda"):
            normalize_backend(old, quant_method=METHOD.TETRA)
    auto_kernels = importer.get_auto_backend_kernel_mapping()
    assert auto_kernels[METHOD.TETRA][FORMAT.TETRA] == {BACKEND.TETRA_TORCH: TetraLinear}


@requires_gpu
def test_fused_tetra_reads_a_strided_bias_loaded_by_assignment():
    linear = nn.Linear(32, 64, bias=True)
    _, layer = _build_pair(linear, _synthetic_result(32, 64), torch.bfloat16)
    layer = layer.cuda().eval()
    bias = torch.arange(128, device="cuda", dtype=torch.float32)[::2]
    state = {**layer.state_dict(), "bias": bias}
    layer.load_state_dict(state, assign=True)
    layer.post_init()
    assert layer.bias.stride() == (2,)
    x = torch.zeros((2, 32), dtype=torch.bfloat16, device="cuda")
    expected = bias.to(x.dtype).expand(2, -1)

    with torch.inference_mode():
        actual = layer(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert layer.bias is bias


@requires_gpu
@pytest.mark.skipif(torch.version.hip is not None, reason="tests NVIDIA prefill tiling")
def test_cuda_prefill_reuses_packed_decode_across_rows(monkeypatch):
    from gptqmodel.quantization import tetra_cuda_kernel

    linear = nn.Linear(1024, 129, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(1024, 129), torch.bfloat16)
    reference, fused = reference.cuda(), fused.cuda()
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16) * 0.125
    launched = []
    kernel = tetra_cuda_kernel._kernel

    def recorded(device, dtype, width, bm, tile, mode):
        launched.append((bm, tile))
        return kernel(device, dtype, width, bm, tile, mode)

    monkeypatch.setattr(tetra_cuda_kernel, "_kernel", recorded)
    with torch.inference_mode():
        for rows in (1, 17):
            expected = reference(x[:rows])
            actual = fused(x[:rows])
            assert actual.dtype == x.dtype
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert [bm for bm, _ in launched] == [1, 4]


@requires_gpu
@pytest.mark.parametrize("width", [1, 1536, 4096, 8192])
def test_native_forward_stream_and_partial_tiles(width):
    with torch.cuda.stream(torch.cuda.Stream()):
        linear = nn.Linear(width, 33, bias=False)
        reference, fused = _build_pair(linear, _synthetic_result(width, 33), torch.float32)
        reference, fused = reference.cuda(), fused.cuda()
        x = torch.randn(17, width * 2, device="cuda")[:, ::2]
        with torch.inference_mode():
            expected = reference(x)
            actual = fused(x)
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
def test_native_forward_rejects_short_checkpoint_buffers():
    linear = nn.Linear(49, 32, bias=True)
    _, fused = _build_pair(linear, _synthetic_result(49, 32), torch.float32)
    fused = fused.cuda()
    fused.codes = fused.codes[:-1]
    with pytest.raises(ValueError, match="Tetra CUDA requires"):
        fused(torch.randn(1, 49, device="cuda"))


def _layout_mode(x):
    from gptqmodel.quantization.tetra_cuda_kernel import _layout

    _, mode, *_ = _layout(x, x.shape[-1])
    return mode


def test_strided_layout_modes():
    from gptqmodel.quantization.tetra_cuda_kernel import (
        _CONTIGUOUS,
        _ROW_STRIDES,
        _STRIDED_ROWS,
    )

    width = 120
    contiguous = torch.randn(64, width)
    assert _layout_mode(contiguous) == _CONTIGUOUS

    row_strided = torch.randn(64, width * 2)[:, ::2]
    assert _layout_mode(row_strided) == _STRIDED_ROWS

    expanded = torch.randn(1, width).expand(64, width)
    assert _layout_mode(expanded) == _STRIDED_ROWS

    transposed = torch.randn(32, 2, width).transpose(0, 1)
    assert _layout_mode(transposed) == _ROW_STRIDES

    # Small non-viewable batches are read in place instead of staging a copy.
    small = torch.randn(2, 2, width).transpose(0, 1)
    assert _layout_mode(small) == _ROW_STRIDES

    # Size-one dimensions drop and contiguous leading runs merge before the
    # effective dimension count is compared with the kernel layout limit.
    rank_six = torch.randn(2, 2, 2, 2, 2, width).permute(1, 0, 2, 3, 4, 5)
    assert _layout_mode(rank_six) == _ROW_STRIDES

    # Eight effective leading dimensions still resolve in the kernel.
    deep = torch.randn(*([2] * 8), width).permute(1, 0, 3, 2, 5, 4, 7, 6, 8)
    assert _layout_mode(deep) == _ROW_STRIDES

    # Seventeen effective leading dimensions exceed the bounded kernel layout
    # and keep the defensive contiguous copy.
    huge = torch.empty(*([2] * 17), 4, dtype=torch.uint8)
    order = []
    for index in range(0, 16, 2):
        order.extend((index + 1, index))
    order.extend((16, 17))
    assert _layout_mode(huge.permute(*order)) == _CONTIGUOUS


def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _layout_input(layout, rows, width, dtype):
    if layout == "row_strided":
        return torch.randn(rows, width * 2, dtype=dtype)[:, ::2]
    if layout == "expanded_rows":
        return torch.randn(1, width, dtype=dtype).expand(rows, width)
    if layout == "transposed_3d":
        return torch.randn(rows // 2, 2, width, dtype=dtype).transpose(0, 1)
    if layout == "transposed_4d":
        return torch.randn(2, 2, rows // 4, width, dtype=dtype).permute(1, 0, 2, 3)
    if layout == "transposed_6d":
        return torch.randn(2, 2, 2, 2, 2, width, dtype=dtype).permute(1, 0, 2, 3, 4, 5)
    if layout == "transposed_8d":
        return torch.randn(*([2] * 8), width, dtype=dtype).permute(1, 0, 3, 2, 5, 4, 7, 6, 8)
    if layout == "deep_rank":
        if rows < 16 or rows % 16:
            raise AssertionError("deep_rank requires a multiple of 16 rows")
        inner = rows // 16
        return torch.randn(2, 2, 2, 2, inner, width, dtype=dtype).permute(1, 0, 3, 2, 4, 5)
    raise AssertionError(layout)


@requires_gpu
@pytest.mark.parametrize(
    "layout,rows",
    (
        ("row_strided", 64),
        ("expanded_rows", 64),
        ("transposed_3d", 16),
        ("transposed_3d", 64),
        ("transposed_4d", 64),
        ("transposed_6d", 32),
        ("transposed_8d", 256),
        ("deep_rank", 16),
        ("deep_rank", 512),
    ),
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_noncontiguous_rows_match_contiguous_oracle(layout, rows, dtype):
    linear = nn.Linear(120, 64, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(120, 64), dtype)
    reference, fused = reference.cuda(), fused.cuda()
    source = _layout_input(layout, rows, 120, dtype).cuda()
    with torch.inference_mode():
        expected = fused(source.contiguous())
        actual = fused(source)
        oracle = reference(source)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


@requires_gpu
@pytest.mark.parametrize("layout", ("row_strided", "transposed_3d"))
def test_strided_forward_does_not_stage_full_activation(layout):
    in_features, out_features, rows = 2048, 2048, 1024
    linear = nn.Linear(in_features, out_features, bias=False)
    _, fused = _build_pair(linear, _synthetic_result(in_features, out_features), torch.float16)
    fused = fused.cuda()
    source = _layout_input(layout, rows, in_features, torch.float16).cuda()
    output_bytes = rows * out_features * 2
    with torch.inference_mode():
        expected = fused(source.contiguous())
        actual = fused(source)
        assert torch.equal(actual, expected)
        peak = _peak_bytes(lambda: fused(source))
    # The pre-fix forward allocated a full activation copy beside the output
    # (2x output bytes here).  The direct kernel reads the strided layout.
    assert peak <= output_bytes + 512 * 1024, f"strided forward peak was {peak / 2**20:.1f} MiB"


@requires_gpu
@pytest.mark.parametrize(
    "layout,rows",
    (
        ("transposed_3d", 16),
        ("deep_rank", 32),
        ("deep_rank", 512),
    ),
)
def test_small_and_deep_layouts_do_not_stage_full_activation(layout, rows):
    in_features, out_features = 2048, 2048
    linear = nn.Linear(in_features, out_features, bias=False)
    _, fused = _build_pair(linear, _synthetic_result(in_features, out_features), torch.float16)
    fused = fused.cuda()
    source = _layout_input(layout, rows, in_features, torch.float16).cuda()
    output_bytes = rows * out_features * 2
    with torch.inference_mode():
        expected = fused(source.contiguous())
        actual = fused(source)
        assert torch.equal(actual, expected)
        peak = _peak_bytes(lambda: fused(source))
    # The base forward staged a full activation copy beside the output.  The
    # direct kernel reads small non-viewable batches and deeper leading layouts
    # in place, so the peak stays near the output alone.
    assert peak <= output_bytes + output_bytes // 2, f"{layout} {rows}-row forward peak was {peak / 2**20:.1f} MiB"


def _cuda_input_width(kind, in_features):
    if kind == "minus_one":
        return in_features - 1
    if kind == "exact":
        return in_features
    if kind == "plus_one":
        return in_features + 1
    if kind == "double":
        return 2 * in_features
    raise AssertionError(kind)


@requires_gpu
@pytest.mark.parametrize("in_features", (120, 125, 192))
@pytest.mark.parametrize("width_kind", ("minus_one", "exact", "plus_one", "double"))
@pytest.mark.parametrize("rows", (0, 1, 5))
def test_fused_forward_rejects_mismatched_input_width(in_features, width_kind, rows):
    linear = nn.Linear(in_features, 8, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(in_features, 8), torch.float32)
    reference, fused = reference.cuda(), fused.cuda()
    width = _cuda_input_width(width_kind, in_features)
    x = torch.randn(rows, width, device="cuda", dtype=torch.float32)
    if width_kind == "exact":
        with torch.inference_mode():
            expected = reference(x)
            actual = fused(x)
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    else:
        with pytest.raises(RuntimeError, match="expected input width"):
            fused(x)


@requires_gpu
def test_fused_forward_rejects_scalar_input_before_launch():
    linear = nn.Linear(192, 8, bias=False)
    _, fused = _build_pair(linear, _synthetic_result(192, 8), torch.float32)
    fused = fused.cuda()
    with pytest.raises(ValueError, match="at least one dimension"):
        fused(torch.tensor(1.0, device="cuda"))


@requires_gpu
def test_fused_forward_rejects_mismatched_width_before_launch(monkeypatch):
    from gptqmodel.nn_modules.qlinear import tetra_cuda as tetra_cuda_module

    linear = nn.Linear(192, 8, bias=False)
    _, fused = _build_pair(linear, _synthetic_result(192, 8), torch.float32)
    fused = fused.cuda()

    def fail(*args, **kwargs):
        raise AssertionError("CUDA kernel launched for mismatched input width")

    monkeypatch.setattr(tetra_cuda_module, "tetra_cuda_forward", fail)
    with pytest.raises(RuntimeError, match="expected input width"):
        fused(torch.randn(1, 384, device="cuda"))


@requires_gpu
@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize("operand", ["input", "bias"])
def test_tetra_cuda_logical_sign(rows, operand):
    linear = nn.Linear(120, 64, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(120, 64), torch.float32)
    reference, fused = reference.cuda(), fused.cuda()
    x = torch.randn(rows, 240, device="cuda")[:, ::2]
    if operand == "input":
        x = torch._neg_view(x)
    else:
        fused.bias = torch._neg_view(fused.bias)
        reference.bias = -reference.bias
    with torch.inference_mode():
        actual = fused(x)
        expected = reference(x.resolve_neg())
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
