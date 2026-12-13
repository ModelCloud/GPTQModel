# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra fused Triton kernel contract.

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
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.nn_modules.qlinear.tetra_triton import (
    TetraTritonLinear,
    tetra_triton_forward,
)
from gptqmodel.quantization.config import FORMAT, METHOD, TetraConfig
from gptqmodel.quantization.tetra import Tetra, TetraQuantResult, TetraRotation
from gptqmodel.utils.backend import BACKEND


DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SHAPES = ((24, 32), (48, 16), (120, 64), (125, 64), (576, 64), (384, 64))

requires_gpu = pytest.mark.skipif(
    tetra_triton_forward is None or not torch.cuda.is_available(),
    reason="the fused Tetra kernel requires Triton and a CUDA or ROCm GPU",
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
    fused = TetraTritonLinear(backend=BACKEND.TETRA_TRITON, **common)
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
    reference, fused = _build_pair(
        linear, _synthetic_result(in_features, linear.out_features), torch.float32
    )
    reference, fused = reference.to("cuda"), fused.to("cuda")

    # The view is a complete, contiguous rotation matrix. The next elements
    # in its allocation belong to a different tensor and cannot affect it.
    small = fused.rotation_small
    padding = small.new_full((8 - fused.rotation_k,), float("nan"))
    storage = torch.cat((small.flatten(), padding))
    fused.rotation_small = storage[:small.numel()].view_as(small)

    x = torch.randn(3, in_features, device="cuda")
    with torch.inference_mode():
        expected = reference(x)
        actual = fused(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices")
def test_fused_launch_uses_input_device(monkeypatch):
    from gptqmodel.nn_modules.qlinear import tetra_triton

    with torch.cuda.device(0):
        device = torch.device("cuda", 1)
        linear = nn.Linear(32, 65, bias=True)
        reference, fused = _build_pair(linear, _synthetic_result(32, 65), torch.float32)
        reference, fused = reference.to(device), fused.to(device)
        x = torch.randn(3, linear.in_features, device=device)

        def checked_launch(*args, **kwargs):
            assert torch.cuda.current_device() == device.index
            return tetra_triton_forward(*args, **kwargs)

        monkeypatch.setattr(tetra_triton, "tetra_triton_forward", checked_launch)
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
        if isinstance(value, torch.Tensor) and value.dim() == 2 and value.shape == (
            fused.out_features,
            fused.in_features,
        ):
            pytest.fail(f"TetraTritonLinear retained a dense weight in `{name}`")
    for name, _ in fused.named_buffers():
        assert name.split(".")[0] in allowed
    assert fused.clear_weight_cache() is None


def test_declares_explicit_device_families():
    assert TetraTritonLinear.SUPPORTS_DEVICES == [DEVICE.CUDA, DEVICE.ROCM]
    assert DEVICE.CPU not in TetraTritonLinear.SUPPORTS_DEVICES
    assert TetraTritonLinear.SUPPORTS_METHODS == [METHOD.TETRA]
    assert TetraTritonLinear.SUPPORTS_FORMATS == {FORMAT.TETRA: 0}
    assert TetraTritonLinear.SUPPORTS_BITS == [2]


def test_fused_shape_checks_row_and_chunk_mix_tiles():
    pytest.importorskip("triton")
    from gptqmodel.quantization.tetra_triton_kernel import tetra_triton_supported

    assert tetra_triton_supported(4096)
    assert not tetra_triton_supported(14336)

    # Both rows pad to 2048. Only the odd width needs a 2048 x 2048 mix.
    assert tetra_triton_supported(2048)
    assert not tetra_triton_supported(1025)
    assert tetra_triton_supported(127)
    assert not tetra_triton_supported(129)


@pytest.mark.parametrize("in_features", [0, -1])
def test_fused_support_probe_rejects_nonpositive_widths(in_features):
    pytest.importorskip("triton")
    from gptqmodel.quantization.tetra_triton_kernel import tetra_triton_supported

    assert not tetra_triton_supported(in_features)


@requires_gpu
@pytest.mark.parametrize("in_features", [14336, 129])
def test_oversize_tiles_take_the_portable_fallback(in_features):
    from gptqmodel.quantization.tetra_triton_kernel import tetra_triton_supported

    assert not tetra_triton_supported(in_features)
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

    assert importer.get_kernel_for_backend(
        BACKEND.TETRA_TRITON, METHOD.TETRA, FORMAT.TETRA
    ) is TetraTritonLinear
    assert importer.get_kernel_for_backend(
        BACKEND.TRITON, METHOD.TETRA, FORMAT.TETRA
    ) is TetraTritonLinear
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
    from gptqmodel.quantization import tetra_triton_kernel

    linear = nn.Linear(1024, 129, bias=True)
    reference, fused = _build_pair(linear, _synthetic_result(1024, 129), torch.bfloat16)
    reference, fused = reference.cuda(), fused.cuda()
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16) * 0.125
    launched = []
    kernel = tetra_triton_kernel.tetra_forward_kernel

    class ObserveLaunch:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append((grid, kwargs["BLOCK_M"]))
                return kernel[grid](*args, **kwargs)
            return launch

    monkeypatch.setattr(tetra_triton_kernel, "tetra_forward_kernel", ObserveLaunch())
    with torch.inference_mode():
        for rows in (1, 17):
            expected = reference(x[:rows])
            actual = fused(x[:rows])
            assert actual.dtype == x.dtype
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    # There are three output blocks. Prefill visits the partial fifth row tile.
    assert launched == [((3,), 1), ((15,), 4)]
