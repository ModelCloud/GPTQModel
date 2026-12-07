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
from gptqmodel.nn_modules.qlinear.twla_gemm_triton import (
    TWLA_FUSED_FAMILIES,
    twla_gemm,
    twla_gemm_block_k,
)
from gptqmodel.quantization.twla import pack_trits, unpack_trits
from gptqmodel.utils.arch import tuning_family


pytestmark = pytest.mark.cuda

TwlaTorchLinear = twla_module.TwlaTorchLinear


def _require_fused_family(*, require_triton: bool = True) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")
    family = tuning_family(torch.device("cuda"))
    if family not in TWLA_FUSED_FAMILIES:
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
    flat = x.reshape(-1, kernel.in_features).to(torch.float32)
    out = flat @ weight
    if kernel.bias is not None:
        out = out + kernel.bias.float()
    return out.reshape(*x.shape[:-1], kernel.out_features)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    """Compare in the FP32 accumulation frame, then allow one output rounding.

    The fused kernel rebuilds the effective weight tile in FP32, casts it to
    the activation dtype and accumulates in FP32; the oracle keeps the weight
    in FP32. The two can land on opposite sides of one FP16/BF16 output
    rounding boundary. The half-precision limits below match
    ``tests/test_twla.py``; the FP32 limit stays tight.
    """

    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    elif dtype is torch.float16:
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=2e-2, atol=2e-3
        )
    else:
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=3e-2, atol=3e-2
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [128, -1, 32])
@pytest.mark.parametrize("rows", [1, 16, 17, 129])
def test_fused_forward_matches_the_torch_oracle(dtype, group_size, rows):
    _require_fused_family()
    kernel = _build(512, 256, group_size, dtype, bias=True)
    x = torch.randn(rows, 512, device="cuda", dtype=dtype)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x).to(dtype)

    assert actual.dtype is dtype
    _assert_close(actual, expected, dtype)


def test_fused_forward_at_the_reported_projection_shape():
    _require_fused_family()
    kernel = _build(4096, 4096, 128, torch.float16)
    x = torch.randn(2, 4096, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        actual = kernel(x)
    expected = _oracle(kernel, x).to(torch.float16)

    _assert_close(actual, expected, torch.float16)


def test_fused_forward_is_the_selected_kernel(monkeypatch):
    _require_fused_family()
    kernel = _build(512, 256, 128, torch.float16)
    x = torch.randn(2, 512, device="cuda", dtype=torch.float16)
    real = twla_module._twla_gpu_gemm()
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args[0].dtype, tuple(args[0].shape), args[6] is not None))
        return real(*args, **kwargs)

    monkeypatch.setattr(twla_module, "_twla_gpu_gemm", lambda: recorded)
    with torch.inference_mode():
        kernel(x)

    assert calls == [(torch.float16, (2, 512), True)]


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
    expected = _oracle(kernel, x).to(torch.float16)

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
    expected = _oracle(kernel, x).to(torch.float16)

    _assert_close(actual, expected, torch.float16)


def test_block_k_never_spans_two_groups():
    for group_size in (-1, 16, 32, 48, 96, 128, 160, 256):
        block_k = twla_gemm_block_k(group_size, 4096)
        assert block_k % 16 == 0
        if group_size > 0:
            assert group_size % block_k == 0


def test_launcher_rejects_unsupported_inputs():
    qweight = torch.zeros((32, 8), dtype=torch.int32)
    scales = torch.zeros((1, 8), dtype=torch.float16)
    shifts = torch.zeros((1, 8), dtype=torch.float16)
    with pytest.raises(ValueError, match="CUDA or ROCm"):
        twla_gemm(torch.zeros((1, 512)), qweight, scales, shifts, -1)
    with pytest.raises(ValueError, match="divisible by 16"):
        twla_gemm(torch.zeros((1, 24), device="cuda"), qweight, scales, shifts, -1)
