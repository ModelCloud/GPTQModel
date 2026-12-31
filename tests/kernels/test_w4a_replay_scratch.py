# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch and parity regressions for W4A calibration replay GEMMs.

Replay runs each dense projection in FP32 with the model-dtype weight.  The
pre-fix forward cast the whole weight tensor to FP32 before one GEMM, so a
4096 x 11008 projection transiently allocated ~172 MiB even for a one-token
decode.  The bounded path stages FP32 weight tiles and writes the model-dtype
output slice directly.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.nn_modules.qlinear.w4a_llama_replay import _replay_linear_forward
from tests.w4a_hardware_marks import CUDA_FP8, FP8_HARDWARE


_MIB = 1024 * 1024


def _peak_bytes(run, device: torch.device) -> int:
    warm = run()
    del warm
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = run()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    return peak


def _plain_replay_linear(weight: torch.Tensor, bias: torch.Tensor | None):
    linear = torch.nn.Linear(
        weight.shape[1], weight.shape[0], bias=bias is not None,
        device=weight.device, dtype=weight.dtype,
    )
    with torch.no_grad():
        linear.weight.copy_(weight)
        if bias is not None:
            linear.bias.copy_(bias)
    linear._w4a_replay_disabled = False
    linear._w4a_replay_custom_forward = False
    linear._w4a_replay_model_dtype = weight.dtype
    linear._w4a_replay_original_forward = linear.forward
    return linear


def _hooked_replay_linear(weight: torch.Tensor, bias: torch.Tensor | None):
    plain = torch.nn.Linear(
        weight.shape[1], weight.shape[0], bias=bias is not None,
        device=weight.device, dtype=weight.dtype,
    )
    with torch.no_grad():
        plain.weight.copy_(weight)
        if bias is not None:
            plain.bias.copy_(bias)
    hooked = HookedLinear.from_linear(plain)
    hooked._w4a_replay_disabled = False
    hooked._w4a_stream_replay_mode = "w4afp8"
    hooked._w4a_stream_replay_recipe = None
    hooked._w4a_replay_model_dtype = weight.dtype
    hooked._w4a_replay_input_hook_active = True
    hooked._w4a_replay_custom_forward = True
    hooked._w4a_replay_original_forward = hooked.forward
    return hooked


def _run_replay(linear, x: torch.Tensor) -> torch.Tensor:
    return _replay_linear_forward(linear, x)


def _oracle(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
            output_dtype: torch.dtype) -> torch.Tensor:
    """Independent FP64 oracle over the full dense projection."""
    rows = x.numel() // weight.shape[1]
    x64 = x.reshape(rows, weight.shape[1]).double()
    out = x64 @ weight.double().T
    if bias is not None:
        out = out + bias.double()
    return out.to(output_dtype).reshape(*x.shape[:-1], weight.shape[0])


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("hooked", [False, True], ids=["plain", "hooked"])
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [
        pytest.param(1, 44.0, id="decode"),
        pytest.param(2048, 80.0, id="prefill"),
    ],
)
@torch.inference_mode()
def test_w4a_replay_linear_bounds_weight_scratch(hooked, rows, limit_mib):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A replay requires an NVIDIA CUDA device")
    device = torch.device("cuda")
    in_features, out_features = 4096, 4096
    generator = torch.Generator(device=device).manual_seed(7311)
    weight = torch.randn((out_features, in_features), generator=generator,
                         device=device, dtype=torch.bfloat16)
    bias = torch.randn((out_features,), generator=generator,
                       device=device, dtype=torch.bfloat16)
    x = torch.randn((rows, in_features), generator=generator,
                    device=device, dtype=torch.float32)
    linear = (_hooked_replay_linear if hooked else _plain_replay_linear)(weight, bias)

    peak = _peak_bytes(lambda: _run_replay(linear, x), device)
    assert peak < limit_mib * _MIB, (
        f"replay linear peaked at {peak / _MIB:.2f} MiB for {rows} x {in_features} -> "
        f"{out_features}, expected below {limit_mib:.0f} MiB"
    )


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("hooked", [False, True], ids=["plain", "hooked"])
@pytest.mark.parametrize("rows", [0, 1, 7, 16, 17, 257])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_w4a_replay_linear_matches_fp64_oracle(hooked, rows, dtype):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A replay requires an NVIDIA CUDA device")
    device = torch.device("cuda")
    in_features, out_features = 2048, 4097  # crosses the 32 MiB tile boundary
    generator = torch.Generator(device=device).manual_seed(7312)
    weight = torch.randn((out_features, in_features), generator=generator,
                         device=device, dtype=dtype)
    bias = torch.randn((out_features,), generator=generator,
                       device=device, dtype=dtype)
    x = torch.randn((rows, in_features), generator=generator,
                    device=device, dtype=torch.float32)
    linear = (_hooked_replay_linear if hooked else _plain_replay_linear)(weight, bias)
    linear._w4a_replay_model_dtype = torch.float32

    actual = _run_replay(linear, x)
    expected = _oracle(x, weight, bias, torch.float32)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-3)

    linear._w4a_replay_model_dtype = dtype
    rounded = _run_replay(linear, x)
    expected_rounded = _oracle(x, weight, bias, dtype)
    assert rounded.dtype == dtype
    torch.testing.assert_close(rounded, expected_rounded, rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4a_replay_small_weight_stays_bitwise_equal():
    """A weight that fits the tile budget keeps the pre-fix single-GEMM bits."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A replay requires an NVIDIA CUDA device")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7313)
    weight = torch.randn((384, 256), generator=generator, device=device,
                         dtype=torch.bfloat16)
    bias = torch.randn((384,), generator=generator, device=device,
                       dtype=torch.bfloat16)
    x = torch.randn((17, 256), generator=generator, device=device, dtype=torch.float32)
    linear = _plain_replay_linear(weight, bias)
    linear._w4a_replay_model_dtype = torch.float32

    actual = _run_replay(linear, x)
    expected = F.linear(x.float(), weight.float(), bias.float())
    assert torch.equal(actual, expected)


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
def test_w4a_replay_hooked_linear_keeps_hooks_and_dtype():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A replay requires an NVIDIA CUDA device")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7314)
    weight = torch.randn((384, 256), generator=generator, device=device,
                         dtype=torch.bfloat16)
    bias = torch.randn((384,), generator=generator, device=device,
                       dtype=torch.bfloat16)
    x = torch.randn((7, 256), generator=generator, device=device, dtype=torch.float32)
    hooked = _hooked_replay_linear(weight, bias)
    calls = []
    hooked.forward_hook = lambda _module, args, output: calls.append(
        (args[0].dtype, output.dtype)
    )
    actual = _run_replay(hooked, x)
    assert calls == [(torch.float32, torch.bfloat16)]
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual, _oracle(x, weight, bias, torch.bfloat16), rtol=1e-2, atol=1e-2,
    )


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
def test_w4a_replay_linear_keeps_gradients_when_grad_required():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A replay requires an NVIDIA CUDA device")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7315)
    weight = torch.randn((128, 96), generator=generator, device=device,
                         dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn((128,), generator=generator, device="cuda",
                       dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn((11, 96), generator=generator, device="cuda",
                    dtype=torch.float32, requires_grad=True)
    linear = _plain_replay_linear(weight.detach(), bias.detach())
    linear.weight.requires_grad_(True)
    linear.bias.requires_grad_(True)
    linear._w4a_replay_model_dtype = torch.float32

    actual = _replay_linear_forward(linear, x)
    actual.square().sum().backward()
    reference_x = x.detach().clone().requires_grad_(True)
    reference_weight = weight.detach().clone().requires_grad_(True)
    reference_bias = bias.detach().clone().requires_grad_(True)
    expected = F.linear(
        reference_x.float(), reference_weight.float(), reference_bias.float()
    )
    expected.square().sum().backward()
    assert torch.equal(actual, expected)
    torch.testing.assert_close(linear.weight.grad, reference_weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(linear.bias.grad, reference_bias.grad, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
