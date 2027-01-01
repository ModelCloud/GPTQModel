# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch regressions for the W4A encoded activation stream.

The stream keeps the compute-precision residual on the carrier and rebuilds a
hardware operand at each boundary.  Each boundary must reuse one FP32 plane
instead of materializing an extra full-tensor copy (and the FP8 replay
quantizer must reuse one work plane for scale, clamp and dequantization).
These tests pin the live peak allocation and bitwise parity against plain
Torch formulas that do not call the production helpers.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import (
    _add_stream,
    _final_norm_forward,
    _mlp_forward,
    _norm_forward,
)
from gptqmodel.quantization.activation_floatx import fp8_token_qdq
from tests.w4a_hardware_marks import CUDA_FP8, FP8_HARDWARE


_ROWS = 2048
_WIDTH = 4096
_MIB = 1024 * 1024


def _peak_bytes(fn, device: torch.device) -> int:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    return peak


def _fp8_carrier(x: torch.Tensor, reference: torch.Tensor | None = None):
    return pack_activation(x, "w4afp8", reference=reference)


def _norm_case(device: torch.device):
    generator = torch.Generator(device=device).manual_seed(4101)
    reference = torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.float32)
    carrier = _fp8_carrier(torch.randn_like(reference), reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(_WIDTH, generator=generator, device=device, dtype=torch.bfloat16),
        _w4a_norm_mode="w4afp8",
        _w4a_norm_recipe=None,
        _w4a_preserve_norm_codes=False,
    )

    def run():
        return _norm_forward(norm, carrier)

    def oracle():
        x32 = carrier.exact(torch.float32)
        variance = x32.square().mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + norm.variance_epsilon)
        y = x32 * inv_rms
        return y * norm.weight.float()

    return run, oracle, "reference"


def _norm_first_layer_case(device: torch.device):
    """The first selected layer arrives with a model-dtype reference."""
    generator = torch.Generator(device=device).manual_seed(4111)
    reference = torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.bfloat16)
    carrier = _fp8_carrier(reference, reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(_WIDTH, generator=generator, device=device, dtype=torch.bfloat16),
        _w4a_norm_mode="w4afp8",
        _w4a_norm_recipe=None,
        _w4a_preserve_norm_codes=False,
    )

    def run():
        return _norm_forward(norm, carrier)

    def oracle():
        x32 = reference.float()
        variance = x32.square().mean(dim=-1, keepdim=True)
        y = x32 * torch.rsqrt(variance + norm.variance_epsilon)
        return y * norm.weight.float()

    return run, oracle, "reference"


def _norm_prefill_case(device: torch.device):
    """A prefill-sized first-layer operand above the full-plane cap."""
    rows, width = 4096, 4096
    generator = torch.Generator(device=device).manual_seed(4112)
    reference = torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16)
    carrier = _fp8_carrier(reference, reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(width, generator=generator, device=device, dtype=torch.bfloat16),
        _w4a_norm_mode="w4afp8",
        _w4a_norm_recipe=None,
        _w4a_preserve_norm_codes=False,
    )

    def run():
        return _norm_forward(norm, carrier)

    def oracle():
        x32 = reference.float()
        variance = x32.square().mean(dim=-1, keepdim=True)
        y = x32 * torch.rsqrt(variance + norm.variance_epsilon)
        return y * norm.weight.float()

    return run, oracle, "reference"


def _add_case(device: torch.device):
    generator = torch.Generator(device=device).manual_seed(4102)
    left_reference = torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.float32)
    left = _fp8_carrier(torch.randn_like(left_reference), left_reference)
    right = torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.bfloat16)
    owner = SimpleNamespace(_w4a_output_mode="w4afp8", _w4a_output_recipe=None)

    def run():
        return _add_stream(left, right, owner=owner, boundary="output")

    def oracle():
        return left.exact(torch.float32) + right.float()

    return run, oracle, "reference"


def _add_bf16_reference_case(device: torch.device):
    """A first-layer carrier arrives with a model-dtype reference."""
    generator = torch.Generator(device=device).manual_seed(4110)
    left_reference = torch.randn(
        (_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.bfloat16
    )
    left = _fp8_carrier(torch.randn_like(left_reference), left_reference)
    right = torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.bfloat16)
    owner = SimpleNamespace(_w4a_output_mode="w4afp8", _w4a_output_recipe=None)

    def run():
        return _add_stream(left, right, owner=owner, boundary="output")

    def oracle():
        return left_reference.float() + right.float()

    return run, oracle, "reference"


def _decode_case(device: torch.device):
    generator = torch.Generator(device=device).manual_seed(4103)
    carrier = pack_activation(
        torch.randn((_ROWS, _WIDTH), generator=generator, device=device, dtype=torch.bfloat16),
        "w4afp8",
    )

    def run():
        return carrier.decode(torch.float32)

    def oracle():
        return carrier.codes.float() * carrier.scales[:, None]

    return run, oracle, "return"


def _decode_narrow_case(device: torch.device):
    rows, width = 4096, 4096
    generator = torch.Generator(device=device).manual_seed(4113)
    carrier = pack_activation(
        torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16),
        "w4afp8",
    )

    def run():
        return carrier.decode(torch.bfloat16)

    def oracle():
        return (carrier.codes.float() * carrier.scales[:, None]).to(torch.bfloat16)

    return run, oracle, "return"


def _rescale_case(device: torch.device):
    rows, width = 4096, 4096
    generator = torch.Generator(device=device).manual_seed(4104)
    base = torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16)
    carrier = pack_activation(
        base, "w4a_nvfp4",
        global_scale=torch.tensor(0.01, device=device), recipe="nvidia", reference=base,
    )
    factor = torch.rand((rows,), generator=torch.Generator(device=device).manual_seed(9), device=device)

    def run():
        return carrier.rescale_tokens(factor)

    def oracle():
        return (
            carrier.reference.reshape(rows, width).float() * factor[:, None]
        ).to(carrier.model_dtype).reshape(carrier.shape)

    return run, oracle, "reference"


def _rescale_fp32_case(device: torch.device):
    rows, width = 4096, 4096
    generator = torch.Generator(device=device).manual_seed(4114)
    base = torch.randn((rows, width), generator=generator, device=device, dtype=torch.float32)
    carrier = pack_activation(
        base.to(torch.bfloat16), "w4a_nvfp4",
        global_scale=torch.tensor(0.01, device=device), recipe="nvidia", reference=base,
    )
    factor = torch.rand((rows,), generator=torch.Generator(device=device).manual_seed(9), device=device)

    def run():
        return carrier.rescale_tokens(factor)

    def oracle():
        return (
            carrier.reference.reshape(rows, width) * factor[:, None]
        ).to(carrier.model_dtype).reshape(carrier.shape)

    return run, oracle, "reference"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize(
    ("builder", "limit_mib"),
    [
        pytest.param(_norm_case, 48.0, id="norm"),
        pytest.param(_norm_first_layer_case, 68.0, id="norm-bf16-reference"),
        pytest.param(_norm_prefill_case, 96.0, id="norm-bf16-prefill"),
        pytest.param(_add_case, 48.0, id="residual"),
        pytest.param(_add_bf16_reference_case, 48.0, id="residual-bf16-reference"),
        pytest.param(_decode_case, 40.0, id="decode"),
        pytest.param(_decode_narrow_case, 72.0, id="decode-bf16-prefill"),
        pytest.param(_rescale_case, 72.0, id="rescale"),
        pytest.param(_rescale_fp32_case, 72.0, id="rescale-fp32"),
    ],
)
@torch.inference_mode()
def test_w4a_stream_boundaries_do_not_materialize_extra_fp32_planes(builder, limit_mib):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("NVFP4 tensor dtype is unavailable")

    device = torch.device("cuda")
    run, oracle, field = builder(device)
    # Warmup allocates Triton kernels and caches the scratch blocks.
    warm = run()
    del warm
    torch.cuda.synchronize(device)

    result = run()
    torch.cuda.synchronize(device)
    actual = result if field == "return" else getattr(result, field)
    expected = oracle()
    assert torch.equal(actual, expected)

    peak = _peak_bytes(run, device)
    assert peak < limit_mib * _MIB, (
        f"{builder.__name__} peaked at {peak / _MIB:.2f} MiB, expected below "
        f"{limit_mib:.0f} MiB (one full FP32 plane is {_ROWS * _WIDTH * 4 / _MIB:.0f} MiB)"
    )


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4a_mlp_product_reuses_the_activation_plane():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    device = torch.device("cuda")
    rows, width = 2048, 4096
    generator = torch.Generator(device=device).manual_seed(4115)
    gate = torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16)
    up = torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16)
    activation = pack_activation(
        torch.randn((rows, 128), generator=generator, device=device, dtype=torch.bfloat16),
        "w4afp8",
    )
    act_fn = torch.nn.SiLU()

    class Projection:
        def __init__(self, value):
            self.value = value
            self.online_full_had = False
            self.online_partial_had = False

        def __call__(self, x):
            return self.value

    encoded = {}

    class Down(Projection):
        def __call__(self, x):
            encoded["value"] = x
            return x

    module = SimpleNamespace(
        _w4a_projection_names=("gate", "up", "down"),
        gate=Projection(gate),
        up=Projection(up),
        down=Down(torch.zeros(1, device=device, dtype=torch.bfloat16)),
        act_fn=act_fn,
        _w4a_product_mode="w4afp8",
        _w4a_product_recipe=None,
    )

    def run():
        return _mlp_forward(module, activation)

    result = run()
    assert result is encoded["value"]
    product = act_fn(gate) * up
    expected = pack_activation(
        product, "w4afp8", model_dtype=activation.model_dtype, reference=product,
    )
    assert torch.equal(result.reference, expected.reference)
    assert torch.equal(result.codes.view(torch.uint8), expected.codes.view(torch.uint8))
    assert torch.equal(result.scales, expected.scales)
    del result, expected, product
    encoded.clear()
    warm = run()
    del warm
    encoded.clear()
    torch.cuda.synchronize(device)
    peak = _peak_bytes(run, device)
    assert peak < 28.0 * _MIB, (
        f"W4A MLP product peaked at {peak / _MIB:.2f} MiB, expected below 28 MiB"
    )


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize(
    ("rows", "weight_dtype", "limit_mib"),
    [
        pytest.param(2048, torch.float32, 72.0, id="fp32-weight-single-plane"),
        pytest.param(4096, torch.bfloat16, 100.0, id="bf16-weight-row-chunked"),
    ],
)
@torch.inference_mode()
def test_w4a_final_norm_bounds_full_planes(rows, weight_dtype, limit_mib):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    device = torch.device("cuda")
    width = 4096
    generator = torch.Generator(device=device).manual_seed(4116)
    reference = torch.randn((rows, width), generator=generator, device=device)
    carrier = _fp8_carrier(torch.randn_like(reference), reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(width, generator=generator, device=device).to(weight_dtype),
    )

    def run():
        return _final_norm_forward(norm, carrier)

    actual = run()
    y = reference.to(carrier.model_dtype).float()
    variance = y.square().mean(dim=-1, keepdim=True)
    y = y * torch.rsqrt(variance + norm.variance_epsilon)
    expected = norm.weight * y.to(carrier.model_dtype)
    assert torch.equal(actual, expected)
    del actual, expected, y

    torch.cuda.synchronize(device)
    peak = _peak_bytes(run, device)
    assert peak < limit_mib * _MIB, (
        f"final norm peaked at {peak / _MIB:.2f} MiB, expected below {limit_mib:.0f} MiB"
    )


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4a_final_norm_matches_independent_oracle():
    device = torch.device("cuda")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    generator = torch.Generator(device=device).manual_seed(4105)
    reference = torch.randn((37, 512), generator=generator, device=device, dtype=torch.float32)
    carrier = _fp8_carrier(torch.randn_like(reference), reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(512, generator=generator, device=device),  # FP32 weight
    )
    actual = _final_norm_forward(norm, carrier)
    x = reference.to(carrier.model_dtype)
    y = x.float()
    variance = y.square().mean(dim=-1, keepdim=True)
    expected = norm.weight * (y * torch.rsqrt(variance + norm.variance_epsilon)).to(x.dtype)
    assert torch.equal(actual, expected)


def test_w4a_fp8_token_qdq_keeps_the_differentiable_path():
    """The in-place scratch path must not replace the autograd-capable formula."""
    torch.manual_seed(4108)
    x = torch.randn((4, 256), dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        y = fp8_token_qdq(x)
        y.sum().backward()
    assert y.dtype == torch.float32
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4a_nvfp4_dynamic_pack_bounds_scratch():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("NVFP4 tensor dtype is unavailable")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(4106)
    x = torch.randn((_ROWS, _WIDTH), generator=generator, device=device)

    def dynamic_pack():
        return pack_activation(x, "w4a_nvfp4", recipe="nvidia")

    warm = dynamic_pack()
    del warm
    torch.cuda.synchronize(device)
    packed = dynamic_pack()
    expected_scale = x.abs().amax().float() / (448.0 * 6.0)
    assert torch.equal(packed.global_scale, expected_scale)
    with_scale = pack_activation(x, "w4a_nvfp4", global_scale=expected_scale, recipe="nvidia")
    assert torch.equal(packed.codes.view(torch.uint8), with_scale.codes.view(torch.uint8))
    assert torch.equal(packed.scales.view(torch.uint8), with_scale.scales.view(torch.uint8))
    peak_pack = _peak_bytes(dynamic_pack, device)
    assert peak_pack < 12 * _MIB, f"dynamic NVFP4 pack peaked at {peak_pack / _MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_w4a_fp8_token_qdq_bounds_scratch():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("W4A Triton kernels require an NVIDIA CUDA device")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(4107)
    x = torch.randn((_ROWS, _WIDTH), generator=generator, device=device)

    def qdq():
        return fp8_token_qdq(x)

    warm = qdq()
    del warm
    torch.cuda.synchronize(device)
    actual = qdq()
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    expected = ((x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale)
    assert torch.equal(actual, expected)
    peak_qdq = _peak_bytes(qdq, device)
    assert peak_qdq < 56 * _MIB, f"FP8 token QDQ peaked at {peak_qdq / _MIB:.2f} MiB"
