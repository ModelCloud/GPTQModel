# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF12 codec and inference-oracle tests.

The codec is a lossless BF16 encoding, so decode must reproduce every input
bit. The CUDA kernels share the same format; these tests validate the Torch
oracle used for quantization and CPU inference.

Native HIP cases were validated on ROCm 10.1.0 / HIP 7.16.26385 with R9700
(gfx1201); see gptqmodel_ext/nf12_hip/README.md for the full toolchain.
"""

from __future__ import annotations

import weakref

import pytest
import torch

from gptqmodel.utils import nf12_codec


def test_public_nf12_names_and_config_roundtrip():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization import FORMAT, METHOD, NF12Config, QuantizeConfig
    from gptqmodel.quantization.nf12 import NF12Quantizer, NF12QuantResult
    from gptqmodel.utils.backend import BACKEND, normalize_backend

    for enum in (METHOD, FORMAT, BACKEND):
        assert [name for name in enum.__members__ if name.startswith("NF12")] == ["NF12"]
        assert enum("nf12") is enum.NF12

    config = NF12Config(exp_base=54)
    payload = config.to_dict()
    assert payload["quant_method"] == "nf12"
    assert payload["format"] == "nf12"
    restored = QuantizeConfig.from_quant_config(payload)
    assert type(restored) is NF12Config
    assert restored.exp_base == 54
    assert restored.to_dict() == payload
    assert normalize_backend("nf12", quant_method=METHOD.NF12) is BACKEND.NF12
    assert normalize_backend(BACKEND.TORCH, quant_method=METHOD.NF12) is BACKEND.NF12
    assert NF12Linear.QUANT_TYPE == "nf12"
    assert NF12Quantizer.__name__ == "NF12Quantizer"
    assert NF12QuantResult.__name__ == "NF12QuantResult"


def _adversarial_bits(n: int, k: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 1 << 16, (n, k), dtype=torch.int32, generator=generator)
    # Cover signed zero, subnormals, Inf, NaN, and the smallest/largest normals.
    edge = torch.tensor(
        [
            0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x7F7F,
            0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFC1, 0x3F80, 0xBF80,
        ],
        dtype=torch.int32,
    )
    bits.view(-1)[: edge.numel()] = edge
    return bits.to(torch.int16).view(torch.bfloat16)


@pytest.mark.parametrize("shape", [(16, 64), (32, 128), (48, 192)])
def test_roundtrip_is_bit_exact(shape):
    n, k = shape
    weight = _adversarial_bits(n, k)
    packed, escapes, exp_base = nf12_codec.encode(weight)
    assert packed.dtype == torch.uint8
    assert packed.shape == (n, k * 3 // 2)
    assert escapes.dtype == torch.int16
    assert escapes.shape[1] == 8
    assert 0 <= exp_base <= 120

    decoded = nf12_codec.decode(packed, escapes, exp_base)
    assert decoded.dtype == torch.bfloat16
    assert torch.equal(decoded.view(torch.int16), weight.contiguous().view(torch.int16))


def test_forced_exponent_base_roundtrips():
    weight = _adversarial_bits(16, 64, seed=3)
    for exp_base in (0, 60, 120):
        packed, escapes, base = nf12_codec.encode(weight, exp_base=exp_base)
        assert base == exp_base
        decoded = nf12_codec.decode(packed, escapes, exp_base)
        assert torch.equal(decoded.view(torch.int16), weight.view(torch.int16))


def test_automatic_base_matches_the_standalone_helper():
    weight = _adversarial_bits(32, 128, seed=5)
    packed, escapes, chosen = nf12_codec.encode(weight)

    # Selection still matches the public helper, and the shared preparation
    # packs the same bytes as the explicit-base path.
    assert chosen == nf12_codec.choose_exp_base(weight)
    explicit = nf12_codec.encode(weight, exp_base=chosen)
    assert torch.equal(packed, explicit[0])
    assert torch.equal(escapes, explicit[1])


def test_bf16t_twin_roundtrips():
    weight = torch.randn(32, 128, dtype=torch.bfloat16)
    twin = nf12_codec.pack_bf16t(weight)
    assert twin.shape == (32, 256)
    restored = nf12_codec.unpack_bf16t(twin, 32, 128)
    assert torch.equal(restored.view(torch.int16), weight.view(torch.int16))


def test_linear_matches_fp32_oracle():
    torch.manual_seed(0)
    weight = torch.randn(32, 128, dtype=torch.bfloat16)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)
    packed, escapes, exp_base = nf12_codec.encode(weight)
    decoded = nf12_codec.decode(packed, escapes, exp_base)

    actual = nf12_codec.linear(x, decoded, bias)
    expected = (x.float() @ weight.float().T + bias.float()).to(torch.bfloat16)
    assert torch.equal(actual, expected)


def test_encode_weight_casts_to_bf16():
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.randn(16, 64, dtype=torch.float32)
    result = quantize_nf12_weight(weight)
    decoded = nf12_codec.decode(result.packed, result.escapes, result.exp_base)
    assert torch.equal(decoded, weight.to(torch.bfloat16))
    assert result.storage_bytes == result.packed.numel() + result.escapes.numel() * 2 + 1


def test_module_saves_nf12_packed_and_retains_no_dense_cache():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.utils.backend import BACKEND

    torch.manual_seed(0)
    linear = torch.nn.Linear(128, 32, bias=True).to(torch.bfloat16)
    module = NF12Linear(
        bits=12,
        in_features=128,
        out_features=32,
        bias=True,
        backend=BACKEND.NF12,
        pack_dtype=torch.int32,
        exp_base=54,
    )
    module.pack_original(linear)

    # A quantized checkpoint must expose its packed weight as `nf12_packed`,
    # not as a dense `weight` parameter that a loader could mistake for BF16.
    keys = set(module.state_dict())
    assert "nf12_packed" in keys
    assert module.nf12_packed.dtype == torch.uint8
    assert module.nf12_packed.shape == (32, 192)
    assert "weight" not in module._parameters
    assert int(module.nf12_exp_base.item()) == 54

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    expected = linear(x).float()
    for _ in range(3):
        actual = module(x)
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual.float(), expected, rtol=2e-3, atol=2e-3)

    # Repeated inference must not leave a decoded dense weight behind.
    assert set(module._buffers) == {"nf12_packed", "nf12_escapes", "nf12_exp_base", "bias"}
    decoded = module.dequantize_weight()
    assert torch.equal(
        decoded.view(torch.int16),
        linear.weight.detach().to(torch.bfloat16).view(torch.int16),
    )


def test_accelerate_buffer_replacement_refreshes_cached_exponent_base():
    """A pre-load repr must not pin the placeholder exponent for inference."""
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight
    from gptqmodel.weight_loader import set_module_tensor_to_device

    module = NF12Linear(bits=12, in_features=64, out_features=16)
    assert "exp_base=0" in repr(module)

    weight = torch.full((16, 64), 2.0**-12, dtype=torch.bfloat16)
    weight[:, ::2] = -weight[:, ::2]
    result = quantize_nf12_weight(weight, exp_base=54)
    assert result.escapes.shape == (0, 8)
    set_module_tensor_to_device(module, "nf12_packed", "cpu", value=result.packed)
    set_module_tensor_to_device(module, "nf12_escapes", "cpu", value=result.escapes)
    set_module_tensor_to_device(
        module, "nf12_exp_base", "cpu",
        value=torch.tensor([result.exp_base], dtype=torch.uint8),
    )

    assert torch.equal(module.dequantize_weight().view(torch.int16), weight.view(torch.int16))
    x = torch.ones((1, 64), dtype=torch.bfloat16)
    x[:, 1::2] = 0
    expected = (x.float() @ weight.float().T).to(torch.bfloat16)
    for _ in range(2):
        assert torch.equal(module(x), expected)
    assert "exp_base=54" in repr(module)
    assert "weight" not in module.state_dict()


def test_exponent_cache_tracks_versioned_updates_and_explicit_clear():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    module = NF12Linear(bits=12, in_features=64, out_features=16)
    module.nf12_exp_base = torch.tensor([54], dtype=torch.uint8)
    assert module._exp_base() == 54
    module.nf12_exp_base.fill_(55)
    assert module._exp_base() == 55

    with torch.inference_mode():
        module.nf12_exp_base = torch.tensor([56], dtype=torch.uint8)
        assert module._exp_base() == 56
        module.nf12_exp_base.fill_(57)
        module.clear_weight_cache()
        assert module._exp_base() == 57


def test_repr_handles_meta_and_unallocated_exponent_buffers():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    with torch.device("meta"):
        meta = NF12Linear(bits=12, in_features=64, out_features=16)
    assert meta.nf12_exp_base.device.type == "meta"
    assert "exp_base=unavailable" in repr(meta)

    unallocated = NF12Linear(bits=12, in_features=64, out_features=16,
                               register_buffers=False)
    assert "exp_base=unavailable" in repr(unallocated)


def test_forward_on_meta_returns_metadata_output():
    """A meta module must answer forward without materializing any value.

    Lazy-load and offload shells build quant-linear layers on the meta device.
    Decoding or reading `exp_base` there raises `Tensor.item() cannot be
    called on meta tensors`, so forward returns the shape/dtype-correct empty
    output that the zero-row path already uses.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    with torch.device("meta"):
        linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=False)
    x = torch.zeros((2, 3, 64), dtype=torch.bfloat16, device="meta")

    out = linear(x)

    assert out.shape == (2, 3, 16)
    assert out.device.type == "meta"
    assert out.dtype == torch.bfloat16
    assert "weight" not in linear.state_dict()


def test_forward_on_meta_rejects_wrong_input_width():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    with torch.device("meta"):
        linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=False)
    x = torch.zeros((2, 3, 63), dtype=torch.bfloat16, device="meta")

    with pytest.raises(RuntimeError, match="expected input width"):
        linear(x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_pack_and_reload_preserve_source_bias_precision(dtype):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    source = torch.nn.Linear(64, 16, bias=True).to(dtype)
    with torch.no_grad():
        source.weight.fill_(2.0**-12)
        source.weight[:, ::2].neg_()
        source.bias.fill_(100.25)

    packed = NF12Linear(bits=12, in_features=64, out_features=16,
                          bias=True, dtype=dtype, exp_base=54)
    packed.pack_original(source)
    x = torch.zeros((2, 64), dtype=dtype)
    expected = source(x)
    assert torch.equal(packed(x), expected)
    assert packed.bias.dtype == dtype
    assert torch.equal(packed.bias, source.bias)

    reloaded = NF12Linear(bits=12, in_features=64, out_features=16,
                            bias=True, dtype=dtype)
    reloaded.load_state_dict(packed.state_dict())
    assert reloaded.bias.dtype == dtype
    assert torch.equal(reloaded(x), expected)


def test_loader_resizes_data_dependent_escape_buffer(tmp_path):
    """The escape table has a checkpoint-dependent row count, not a config size."""

    from safetensors.torch import save_file

    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.model import _checkpoint_tensor_headers, _prepare_variable_quant_buffers

    module = NF12Linear(
        bits=12,
        in_features=64,
        out_features=16,
        bias=False,
        backend=BACKEND.NF12,
        pack_dtype=torch.int32,
    )
    assert module.nf12_escapes.shape == (0, 8)

    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "blk.nf12_packed": torch.zeros((16, 96), dtype=torch.uint8),
            "blk.nf12_escapes": torch.zeros((3, 8), dtype=torch.int16),
            "blk.nf12_exp_base": torch.zeros((1,), dtype=torch.uint8),
        },
        str(checkpoint),
    )
    model = torch.nn.Module()
    model.add_module("blk", module)
    _prepare_variable_quant_buffers(model, _checkpoint_tensor_headers(str(checkpoint)))
    assert module.nf12_escapes.shape == (3, 8)


# ---------------------------------------------------------------------------
# Accuracy criterion
# ---------------------------------------------------------------------------
def _drift(got: torch.Tensor, ref: torch.Tensor) -> dict:
    """Elementwise drift, computed in float64.

    ``max_rel`` over *all* elements is deliberately not a gate: it diverges on
    near-zero outputs by construction, where the absolute error is far below one
    BF16 ULP. The gate is ``|got - ref| <= atol + rtol * |ref|``.
    """
    g, r = got.double(), ref.double()
    err = (g - r).abs()
    atol, rtol = 2e-3, 2e-3
    violations = int((err > atol + rtol * r.abs()).sum().item())
    return {
        "max_abs": err.max().item(),
        "violations": violations,
        "exact": (got.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
        if got.dtype == ref.dtype == torch.bfloat16
        else float("nan"),
    }


def test_near_zero_outputs_do_not_trip_the_relative_bound():
    """A tiny absolute error on a near-zero reference is 100% 'relative' error.

    This is the regression the naive ``max_rel == 0`` gate produced: a correctly
    rounded output of 1e-9 against a reference of 2e-9 has 50% relative error
    and zero real inaccuracy.
    """
    ref = torch.tensor([0.0, 1e-9, -3e-8, 1e-30], dtype=torch.bfloat16)
    got = ref.clone()
    got[1] = 2e-9  # one BF16 ULP at this magnitude
    drift = _drift(got, ref)
    assert drift["violations"] == 0
    assert drift["max_abs"] <= 2e-3


def test_linear_e2e_matches_fp32_oracle_on_cpu():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(0)
    n, k, m = 256, 256, 8
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
    bias = (torch.randn(n) * 0.1).to(torch.bfloat16)
    linear = NF12Linear(bits=12, in_features=k, out_features=n, bias=True)
    linear.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16)

    expected = (torch.matmul(x.float(), weight.float().t()) + bias.float()).to(torch.bfloat16)
    drift = _drift(linear(x), expected)
    assert drift["violations"] == 0
    # Persistent storage must stay quantized: no dense weight buffer survives the
    # forward. A bias is an ordinary additive parameter, not an expanded weight.
    state = set(linear.state_dict())
    assert "weight" not in state
    assert {"nf12_packed", "nf12_escapes", "nf12_exp_base"} <= state


@pytest.mark.parametrize(
    ("weight_value", "activation_value"),
    [
        (1.00117e-8, 10.0),
        (99840.0, 0.064),
    ],
)
def test_linear_fallback_keeps_bf16_weight_range_for_fp16_input(
    weight_value,
    activation_value,
):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((256, 256), dtype=torch.bfloat16)
    weight[0, 0] = weight_value
    bias = torch.zeros(256, dtype=torch.bfloat16)
    linear = NF12Linear(
        bits=12,
        in_features=256,
        out_features=256,
        bias=True,
    )
    linear.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    x = torch.zeros((1, 256), dtype=torch.float16)
    x[0, 0] = activation_value
    expected = (
        x.float() @ weight.float().t() + bias.float()
    ).to(torch.float16)

    assert torch.equal(linear(x), expected)


_GPU_OR_CPU = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"),
    ),
]


@pytest.mark.parametrize("device", _GPU_OR_CPU)
@pytest.mark.parametrize(
    ("weight_value", "activation_value"),
    [
        # A BF16 weight outside the FP16 range: narrowing it to the FP16
        # activation dtype yields `inf`, although the exact product is 1.
        (65536.0, 2.0**-16),
        (-65536.0, 2.0**-16),
        # A BF16 weight below the FP16 subnormal range would be flushed to 0.
        (1.00117e-8, 10.0),
        (99840.0, 0.064),
    ],
)
def test_linear_fallback_preserves_bf16_weight_range(
    device, weight_value, activation_value, monkeypatch
):
    """The decoded fallback must not narrow a BF16 weight to the FP16 range.

    NF12 checkpoints are lossless BF16. Converting the decoded matrix to the
    activation dtype before the product loses representable final results on
    every accelerator, so the fallback multiplies wide and rounds the output
    only once.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((256, 256), dtype=torch.bfloat16)
    weight[0, 0] = weight_value
    linear = NF12Linear(bits=12, in_features=256, out_features=256, bias=False)
    linear.load_quant_result(quantize_nf12_weight(weight))
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.zeros((1, 256), dtype=torch.float16, device=device)
    x[0, 0] = activation_value
    oracle = (x.double() @ weight.double().to(device).t()).to(torch.float16)
    assert torch.isfinite(oracle).all()

    with torch.inference_mode():
        first = linear(x)
        repeated = linear(x)

    assert first.dtype == torch.float16
    assert first.shape == oracle.shape
    assert torch.isfinite(first).all()
    assert torch.equal(first, oracle)
    assert torch.equal(first, repeated)
    # The wide scratch is local to the forward; only packed weights persist.
    assert "weight" not in linear.state_dict()
    assert {"nf12_packed", "nf12_escapes", "nf12_exp_base"} <= set(linear.state_dict())


@pytest.mark.parametrize("device", _GPU_OR_CPU)
def test_linear_fallback_rounds_only_the_final_bf16_output(device, monkeypatch):
    """A BF16 activation keeps the BF16 weight range and the BF16 output dtype."""
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((64, 128), dtype=torch.bfloat16)
    weight[0, 0] = 65536.0
    weight[1, 1] = -65536.0
    bias = torch.zeros(64, dtype=torch.bfloat16)
    bias[0] = -65536.0
    linear = NF12Linear(bits=12, in_features=128, out_features=64, bias=True)
    linear.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.zeros((2, 3, 128), dtype=torch.bfloat16, device=device)
    x[0, 0, 0] = 1.0
    x[1, 2, 1] = 1.0
    oracle = (
        x.double() @ weight.double().to(device).t() + bias.double().to(device)
    ).to(torch.bfloat16)

    with torch.inference_mode():
        actual = linear(x)

    assert actual.dtype == torch.bfloat16
    assert actual.shape == oracle.shape
    assert torch.equal(actual, oracle)
    assert "weight" not in linear.state_dict()


@pytest.mark.parametrize("device", _GPU_OR_CPU)
def test_linear_fallback_preserves_bf16_range_under_autocast(device, monkeypatch):
    """Autocast must not narrow the wide fallback GEMM back to FP16.

    CPU autocast narrows an FP32 matmul exactly like the CUDA path, so the
    guard is required on every device that the wide branch can run on.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((256, 256), dtype=torch.bfloat16)
    weight[0, 0] = 65536.0
    linear = NF12Linear(bits=12, in_features=256, out_features=256, bias=False)
    linear.load_quant_result(quantize_nf12_weight(weight))
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.zeros((1, 256), dtype=torch.float16, device=device)
    x[0, 0] = 2.0**-16
    oracle = (x.double() @ weight.double().to(device).t()).to(torch.float16)
    with torch.autocast(device_type=device, dtype=torch.float16), torch.inference_mode():
        actual = linear(x)

    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, oracle)
    assert "weight" not in linear.state_dict()


@pytest.mark.parametrize("device", _GPU_OR_CPU)
@pytest.mark.parametrize(
    "activation_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"]
)
def test_linear_fallback_preserves_bf16_range_for_lossless_activation_under_autocast(
    device, activation_dtype, monkeypatch
):
    """A lossless activation is not enough when the autocast context narrows.

    `bfloat16` and `float32` can hold every BF16 weight, but an FP16 autocast
    context rewrites the GEMM operands to FP16 before the product. The narrow
    branch must therefore widen when the autocast dtype cannot hold the weight
    range, not only when the activation dtype cannot.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((256, 256), dtype=torch.bfloat16)
    weight[0, 0] = 65536.0
    linear = NF12Linear(bits=12, in_features=256, out_features=256, bias=False)
    linear.load_quant_result(quantize_nf12_weight(weight))
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.zeros((1, 256), dtype=activation_dtype, device=device)
    x[0, 0] = 2.0**-16
    oracle = (x.double() @ weight.double().to(device).t()).to(activation_dtype)
    assert torch.isfinite(oracle).all()
    assert oracle.flatten()[0].item() == 1.0

    with torch.autocast(device_type=device, dtype=torch.float16), torch.inference_mode():
        actual = linear(x)

    assert actual.dtype == activation_dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, oracle)
    assert "weight" not in linear.state_dict()


@pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float32])
def test_nf12_cpu_recomputes_nonfinite_reduction_before_final_rounding(activation_dtype):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros(16, 64, dtype=torch.bfloat16)
    weight[:, 0] = torch.finfo(weight.dtype).max
    weight[:, 1] = -torch.finfo(weight.dtype).max
    # The tail is separated from the extreme terms by 34 binary digits,
    # so even a reassociated FP64 reduction retains it exactly.
    weight[:, 2] = 2.0 ** 95
    module = NF12Linear(bits=12, in_features=64, out_features=16, bias=False).eval()
    module.load_quant_result(quantize_nf12_weight(weight))
    x = torch.ones(2, 64, dtype=activation_dtype)
    x[0, :2] = 2.0
    x[1, :2] = 0.0
    expected = (x.double()[:, :2] @ weight.double()[:, :2].T) + x.double()[:, 2:3] * weight[0, 2].double()
    with torch.inference_mode():
        actual = module(x)
        assert torch.equal(module.dequantize_weight(dtype=torch.float32), weight.float())
    torch.testing.assert_close(actual, expected.to(x.dtype), rtol=0, atol=0)

@pytest.mark.parametrize("device", _GPU_OR_CPU)
def test_linear_fallback_keeps_float64_activation_precision(device, monkeypatch):
    """A float64 activation must not have its product rounded down to float32.

    `float64` is outside `CONSTRAINTS.dtypes`, but a caller that already holds
    float64 activations expects the fallback to stay in float64. The lossless
    predicate therefore admits float64 so the decoded weight is not narrowed to
    float32 before the product.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(0)
    weight = (torch.randn((256, 256), dtype=torch.float32) * 1e-3).to(torch.bfloat16)
    linear = NF12Linear(bits=12, in_features=256, out_features=256, bias=False)
    linear.load_quant_result(quantize_nf12_weight(weight))
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.randn((4, 256), dtype=torch.float64, device=device) * 1e-3
    oracle = x @ weight.double().to(device).t()

    with torch.inference_mode():
        actual = linear(x)

    assert actual.dtype == torch.float64
    if device == "cpu":
        # CPU deliberately decodes and multiplies in FP32 for every activation
        # dtype, so only the accelerator must stay bitwise exact in float64.
        torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=1e-9)
    else:
        assert torch.equal(actual, oracle)


@pytest.mark.parametrize("device", _GPU_OR_CPU)
def test_linear_fallback_keeps_float64_multiply_wide_for_mixed_bias(device, monkeypatch):
    """A float64 activation stays float64 in the wide GEMM, including the bias.

    The wide branch used to cast ``x`` with ``.float()`` before the product, so
    a float64 activation silently re-entered the GEMM as float32 and rounded
    every partial sum. The bias is also sent to the scratch dtype rather than
    ``.float()``, so a float64 bias is not narrowed by the epilogue. Bitwise
    equality with the float64 oracle is the contract on an accelerator; CPU
    keeps its documented FP32 decode.
    """
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(1)
    weight = (torch.randn((256, 256), dtype=torch.float32) * 1e-3).to(torch.bfloat16)
    bias = torch.randn(256, dtype=torch.bfloat16) * 1e-3
    linear = NF12Linear(bits=12, in_features=256, out_features=256, bias=True)
    linear.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    linear = linear.to(device)
    monkeypatch.setattr(linear, "_native_forward", lambda x, bias: None)

    x = torch.randn((4, 256), dtype=torch.float64, device=device) * 1e-3
    oracle = x @ weight.double().to(device).t() + bias.double().to(device)

    with torch.inference_mode():
        actual = linear(x)

    assert actual.dtype == torch.float64
    # Bitwise for the accelerator; CPU keeps its documented FP32 decode.
    if device == "cpu":
        torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=1e-9)
    else:
        assert torch.equal(actual, oracle)
        assert "weight" not in linear.state_dict()


def test_forward_on_meta_applies_the_adapter_exactly_once():
    """The metadata and zero-row branches each apply the adapter once.

    The meta and zero-row branches are separate; the zero-row case runs on a
    real device so it cannot be satisfied by the meta branch alone.
    """

    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    calls = []

    class CountingAdapter:
        def apply(self, x, out):
            calls.append(
                (tuple(x.shape), tuple(out.shape), out.dtype, out.device.type)
            )
            return out

    with torch.device("meta"):
        meta_linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=False)
    meta_linear.adapter = CountingAdapter()

    meta_out = meta_linear(
        torch.zeros((2, 3, 64), dtype=torch.bfloat16, device="meta")
    )
    assert meta_out.shape == (2, 3, 16)
    assert meta_out.device.type == "meta"
    assert meta_out.dtype == torch.bfloat16
    assert calls == [((6, 64), (6, 16), torch.bfloat16, "meta")], calls

    calls.clear()
    linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=False)
    linear.load_quant_result(quantize_nf12_weight(torch.zeros((16, 64), dtype=torch.bfloat16)))
    linear.adapter = CountingAdapter()

    out = linear(torch.zeros((0, 64), dtype=torch.bfloat16))
    assert out.shape == (0, 16)
    assert calls == [((0, 64), (0, 16), torch.bfloat16, "cpu")], calls


@pytest.mark.parametrize("bound", [False, True], ids=["unbound", "bound"])
def test_forward_on_meta_with_lora_preserves_adapter_state(bound):
    from gptqmodel.adapter.adapter import Lora
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    dtype = torch.bfloat16
    lora_a = torch.ones((64, 1), dtype=dtype) if bound else None
    lora_b = torch.ones((1, 16), dtype=dtype) if bound else None
    linear = NF12Linear(
        bits=12, in_features=64, out_features=16,
        adapter=Lora(rank=1, lora_A=lora_a, lora_B=lora_b),
    )
    if bound:
        linear.load_quant_result(quantize_nf12_weight(torch.zeros((16, 64), dtype=dtype)))
    projections = (linear.adapter.lora_A, linear.adapter.lora_B)

    out = linear(torch.empty((2, 3, 64), device="meta", dtype=dtype))

    assert out.shape == (2, 3, 16)
    assert out.is_meta
    assert out.dtype == dtype
    assert linear.adapter.lora_A is projections[0]
    assert linear.adapter.lora_B is projections[1]
    assert linear.adapter._forward_dtype is None
    if bound:
        x = torch.ones((2, 3, 64), dtype=dtype)
        torch.testing.assert_close(linear(x), torch.full((2, 3, 16), 64, dtype=dtype))


@pytest.mark.parametrize(("in_features", "out_features"), [(0, 16), (64, 0)])
def test_forward_on_meta_with_lora_accepts_zero_width(in_features, out_features):
    from gptqmodel.adapter.adapter import Lora
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    with torch.device("meta"):
        linear = NF12Linear(
            bits=12, in_features=in_features, out_features=out_features,
            adapter=Lora(rank=1),
        )
        x = torch.empty((2, 3, in_features), dtype=torch.bfloat16)

    out = linear(x)

    assert out.shape == (2, 3, out_features)
    assert out.is_meta
    assert out.dtype == x.dtype


def test_forward_on_meta_with_online_rotation_returns_metadata_output():
    """A rotation-enabled meta shell must answer forward from metadata.

    The online Hadamard arm runs before the fallback, and its native operator
    has no meta kernel. Answering the meta case first keeps a rotation-enabled
    lazy-load shell from raising where a plain one already worked.
    """

    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    with torch.device("meta"):
        linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=False)
    linear.online_full_had = True
    x = torch.zeros((2, 3, 64), dtype=torch.bfloat16, device="meta")

    out = linear(x)

    assert out.shape == (2, 3, 16)
    assert out.device.type == "meta"
    assert out.dtype == torch.bfloat16
    assert "weight" not in linear.state_dict()


@pytest.mark.parametrize(
    ("activation_dtype", "bias_dtype"),
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_linear_fallback_adds_mixed_dtype_bias_before_rounding(
    activation_dtype, bias_dtype
):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.zeros((16, 64), dtype=torch.bfloat16)
    weight[0, 0] = -99840.0
    bias = torch.zeros(16, dtype=bias_dtype)
    bias[0] = 99840.0
    linear = NF12Linear(bits=12, in_features=64, out_features=16, bias=True)
    linear.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    x = torch.zeros((1, 64), dtype=activation_dtype)
    x[0, 0] = 1.0

    expected = (x.float() @ weight.float().t() + bias.float()).to(x.dtype)
    actual = linear(x)

    assert torch.equal(actual, expected)
    assert actual[0, 0].item() == 0.0
    assert linear.bias.dtype == bias_dtype


def test_module_fp32_dequantize_widens_without_a_bf16_matrix(monkeypatch):
    """FP32 consumers must decode and widen in one pass, bit for bit."""
    from gptqmodel.nn_modules.qlinear import nf12 as nf12_module
    from gptqmodel.quantization.nf12 import quantize_nf12_weight
    from gptqmodel.utils import nf12 as nf12_runtime

    native = torch.cuda.is_available() and nf12_runtime.available()
    weight = _adversarial_bits(32, 128, seed=17)
    if native:
        weight = weight.to("cuda")
    result = quantize_nf12_weight(weight)

    module = nf12_module.NF12Linear(bits=12, in_features=128, out_features=32)
    module.register_buffer("nf12_packed", result.packed)
    module.register_buffer("nf12_escapes", result.escapes)
    module.register_buffer("nf12_exp_base", torch.tensor([result.exp_base], dtype=torch.uint8))

    expected = weight.float()
    assert torch.equal(module.dequantize_weight(dtype=torch.float32).view(torch.int32),
                       expected.view(torch.int32))

    if not native or torch.version.hip is not None:
        return

    def fail_bf16_decode(*_args, **_kwargs):
        raise AssertionError("FP32 dequantize must not materialize a BF16 matrix")

    monkeypatch.setattr(nf12_runtime, "decode", fail_bf16_decode)
    fused = module.dequantize_weight(dtype=torch.float32)
    assert fused.dtype == torch.float32
    assert torch.equal(fused.view(torch.int32), expected.view(torch.int32))


def test_sub_fp32_fuses_the_widening_decode_with_the_difference(monkeypatch):
    """`sub_fp32` must equal `decode_fp32 - wq` without a source matrix."""
    from gptqmodel.utils import nf12 as nf12_runtime

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires the CUDA NF12 runtime")
    if not nf12_runtime.available():
        pytest.skip(f"NF12 runtime unavailable: {nf12_runtime.last_error()}")
    assert callable(getattr(torch.ops.nf12, "sub_fp32", None))

    weight = _adversarial_bits(64, 128, seed=23).to("cuda")
    packed, escapes, exp_base = nf12_runtime.encode(weight)
    wq = torch.randn((64, 128), device="cuda", dtype=torch.float32)

    fused = nf12_runtime.sub_fp32(packed, escapes, int(exp_base), wq)
    widened = nf12_runtime.decode_fp32(packed, escapes, int(exp_base))
    expected = widened - wq

    assert fused.dtype == torch.float32
    assert torch.equal(fused.view(torch.int32), expected.view(torch.int32))

    def fail_decode(*_args, **_kwargs):
        raise AssertionError("sub_fp32 must not materialize a source matrix")

    monkeypatch.setattr(nf12_runtime, "decode_fp32", fail_decode)
    monkeypatch.setattr(nf12_runtime, "decode", fail_decode)
    again = nf12_runtime.sub_fp32(packed, escapes, int(exp_base), wq)
    assert torch.equal(again.view(torch.int32), expected.view(torch.int32))


def test_hip_kernel_is_bit_exact_when_available():
    """RDNA4 HIP decode must reproduce every BF16 bit the Torch codec encodes."""
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an AMD ROCm device")
    from gptqmodel.utils import nf12_hip

    if not nf12_hip.prewarm_nf12_hip_extension():
        pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")

    for shape in [(16, 64), (256, 256), (1024, 512)]:
        weight = _adversarial_bits(*shape, seed=5)
        packed, escapes, exp_base = nf12_codec.encode(weight)
        decoded = nf12_hip.decode(
            packed.to("cuda"), escapes.to("cuda"), int(exp_base)
        ).cpu()
        assert torch.equal(decoded.view(torch.int16), weight.contiguous().view(torch.int16))


def test_hip_decode_fp32_is_bit_identical_to_decode_then_widen():
    """The HIP widening store must match BF16 decode followed by a cast."""
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an AMD ROCm device")
    from gptqmodel.utils import nf12_hip

    if not nf12_hip.prewarm_nf12_hip_extension():
        pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")

    for shape in [(16, 64), (256, 256), (1024, 512)]:
        weight = _adversarial_bits(*shape, seed=9).to("cuda")
        packed, escapes, exp_base = nf12_hip.encode(weight)
        fused = nf12_hip.decode_fp32(packed, escapes, int(exp_base))
        widened = nf12_hip.decode(packed, escapes, int(exp_base)).float()

        assert fused.dtype == torch.float32
        assert tuple(fused.shape) == shape
        assert torch.equal(fused.view(torch.int32), widened.view(torch.int32))
        # 0x8000 is the second edge value, so signed zero must survive.
        assert bool(torch.signbit(fused[0, 1]))


def test_hip_sub_fp32_is_bit_identical_to_decode_fp32_minus_wq():
    """The HIP fused subtract must match the widening decode minus ``wq``."""
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an AMD ROCm device")
    from gptqmodel.utils import nf12_hip

    if not nf12_hip.prewarm_nf12_hip_extension():
        pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")

    for shape in [(16, 64), (256, 256), (1024, 512)]:
        weight = _adversarial_bits(*shape, seed=31).to("cuda")
        packed, escapes, exp_base = nf12_hip.encode(weight)
        wq = torch.randn(shape, device="cuda", dtype=torch.float32)

        fused = nf12_hip.sub_fp32(packed, escapes, int(exp_base), wq)
        expected = nf12_hip.decode_fp32(packed, escapes, int(exp_base)) - wq

        assert fused.dtype == torch.float32
        assert tuple(fused.shape) == shape
        assert torch.equal(fused.view(torch.int32), expected.view(torch.int32))


def test_hip_wmma_uses_weight_device_when_current_device_differs():
    """WMMA dispatch and stream must follow the packed weight on multi-GPU HIP."""
    if torch.version.hip is None or torch.cuda.device_count() < 2:
        pytest.skip("requires at least two AMD ROCm devices")

    from gptqmodel.utils import nf12_hip

    wmma_devices = [
        index
        for index in range(torch.cuda.device_count())
        if getattr(torch.cuda.get_device_properties(index), "gcnArchName", "").split(":", 1)[0]
        in {"gfx1200", "gfx1201"}
    ]
    if len(wmma_devices) < 2:
        pytest.skip("requires two RDNA4 WMMA devices")
    target, other = wmma_devices[:2]
    with torch.cuda.device(target):
        if not nf12_hip.prewarm_nf12_hip_extension():
            pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")

    torch.manual_seed(17)
    weight = (torch.randn(256, 256) * 0.02).to(torch.bfloat16)
    x = (torch.randn(16, 256) * 0.05).to(torch.bfloat16)
    bias = (torch.randn(256) * 0.1).to(torch.bfloat16)
    packed, escapes, exp_base = nf12_codec.encode(weight)
    expected = (x.float() @ weight.float().t() + bias.float()).to(torch.bfloat16)
    target_device = torch.device(f"cuda:{target}")
    x = x.to(target_device)
    packed = packed.to(target_device)
    escapes = escapes.to(target_device)
    bias = bias.to(target_device)
    torch.cuda.synchronize(target_device)
    with torch.cuda.device(other):
        actual = nf12_hip.linear(x, packed, escapes, exp_base, bias)
        assert torch.cuda.current_device() == other

    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=2e-3, atol=2e-3)


def test_hip_split_k_calls_on_distinct_streams_keep_their_own_workspace():
    """In-flight split-K calls must not overwrite each other's FP32 partials."""
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires an AMD ROCm device")

    from gptqmodel.utils import nf12_hip

    device = torch.device("cuda", torch.cuda.current_device())
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":", 1)[0]
    if arch not in {"gfx1200", "gfx1201"}:
        pytest.skip("requires an RDNA4 WMMA device")
    if not nf12_hip.prewarm_nf12_hip_extension():
        pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")

    torch.manual_seed(23)
    # N=512 launches four CTAs, so the current RDNA4 planner uses eight K
    # splits and allocates the partial planes exercised by this test.
    weight = (torch.randn(512, 512) * 0.02).to(torch.bfloat16)
    x_a = (torch.randn(32, 512) * 0.05).to(torch.bfloat16)
    x_b = (torch.randn(32, 512) * 0.05).to(torch.bfloat16)
    packed, escapes, exp_base = nf12_codec.encode(weight)
    expected_a = (x_a.float() @ weight.float().t()).to(torch.bfloat16)
    expected_b = (x_b.float() @ weight.float().t()).to(torch.bfloat16)
    packed = packed.to(device)
    escapes = escapes.to(device)
    x_a = x_a.to(device)
    x_b = x_b.to(device)
    torch.cuda.synchronize(device)
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)

    for _ in range(4):
        with torch.cuda.stream(stream_a):
            actual_a = nf12_hip.linear(x_a, packed, escapes, exp_base)
        with torch.cuda.stream(stream_b):
            actual_b = nf12_hip.linear(x_b, packed, escapes, exp_base)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(actual_a.cpu().float(), expected_a.float(), rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(actual_b.cpu().float(), expected_b.float(), rtol=2e-3, atol=2e-3)


def _hip_runtime_or_skip():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an AMD ROCm device")
    from gptqmodel.utils import nf12_hip

    if not nf12_hip.prewarm_nf12_hip_extension():
        pytest.skip(f"NF12 HIP kernel unavailable: {nf12_hip.last_error()}")
    return nf12_hip


def test_hip_linear_preserves_leading_dimensions():
    """A 3-D activation keeps its leading dims; only the last dim becomes N."""
    hip = _hip_runtime_or_skip()
    torch.manual_seed(7)
    n, k = 256, 256
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16).cuda()
    packed, escapes, exp_base = nf12_codec.encode(weight.cpu())
    packed, escapes = packed.cuda(), escapes.cuda()
    for shape in [(1, 8, k), (2, 8, k), (2, 32, k)]:
        x = (torch.randn(shape, device="cuda") * 0.05).to(torch.bfloat16)
        got = hip.linear(x, packed, escapes, int(exp_base))
        assert tuple(got.shape) == (*shape[:-1], n), shape
        expected = torch.nn.functional.linear(x, weight)
        torch.testing.assert_close(got.float(), expected.float(), rtol=2e-3, atol=2e-3)


def test_hip_linear_accepts_padded_activation_rows():
    """A sliced activation is a legal torch layout; the op normalizes it.

    The HIP kernels index contiguous rows, so forwarding a wider row stride
    silently read the wrong rows (3562/4096 elements out of tolerance at M=16).
    """
    hip = _hip_runtime_or_skip()
    torch.manual_seed(8)
    n, k = 256, 256
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16).cuda()
    packed, escapes, exp_base = nf12_codec.encode(weight.cpu())
    packed, escapes = packed.cuda(), escapes.cuda()
    storage = (torch.randn(64, k + 8, device="cuda") * 0.05).to(torch.bfloat16)
    for m in (2, 16, 64):
        x = storage[:m, :k]
        assert x.stride(0) == k + 8 and not x.is_contiguous()
        got = hip.linear(x, packed, escapes, int(exp_base))
        expected = torch.nn.functional.linear(x, weight)
        torch.testing.assert_close(got.float(), expected.float(), rtol=2e-3, atol=2e-3)


def test_hip_linear_preserves_finite_overflow_cancellation():
    """Finite BF16 operands may overflow FP32 before they cancel.

    ``+bf16_max`` and ``-bf16_max`` multiplied by 2 are finite in BF16 but
    overflow FP32. The packed dot keeps a wider intermediate and returns 0;
    a naive two-FMA gfx1250 fallback returned ``-inf``. The fallback must
    detect the non-finite intermediate and recompute in FP64.
    """
    hip = _hip_runtime_or_skip()
    weight = torch.zeros(16, 64, dtype=torch.bfloat16)
    weight[:, 0] = torch.finfo(torch.bfloat16).max
    weight[:, 1] = -torch.finfo(torch.bfloat16).max
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    x[:, :2] = 2

    packed, escapes, exp_base = nf12_codec.encode(weight)
    actual = hip.linear(x.cuda(), packed.cuda(), escapes.cuda(), int(exp_base))
    expected = x.double() @ weight.double().T

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=2e-3, atol=2e-3)


def test_nf12_module_preserves_leading_dimensions_on_hip():
    """The quant-linear module must not flatten a multi-dim activation."""
    _hip_runtime_or_skip()
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(9)
    n, k = 256, 256
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
    layer = NF12Linear(bits=12, in_features=k, out_features=n)
    layer.load_quant_result(quantize_nf12_weight(weight))
    layer = layer.cuda()
    for shape in [(1, 8, k), (2, 32, k)]:
        x = (torch.randn(shape, device="cuda") * 0.05).to(torch.bfloat16)
        got = layer(x)
        assert tuple(got.shape) == (*shape[:-1], n), shape


def test_compiled_decode_matches_eager_with_escapes():
    """A traced decode must reproduce escaped groups bit for bit.

    The compiled path selects escaped groups with a static-shape gather instead
    of ``bool(mask.any())`` / ``int(index.max())`` host reads. This pins the
    exact values on a checkpoint that actually has escape rows.
    """

    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(0)
    weight = (torch.randn(64, 128) * torch.logspace(-4, 4, 128)).to(torch.bfloat16)
    result = quantize_nf12_weight(weight)
    assert result.escapes.shape[0] > 0

    eager = nf12_codec.decode(
        result.packed, result.escapes, result.exp_base, weight.shape[0], weight.shape[1]
    )
    assert torch.equal(eager, weight)

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda packed, escapes: nf12_codec.decode(
            packed, escapes, result.exp_base, weight.shape[0], weight.shape[1]
        ),
        fullgraph=True,
        backend="inductor",
    )
    got = compiled(result.packed, result.escapes)
    assert torch.equal(got, eager)


@pytest.mark.parametrize("assign", [False, True])
def test_nf12_load_state_dict_resizes_only_the_variable_escape_table(assign):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    weight = torch.ones((16, 64), dtype=torch.bfloat16)
    empty = NF12Linear(bits=12, in_features=64, out_features=16)
    empty.load_quant_result(quantize_nf12_weight(weight, exp_base=60))
    assert empty.nf12_escapes.shape == (0, 8)

    escaped_weight = weight.clone()
    escaped_weight[0, :8] = 2.0**-60
    escaped_weight[1, :8] = 2.0**60
    escaped = NF12Linear(bits=12, in_features=64, out_features=16)
    escaped.load_quant_result(quantize_nf12_weight(escaped_weight, exp_base=54))
    assert escaped.nf12_escapes.shape[0] > 0

    target = NF12Linear(bits=12, in_features=64, out_features=16)
    for original, expected in [(empty, weight), (escaped, escaped_weight), (empty, weight)]:
        target.load_state_dict(original.state_dict(), assign=assign)
        target.post_init()
        assert target.nf12_escapes.shape == original.nf12_escapes.shape
        torch.testing.assert_close(target.dequantize_weight(), expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Bounded fallback decode scratch
# ---------------------------------------------------------------------------
class _PeakLiveBytes:
    """Peak live bytes of Torch op results, excluding inputs and buffers."""

    def __init__(self, ignore=()):
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Mode(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self._refs = {}
                self.peak = 0
                self._ignore = {
                    tensor.untyped_storage().data_ptr()
                    for tensor in ignore
                    if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
                }

            def _clean(self):
                dead = [
                    ptr for ptr, (ref, _) in self._refs.items() if ref() is None
                ]
                for ptr in dead:
                    del self._refs[ptr]

            def _live(self):
                self._clean()
                return sum(size for _, size in self._refs.values())

            def _track(self, result):
                if isinstance(result, torch.Tensor):
                    items = [result]
                elif isinstance(result, (tuple, list)):
                    items = [
                        item for item in result if isinstance(item, torch.Tensor)
                    ]
                else:
                    items = []
                self._clean()
                for tensor in items:
                    if tensor.numel() == 0:
                        continue
                    storage = tensor.untyped_storage()
                    ptr = storage.data_ptr()
                    if ptr in self._refs or ptr in self._ignore:
                        continue
                    self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
                self.peak = max(self.peak, self._live())

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                self._track(result)
                return result

        self._mode = _Mode()
        self.peak = 0

    def __enter__(self):
        self._mode.__enter__()
        return self

    def __exit__(self, *args):
        self.peak = self._mode.peak
        return self._mode.__exit__(*args)


@pytest.mark.parametrize("exp_base", [None, 60])
def test_nf12_encode_bounds_group_scratch_and_preserves_escape_indices(exp_base):
    # Alternate native and escaped groups, crossing the one-byte index boundary.
    raw = torch.full((1024, 8), 0x3FFF, dtype=torch.int16)
    raw[1::2, 1] = -16513  # The second sign bit must not set the first.
    raw[::2] = -1
    weight = nf12_codec.from_groups(raw, 64, 128).view(torch.bfloat16)
    with _PeakLiveBytes(ignore=(weight,)) as probe:
        packed, escapes, base = nf12_codec.encode(weight, exp_base=exp_base)
    assert torch.equal(escapes, raw[::2])
    decoded = nf12_codec.decode(packed, escapes, base)
    assert torch.equal(decoded.view(torch.int16), weight.view(torch.int16))
    assert probe.peak <= 12 * weight.numel(), probe.peak


def test_nf12_rowmajor_pack_bounds_scratch_and_preserves_lane_order():
    # One full slab plus a tail. Exponents 126 and 127 both encode offset 3
    # above base 60, giving the positive pair metadata byte 0x1b.
    low = torch.arange(528 * 128).reshape(528, 128).to(torch.uint8)
    weight = (low.to(torch.int16) | 0x3F00).view(torch.bfloat16)
    packed, escapes, base = nf12_codec.encode(weight, exp_base=60)
    with _PeakLiveBytes(ignore=(packed, escapes)) as probe:
        result, records = nf12_codec.rowmajor_pack_cpu(packed, escapes, base)
    assert records.numel() == 0
    blocks = result.view(528, 2, 96)
    assert (blocks[..., :32] == 0x1B).all()
    expected = low.view(528, 2, 4, 2, 4, 2).transpose(-3, -2).reshape(528, 2, 64)
    assert torch.equal(blocks[..., 32:], expected)
    assert probe.peak <= 3 * packed.numel()


def _peak_bytes(module, x):
    with torch.inference_mode():
        for _ in range(2):
            module(x)
    with torch.inference_mode(), _PeakLiveBytes(
        ignore=(x, *module.buffers())
    ) as probe:
        out = module(x)
    return probe.peak, out


def test_fallback_tiled_scratch_is_bounded_and_matches_oracle():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(0)
    n, k, m = 2048, 4096, 4
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
    bias = (torch.randn(n) * 0.1).to(torch.bfloat16)
    module = NF12Linear(bits=12, in_features=k, out_features=n, bias=True)
    module.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    x = (torch.randn(m, k) * 0.05).to(torch.bfloat16)

    peak, out = _peak_bytes(module, x)

    # The full FP32 decode peaks at 76 MiB on this shape; two 16 MiB-budget
    # tiles hold 38 MiB. The bound is below the old full-weight peak.
    assert peak < 48 * 1024 * 1024, f"fallback held {peak / 1024**2:.2f} MiB"
    expected = (x.double() @ weight.double().T + bias.double()).to(torch.bfloat16)
    assert _drift(out, expected)["violations"] == 0
    with torch.inference_mode():
        repeated = module(x)
    assert torch.equal(out, repeated)
    assert "weight" not in module.state_dict()
    assert set(module._buffers) == {
        "nf12_packed",
        "nf12_escapes",
        "nf12_exp_base",
        "bias",
    }


def test_fallback_tiled_real_fixture_matches_oracle(monkeypatch):
    from pathlib import Path

    from safetensors.torch import load_file

    import gptqmodel.nn_modules.qlinear.nf12 as nf12_module
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    fixture = (
        Path(__file__).parent
        / "fixtures"
        / "cleanroom"
        / "iquest_q1"
        / "weights.safetensors"
    )
    weight = load_file(str(fixture))["lm_head.weight"]
    assert weight.shape == (64, 256)
    # Force multiple 16-row tiles on this real layer.
    monkeypatch.setattr(nf12_module, "_NF12_FALLBACK_TILE_BYTES", 4096)
    module = NF12Linear(bits=12, in_features=256, out_features=64, bias=False)
    module.load_quant_result(quantize_nf12_weight(weight))
    x = (torch.randn(3, 256) * 0.1).to(torch.bfloat16)

    with torch.inference_mode():
        out = module(x)
    expected = (x.double() @ weight.double().T).to(torch.bfloat16)
    assert _drift(out, expected)["violations"] == 0
    assert module._fallback_tile_rows(torch.float32) == 16


def test_fallback_tiled_escape_rows_match_full_decode(monkeypatch):
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    torch.manual_seed(4)
    weight = (torch.randn(64, 128) * torch.logspace(-4, 4, 128)).to(torch.bfloat16)
    result = quantize_nf12_weight(weight)
    assert result.escapes.shape[0] > 0
    import gptqmodel.nn_modules.qlinear.nf12 as nf12_module

    monkeypatch.setattr(nf12_module, "_NF12_FALLBACK_TILE_BYTES", 4096)
    module = NF12Linear(bits=12, in_features=128, out_features=64, bias=False)
    module.load_quant_result(result)
    x = (torch.randn(2, 128) * 0.05).to(torch.bfloat16)

    with torch.inference_mode():
        out = module(x)
    expected = (x.double() @ weight.double().T).to(torch.bfloat16)
    assert _drift(out, expected)["violations"] == 0
    assert module._fallback_tile_rows(torch.float32) == 16


@pytest.mark.parametrize("compiled", [False, True])
def test_fallback_tiled_cpu_retry_matches_full_weight_semantics(monkeypatch, compiled):
    """A non-finite tile retries the whole output in FP64, like the old path."""

    import gptqmodel.nn_modules.qlinear.nf12 as nf12_module
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    monkeypatch.setattr(nf12_module, "_NF12_FALLBACK_TILE_BYTES", 4096)
    torch.manual_seed(7)
    weight = torch.zeros(32, 64, dtype=torch.bfloat16)
    # Tile 0 overflows FP32; tile 1 stays in range.
    weight[:16, 0] = torch.finfo(torch.bfloat16).max
    weight[:16, 1] = -torch.finfo(torch.bfloat16).max
    weight[16:, :] = (torch.randn(16, 64) * 0.05).to(torch.bfloat16) * (
        torch.arange(16, dtype=torch.float32).view(-1, 1) / 16
    ).to(torch.bfloat16)
    module = NF12Linear(bits=12, in_features=64, out_features=32, bias=False)
    module.load_quant_result(quantize_nf12_weight(weight))
    module.post_init()
    x = torch.randn(3, 64, dtype=torch.float32)
    x[0, :2] = 2.0
    x[1, :2] = 0.0
    x[2, :2] = -2.0

    with torch.inference_mode():
        forward = torch.compile(module, backend="eager", fullgraph=True) if compiled else module
        out = forward(x)
    expected = (x.double() @ weight.double().T).to(torch.float32)
    assert torch.equal(out, expected)
    assert module._fallback_tile_rows(torch.float32) == 16


def test_fallback_tiled_grad_mode_matches_full_path(monkeypatch):
    import gptqmodel.nn_modules.qlinear.nf12 as nf12_module
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    monkeypatch.setattr(nf12_module, "_NF12_FALLBACK_TILE_BYTES", 4096)
    torch.manual_seed(11)
    weight = (torch.randn(32, 64) * 0.05).to(torch.bfloat16)
    bias = (torch.randn(32) * 0.1).to(torch.bfloat16)
    module = NF12Linear(bits=12, in_features=64, out_features=32, bias=True)
    module.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    x0 = (torch.randn(2, 64) * 0.1).to(torch.bfloat16)

    reference_x = x0.clone().requires_grad_(True)
    reference = (
        reference_x.float() @ weight.float().T + bias.float()
    ).to(torch.bfloat16)
    reference.sum().backward()

    x = x0.clone().requires_grad_(True)
    out = module(x)
    out.sum().backward()

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=2e-3, atol=2e-3)


def test_fallback_tile_rows_and_cpu_dispatch_boundaries():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    large = NF12Linear(
        bits=12, in_features=4096, out_features=11008, register_buffers=False
    )
    assert large._fallback_tile_rows(torch.float32) == 1024
    assert large._fallback_tile_rows(torch.float64) == 512
    assert large._fallback_tile_rows(torch.bfloat16) == 2048
    assert large._fallback_tile_rows(torch.bfloat16) % 16 == 0

    x64 = torch.empty((64, 4096), dtype=torch.bfloat16)
    x128 = torch.empty((128, 4096), dtype=torch.bfloat16)
    # CPU tiles every batch size when the full weight exceeds the tile budget.
    assert large._fallback_should_tile(
        x64, torch.float32, large._fallback_tile_rows(torch.float32)
    )
    assert large._fallback_should_tile(
        x128, torch.float32, large._fallback_tile_rows(torch.float32)
    )
    # A single-tile layer keeps the original full-weight path.
    small = NF12Linear(
        bits=12, in_features=4096, out_features=1024, register_buffers=False
    )
    assert not small._fallback_should_tile(
        x64, torch.float32, small._fallback_tile_rows(torch.float32)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_fallback_accelerator_dispatch_boundaries():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    large = NF12Linear(
        bits=12, in_features=4096, out_features=11008, register_buffers=False
    )
    compute_dtype = torch.float32
    tile_rows = large._fallback_tile_rows(compute_dtype)
    x64 = torch.empty((64, 4096), device="cuda", dtype=torch.bfloat16)
    x128 = torch.empty((128, 4096), device="cuda", dtype=torch.bfloat16)
    assert large._fallback_should_tile(x64, compute_dtype, tile_rows)
    assert not large._fallback_should_tile(x128, compute_dtype, tile_rows)
    # Narrow compute dtype decodes 86 MiB here, below the 96 MiB threshold.
    bf16_tile_rows = large._fallback_tile_rows(torch.bfloat16)
    assert not large._fallback_should_tile(
        x64, torch.bfloat16, bf16_tile_rows
    )

    medium = NF12Linear(
        bits=12, in_features=4096, out_features=4096, register_buffers=False
    )
    assert not medium._fallback_should_tile(
        x64, compute_dtype, medium._fallback_tile_rows(compute_dtype)
    )
    huge = NF12Linear(
        bits=12, in_features=4096, out_features=16384, register_buffers=False
    )
    assert huge._fallback_should_tile(x64, compute_dtype, 1024)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    "activation_dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"]
)
def test_fallback_tiled_gpu_matches_fp64_oracle(monkeypatch, activation_dtype):
    import gptqmodel.nn_modules.qlinear.nf12 as nf12_module
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
    from gptqmodel.quantization.nf12 import quantize_nf12_weight

    monkeypatch.setattr(nf12_module, "_NF12_FALLBACK_TILE_BYTES", 4096)
    monkeypatch.setattr(nf12_module, "_NF12_ACCEL_TILE_MIN_WEIGHT_BYTES", 1)
    torch.manual_seed(13)
    n, k = 64, 256
    weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
    bias = (torch.randn(n) * 0.1).to(torch.bfloat16)
    module = NF12Linear(bits=12, in_features=k, out_features=n, bias=True)
    module.load_quant_result(quantize_nf12_weight(weight), bias=bias)
    module = module.cuda()
    x = (torch.randn(4, k) * 0.05).to(device="cuda", dtype=activation_dtype)

    with torch.inference_mode():
        out = module(x)
    expected = (
        x.double() @ weight.double().cuda().T + bias.double().cuda()
    ).to(activation_dtype)
    assert out.dtype == activation_dtype
    assert _drift(out, expected)["violations"] == 0
    assert module._fallback_tile_rows(torch.float32) == 16


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_nf12_logical_negative_roundtrip(device):
    weight = torch._neg_view(_adversarial_bits(32, 128).to(device))
    expected = weight.resolve_neg()
    packed, escapes, base = nf12_codec.encode(weight)
    assert base == nf12_codec.choose_exp_base(expected)
    assert torch.equal(nf12_codec.escape_counts_all_bases(weight), nf12_codec.escape_counts_all_bases(expected))
    decoded = nf12_codec.decode(packed, escapes, base)
    assert torch.equal(decoded.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(nf12_codec.pack_bf16t(weight), nf12_codec.pack_bf16t(expected))


def test_nf12_decode_bounds_word_scratch_and_preserves_bits():
    # Alternating signs and every low byte, with a sparse escape per row.
    raw = torch.arange(256, dtype=torch.int16).repeat(128, 1)
    raw.bitwise_or_(0x3F00)
    raw[1::2].bitwise_or_(-32768)
    raw[:, 0] = -1
    packed, escapes, base = nf12_codec.encode(raw.view(torch.bfloat16), exp_base=60)
    assert 0 < escapes.numel() < raw.numel() // 8
    with _PeakLiveBytes(ignore=(packed, escapes)) as probe:
        result = nf12_codec.decode(packed, escapes, base)
    assert torch.equal(result.view(torch.int16), raw)
    assert probe.peak <= 8 * raw.numel(), probe.peak


def test_nf12_dense_escape_scratch_preserves_multibyte_ids():
    # Force every group to escape, crossing both the 8- and 16-bit ID boundaries.
    weight = torch.zeros((528, 1024), dtype=torch.bfloat16)
    with _PeakLiveBytes(ignore=(weight,)) as probe:
        groups, escapes = nf12_codec.group_bytes(weight, exp_base=60)
    count = weight.numel() // 8
    assert escapes.shape == (count, 8)
    assert not escapes.count_nonzero()
    expected = torch.zeros_like(groups)
    for byte in range(4):
        expected[:, 4 + byte] = (torch.arange(count) >> (8 * byte)) & 255
    assert torch.equal(groups, expected)
    assert probe.peak <= 12 * weight.numel(), probe.peak


@pytest.mark.parametrize("layout", ["transpose", "step"])
def test_nf12_strided_encode_releases_contiguous_copy(layout):
    storage = torch.ones((512, 512), dtype=torch.bfloat16)
    weight = storage.t() if layout == "transpose" else storage[:, 1::2]
    weight[:, 4::8] = -1
    assert not weight.is_contiguous()
    expected = nf12_codec.encode(weight.contiguous())
    with _PeakLiveBytes(ignore=(weight,)) as probe:
        packed, escapes, base = nf12_codec.encode(weight)
    assert base == expected[2]
    assert torch.equal(packed, expected[0])
    assert torch.equal(escapes, expected[1])
    assert probe.peak < 10 * weight.numel(), probe.peak
