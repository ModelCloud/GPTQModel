# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import weakref
from contextlib import nullcontext
from functools import partial

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.quantization.dtype import available_float8_dtype_names
from tests.fp8_test_utils import pack_fp8_module, quantize_fp8_weight


def _available_fp8_quant_formats():
    return [fmt for fmt in available_float8_dtype_names() if fmt != "float8_e8m0fnu"]


def _make_fp8_kernel(*, in_features: int = 64, out_features: int = 64) -> fp8_module.TorchFP8Linear:
    torch.manual_seed(3)
    linear = nn.Linear(in_features, out_features, bias=True).eval()
    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int32,
        format="float8_e4m3fn",
        weight_scale_method="row",
        weight_block_size=None,
        register_buffers=False,
    )
    pack_fp8_module(kernel, linear)
    return kernel.eval()


def _narrows_weight(kernel: fp8_module.TorchFP8Linear, x: torch.Tensor) -> bool:
    """Whether this forward narrows the decoded weight before the matmul.

    The #5173 lean epilogue keeps the exact FP8 codes and moves the scale into
    an FP32 output epilogue. It is always available on CUDA, and on a HIP build
    only when the measured native FP8 cast is bit-exact (#5429). Every other
    HIP build keeps the dequantize -> narrow -> matmul path, and block scales
    always decode here, so the oracle follows the module's own gate instead of
    assuming the accelerator family. A payload that is not range-safe for the
    activation dtype keeps the FP32 wide dequant, which does not narrow.
    """

    if kernel.weight_scale_method == "block":
        return True
    if kernel._lean_epilogue_eligible(x):
        return False
    return kernel._native_gemm_eligible(x)


def _weight_only_oracle(
    kernel: fp8_module.TorchFP8Linear,
    x: torch.Tensor,
    *,
    narrow: bool | None = None,
) -> torch.Tensor:
    """Decode the packed FP8 payload with independent FP64 arithmetic.

    This does not call ``dequantize_weight`` or any other code under test.
    For range-safe row/tensor scales the native W8A16 GEMM casts the exact FP8
    codes and applies the scale to an FP32 output (#5146), so the oracle keeps
    the decoded weight un-narrowed. Block scales still divide the exact codes
    into the activation dtype (FP32 opmath, one rounding), so that oracle keeps
    the same weight narrowing as the kernel.

    ``narrow`` follows the forward path instead of the accelerator family: the
    dequantize-then-matmul path rounds the decoded weight into the activation
    dtype, while the lean epilogue keeps the exact codes. A HIP build whose
    native FP8 cast probe rejects the device keeps the narrowing path (#5325
    B3), so the default asks the module's gate.
    """

    if narrow is None:
        narrow = _narrows_weight(kernel, x)

    codes = kernel.weight.to(torch.float64)
    scale = kernel.weight_scale_inv.to(torch.float64)

    def apply_scale(weight: torch.Tensor, scale_tensor: torch.Tensor) -> torch.Tensor:
        if kernel.weight_scale_semantics == "multiplier":
            return weight * scale_tensor
        return weight / scale_tensor

    if kernel.weight_scale_method == "tensor":
        decoded = apply_scale(codes, scale)
    elif kernel.weight_scale_method == "row":
        decoded = apply_scale(codes, scale.reshape(-1, 1))
    else:
        block_rows, block_cols = kernel.weight_block_size
        decoded = apply_scale(
            codes.reshape(
                kernel.out_features // block_rows,
                block_rows,
                kernel.in_features // block_cols,
                block_cols,
            ),
            scale[:, None, :, None],
        ).reshape(kernel.out_features, kernel.in_features)

    if narrow:
        decoded = decoded.to(x.dtype).to(torch.float64)
    output = x.to(torch.float64) @ decoded.t()
    if kernel.bias is not None:
        output = output + kernel.bias.to(torch.float64)
    return output


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA FP8 scaled matmul required",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("prefix", [(2,), (2, 3)])
def test_fp8_empty_cuda_forward_preserves_scaled_mm_for_later_tokens(monkeypatch, dtype, biased, prefix):
    linear = nn.Linear(64, 64, bias=biased).eval()
    module = fp8_module.TorchFP8Linear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=64, out_features=64, bias=biased,
        format="float8_e4m3fn", weight_scale_method="tensor",
        activation_quant_method="per_token",
    )
    pack_fp8_module(module, linear)
    module = module.eval().to(device="cuda")
    x = torch.randn(*prefix, 64, device="cuda", dtype=dtype)
    empty = x[:0]
    x_flat = x.reshape(-1, 64)
    if not module._can_use_scaled_mm(x_flat):
        pytest.skip("Native FP8 scaled matmul unavailable on this GPU")
    try:
        module._forward_scaled_mm(x_flat)
    except Exception as exc:
        pytest.skip(f"Native FP8 scaled matmul unavailable: {exc}")

    native_calls = []
    dequant_refs = []
    native_forward = module._forward_scaled_mm
    dequantize_weight = module.dequantize_weight

    def counted_native(tensor):
        native_calls.append(tuple(tensor.shape))
        return native_forward(tensor)

    def tracked_dequant(*args, **kwargs):
        weight = dequantize_weight(*args, **kwargs)
        dequant_refs.append(weakref.ref(weight))
        return weight

    monkeypatch.setattr(module, "_forward_scaled_mm", counted_native)
    monkeypatch.setattr(module, "dequantize_weight", tracked_dequant)
    with torch.inference_mode():
        empty_output = module(empty)
        assert empty_output.shape == empty.shape[:-1] + (64,)
        assert empty_output.dtype == dtype
        assert not module._scaled_mm_hard_disabled
        assert native_calls == []
        assert all(ref() is None for ref in dequant_refs)

        output = module(x)
        assert output.shape == x.shape
        assert output.dtype == dtype
        assert torch.isfinite(output).all()
        assert native_calls == [tuple(x_flat.shape)]
        assert not module._scaled_mm_hard_disabled


@pytest.mark.parametrize("fmt", _available_fp8_quant_formats())
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row", "block"])
def test_fp8_pack_matches_reference_quantizer(fmt: str, weight_scale_method: str):
    torch.manual_seed(0)
    linear = nn.Linear(64, 64, bias=True).eval()
    block_size = (16, 16) if weight_scale_method == "block" else None

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=64,
        bias=True,
        pack_dtype=torch.int32,
        format=fmt,
        weight_scale_method=weight_scale_method,
        weight_block_size=block_size,
        register_buffers=False,
    )
    pack_fp8_module(kernel, linear)

    expected_weight, expected_scale_inv = quantize_fp8_weight(
        linear.weight.detach().to(torch.float32),
        format=fmt,
        weight_scale_method=weight_scale_method,
        weight_block_size=block_size,
    )

    assert torch.equal(kernel.weight, expected_weight)
    assert torch.equal(kernel.weight_scale_inv, expected_scale_inv)


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="float8_e8m0fnu unavailable")
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row", "block"])
def test_fp8_pack_rejects_e8m0fnu(weight_scale_method: str):
    linear = nn.Linear(64, 64, bias=True).eval()
    block_size = (16, 16) if weight_scale_method == "block" else None

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=64,
        bias=True,
        pack_dtype=torch.int32,
        format="float8_e8m0fnu",
        weight_scale_method=weight_scale_method,
        weight_block_size=block_size,
        register_buffers=False,
    )

    with pytest.raises(ValueError, match="dequantization of existing checkpoints"):
        pack_fp8_module(kernel, linear)


@pytest.mark.parametrize("fmt", _available_fp8_quant_formats())
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row", "block"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))])
def test_fp8_forward_matches_dequantized_reference(fmt: str, weight_scale_method: str, device: str):
    torch.manual_seed(1)
    linear = nn.Linear(64, 64, bias=True).eval()
    block_size = (16, 16) if weight_scale_method == "block" else None

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=64,
        bias=True,
        pack_dtype=torch.int32,
        format=fmt,
        weight_scale_method=weight_scale_method,
        weight_block_size=block_size,
        register_buffers=False,
    )
    pack_fp8_module(kernel, linear)
    kernel = kernel.to(device=device).eval()

    x_dtype = torch.float32 if device == "cpu" else torch.float16
    x = torch.randn(5, 64, device=device, dtype=x_dtype)

    with torch.inference_mode():
        out = kernel(x)
        if device == "cuda":
            # The shipped default is W8A16: it must not quantize activations.
            assert not kernel._can_use_scaled_mm(x.reshape(-1, 64))
        expected = torch.matmul(
            x,
            kernel.dequantize_weight(device=device, dtype=x_dtype),
        )
        if kernel.bias is not None:
            expected = expected + kernel.bias.to(device=device, dtype=x_dtype)

    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


def _packed_gpu_kernel(
    *,
    fmt: str = "float8_e4m3fn",
    weight_scale_method: str = "tensor",
    weight_scale_semantics: str = "inverse",
    bias: bool = True,
    activation_quant_method: str | None = None,
) -> fp8_module.TorchFP8Linear:
    torch.manual_seed(3)
    linear = nn.Linear(64, 64, bias=bias).eval()
    block_size = (16, 16) if weight_scale_method == "block" else None
    kwargs = {}
    if activation_quant_method is not None:
        kwargs["activation_quant_method"] = activation_quant_method
    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=64,
        bias=bias,
        pack_dtype=torch.int32,
        format=fmt,
        weight_scale_method=weight_scale_method,
        weight_block_size=block_size,
        weight_scale_semantics=weight_scale_semantics,
        register_buffers=False,
        **kwargs,
    )
    pack_fp8_module(kernel, linear)
    return kernel.eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row", "block"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_default_forward_is_w8a16(fmt: str, weight_scale_method: str, dtype: torch.dtype):
    """The shipped default must dequantize the weight and keep activations wide."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 arithmetic unavailable on this device")

    kernel = _packed_gpu_kernel(fmt=fmt, weight_scale_method=weight_scale_method).to("cuda")
    x = torch.randn(5, 64, device="cuda", dtype=dtype)

    # No activation quantization unless it was explicitly requested.
    assert not kernel._can_use_scaled_mm(x)

    with torch.inference_mode():
        out = kernel(x)

    oracle = _weight_only_oracle(kernel, x)
    assert out.dtype == dtype
    # The oracle follows the module's own path. The lean epilogue keeps the
    # weight un-narrowed; the dequantize -> narrow -> matmul path (the only
    # path on a HIP build whose native cast probe rejects the device, #5325
    # B3) rounds it into the activation dtype first. With the weight narrowing
    # matched, only the FP32-vs-FP64 reduction and the final output rounding
    # remain. Half a bf16 ulp at unity is 2^-9 ~= 2e-3, which is the bound
    # this tolerance allows; an oracle built from the other weight narrowing
    # differs by a full bf16 ulp (2^-8) and still fails here.
    torch.testing.assert_close(out, oracle.to(dtype), rtol=2e-3, atol=2e-3)


class _CPUWideMatmul(TorchDispatchMode):
    """Use the CPU FP32 GEMM for the accelerator-only wide-output overload."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.mm.dtype and len(args) == 3:
            left, right, out_dtype = args
            return torch.mm(left.to(out_dtype), right.to(out_dtype))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"))],
)
@pytest.mark.parametrize(
    "weight_scale_method,weight_scale_semantics,scale",
    [("row", "inverse", 512.0), ("tensor", "multiplier", 2.0**-9)],
    ids=["row-inverse", "tensor-multiplier"],
)
@pytest.mark.parametrize("with_bias", [False, True], ids=["mixed-range", "bias-cancellation"])
def test_fp8_w8a16_bf16_extreme_activation_does_not_overflow_unscaled_gemm(
    device: str, weight_scale_method: str, weight_scale_semantics: str, scale: float, with_bias: bool
):
    """Keep tiny terms and add bias before the final rounding on extreme BF16 rows."""
    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=32,
        bias=with_bias,
        format="float8_e4m3fn",
        weight_scale_method=weight_scale_method,
        weight_scale_semantics=weight_scale_semantics,
    )
    large_columns = 4 if with_bias else 1
    kernel.weight.zero_()
    kernel.weight[:16, :large_columns] = 256.0
    kernel.weight[16:, large_columns] = 256.0
    kernel.weight_scale_inv.fill_(scale)
    if with_bias:
        kernel.bias.zero_()
        kernel.bias[:16] = -(2.0**127)
    kernel = kernel.to(device).eval()
    kernel._invalidate_compiled()

    x = torch.zeros((7, 128), dtype=torch.bfloat16)
    x[:, :large_columns] = torch.tensor(
        [2.0**119, 2.0**120, -(2.0**120), 0.0, 2.0**127, 2.0**125, 3.0], dtype=x.dtype
    ).unsqueeze(1)
    # These terms remain normal BF16 after applying the decoded weight of 0.5,
    # but round to zero if the large lanes choose one BF16 shift for the row.
    x[4:, large_columns] = torch.tensor([2.0**-125, -(2.0**-125), 4.0], dtype=x.dtype)

    decoded = torch.zeros((32, 128), dtype=torch.float64)
    decoded[:16, :large_columns] = 0.5
    decoded[16:, large_columns] = 0.5
    expected = x.double() @ decoded.t()
    if with_bias:
        # The first 16 outputs on row 4 have a product of 2^128 and a bias
        # of -2^127. The result is finite even though the product overflows FP32.
        expected[:, :16] -= 2.0**127
    expected = expected.to(torch.bfloat16)
    assert torch.isfinite(expected).all()

    with torch.inference_mode():
        if device == "cpu":
            with _CPUWideMatmul():
                out = kernel._forward_lean_scaled_matmul(x, bias=kernel.bias)
        else:
            x = x.to(device)
            if not kernel._lean_epilogue_eligible(x):
                pytest.skip("the lean W8A16 epilogue is unavailable on this device")
            out = kernel(x)

    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"))],
)
@pytest.mark.parametrize("scale_method", ["row", "tensor"])
def test_bf16_deferred_scale_keeps_a_finite_product(monkeypatch, device, scale_method):
    kernel = _packed_gpu_kernel(
        weight_scale_method=scale_method, weight_scale_semantics="multiplier", bias=False
    )
    kernel.weight.zero_()
    kernel.weight[:, 0] = 2.0
    kernel.weight_scale_inv.fill_(2.0**127)
    kernel = kernel.to(device)
    kernel.post_init()
    x = torch.zeros((2, kernel.in_features), dtype=torch.bfloat16, device=device)
    x[0, 0] = 2.0**-120

    if device == "cpu":
        eligible = partial(kernel._native_gemm_eligible, device_type="cuda")
        monkeypatch.setattr(kernel, "_native_gemm_eligible", eligible)
        monkeypatch.setattr(fp8_module, "_native_fp8_cast_supported", lambda *_: True)
        context = _CPUWideMatmul()
    else:
        if not torch.cuda.is_bf16_supported() or not fp8_module._native_fp8_cast_supported(
            x.device, kernel.fp8_dtype, x.dtype
        ):
            pytest.skip("native BF16 FP8 cast unavailable for this format")
        context = nullcontext()

    # The decoded weight is 2**128, and its product with the first row is 2**8.
    expected = torch.zeros((2, kernel.out_features), dtype=x.dtype, device=device)
    expected[0, :] = 256.0
    with torch.inference_mode(), context:
        actual = kernel(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hip_dequant_path_selects_the_narrowed_weight_oracle(monkeypatch):
    """#5325 B3: simulate a HIP build that cannot use the lean epilogue.

    ``_lean_epilogue_eligible`` measures the native FP8 cast on HIP (#5429).
    A build that fails that probe keeps the dequantize -> narrow -> matmul
    path, where the un-narrowed oracle is one bf16 output ulp away. The same
    gate must select the wide oracle when the probe accepts the device.
    """

    kernel = _packed_gpu_kernel(weight_scale_method="row")
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    monkeypatch.setattr(fp8_module, "IS_ROCM", True)
    monkeypatch.setattr(fp8_module, "_NATIVE_FP8_CAST_SUPPORT", {})
    monkeypatch.setattr(fp8_module, "_probe_must_wait", lambda: False)
    # The CPU tensor stands in for a GPU activation: only the cast gate below
    # should decide between the lean and dequant paths.
    monkeypatch.setattr(kernel, "_native_gemm_eligible", lambda *args, **kwargs: True)

    monkeypatch.setattr(
        fp8_module, "_probe_native_fp8_cast", lambda *args: torch.tensor(False)
    )
    assert _narrows_weight(kernel, x)
    narrowed = _weight_only_oracle(kernel, x, narrow=True)
    wide = _weight_only_oracle(kernel, x, narrow=False)
    torch.testing.assert_close(_weight_only_oracle(kernel, x), narrowed, rtol=0, atol=0)
    assert (wide.float() - narrowed.float()).abs().max() > 2e-3

    monkeypatch.setattr(fp8_module, "_NATIVE_FP8_CAST_SUPPORT", {})
    monkeypatch.setattr(
        fp8_module, "_probe_native_fp8_cast", lambda *args: torch.tensor(True)
    )
    assert not _narrows_weight(kernel, x)
    torch.testing.assert_close(_weight_only_oracle(kernel, x), wide, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row"])
def test_fp8_per_token_forward_matches_the_dense_contract(dtype, weight_scale_method):
    """W8A8 output is correct whether or not the native path is usable (#5174).

    Some devices accept the row-wise ``_scaled_mm`` layout and return a result
    ~1e3x off without raising (sm_121, torch 2.11.0+cu130, ``float16`` output),
    so the module must fall back to dequantize + matmul instead of trusting it.
    """

    kernel = _packed_gpu_kernel(
        bias=False,
        weight_scale_method=weight_scale_method,
        activation_quant_method="per_token",
    ).to("cuda")
    x = torch.randn(7, 64, device="cuda", dtype=dtype)
    with torch.inference_mode():
        out = kernel(x)
        codes, scale_a = kernel._quantize_input_for_scaled_mm(x)
        dense = (codes.to(dtype) * scale_a.to(dtype)) @ kernel.dequantize_weight(
            device="cuda", dtype=dtype
        )

    torch.testing.assert_close(out, dense, rtol=5e-2, atol=5e-2)


def _per_token_projection_kernel(
    in_features: int, *, bias: bool, weight_scale_method: str = "tensor"
) -> fp8_module.TorchFP8Linear:
    """Weights read only channel 1; the projection is the quantized channel 1."""

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=16,
        bias=bias,
        format="float8_e4m3fn",
        weight_scale_method=weight_scale_method,
        weight_block_size=(16, 32) if weight_scale_method == "block" else None,
        weight_scale_semantics="inverse",
        activation_quant_method="per_token",
    )
    weight = torch.zeros((16, in_features), dtype=torch.float32)
    weight[:, 1] = 1.0
    state = {
        "weight": weight.to(torch.float8_e4m3fn),
        "weight_scale_inv": torch.ones_like(kernel.weight_scale_inv),
    }
    if bias:
        state["bias"] = torch.zeros(16, dtype=torch.float32)
    kernel.load_state_dict(state)
    kernel._scaled_mm_hard_disabled = False
    return kernel.eval()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("in_features", [64, 65])
@pytest.mark.parametrize(
    "bias",
    [pytest.param(False, id="no_bias"), pytest.param(True, id="zero_bias")],
)
def test_fp8_w8a8_per_token_fallback_quantizes_activations(
    dtype, device, in_features, bias
):
    """Shape padding and a zero bias must not switch W8A8 back to W8A16.

    Row ``[448, 17, 0, ...]`` quantizes channel 1 to 16 (17 is the E4M3
    midpoint between 16 and 18, round-to-even). Weights read only channel 1,
    so every path must return 16 whether or not ``_scaled_mm`` can serve it.
    """

    kernel = _per_token_projection_kernel(in_features, bias=bias).to(device)
    x = torch.zeros((1, in_features), device=device, dtype=dtype)
    x[0, 0] = 448.0
    x[0, 1] = 17.0

    with torch.inference_mode():
        output = kernel(x)

    expected = torch.full((1, 16), 16.0, device=device, dtype=dtype)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("weight_scale_method", ["tensor", "row", "block"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
def test_fp8_w8a8_fallback_keeps_activation_scale_wide_through_bias(weight_scale_method, dtype, device):
    kernel = _per_token_projection_kernel(65, bias=True, weight_scale_method=weight_scale_method)
    kernel.bias.fill_(-17.125)
    kernel = kernel.to(device)
    x = torch.zeros((2, 65), device=device, dtype=dtype)
    x[:, 0] = 320.0
    x[:, 1] = 17.0
    assert not kernel._can_use_scaled_mm(x)

    # Scale 320 / 448 maps 17 to code 24. The scaled activation minus the
    # bias is 1 / 56; rounding the activation first loses part or all of it.
    expected = torch.full((2, 16), 1 / 56, device=device, dtype=dtype)
    with torch.inference_mode(), torch.autocast(device, dtype=dtype):
        actual = kernel(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not fp8_module.IS_ROCM, reason="ROCm required")
def test_fp8_w8a8_hip_fp16_skips_bf16_output_kernel():
    kernel = _per_token_projection_kernel(64, bias=False).to("cuda")
    x = torch.zeros((2, 64), device="cuda", dtype=torch.float16)
    x[0, 1] = 257.0
    x[1, 1] = -257.0

    with torch.inference_mode():
        actual = kernel(x)
    expected = x[:, 1:2].expand_as(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not kernel._can_use_scaled_mm(x)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
def test_fp8_w8a8_block_fallback_keeps_scaled_product_in_range(device):
    kernel = _per_token_projection_kernel(65, bias=True, weight_scale_method="block")
    kernel.weight_scale_inv.fill_(0.5)
    kernel.bias.fill_(-(2.0 ** 127))
    kernel = kernel.to(device)
    x = torch.zeros((1, 65), device=device, dtype=torch.bfloat16)
    x[0, 1] = 2.0 ** 127
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, x.new_full((1, 16), 2.0 ** 127), rtol=0, atol=0)

    kernel = _per_token_projection_kernel(65, bias=False, weight_scale_method="block")
    kernel.weight_scale_inv.fill_(2.0 ** -130)
    kernel = kernel.to(device)
    x[0, 1] = 2.0 ** -122
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, x.new_full((1, 16), 256.0), rtol=0, atol=0)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
def test_fp8_w8a8_block_fallback_preserves_tiny_products(device, semantics):
    kernel = fp8_module.TorchFP8Linear(
        bits=8, group_size=-1, desc_act=False, sym=True, in_features=65, out_features=16,
        format="float8_e5m2", weight_scale_method="block", weight_block_size=(16, 32),
        weight_scale_semantics=semantics, activation_quant_method="per_token",
    )
    weight = torch.zeros((16, 65))
    weight[:, 1] = 2.0 ** -16
    kernel.weight.copy_(weight.to(kernel.fp8_dtype))
    kernel.weight_scale_inv.fill_(1.0)
    kernel.weight_scale_inv[0, 0] = 2.0 ** (120 if semantics == "inverse" else -120)
    kernel = kernel.to(device)
    x = torch.zeros((1, 65), device=device, dtype=torch.bfloat16)
    x[0, 0] = 57344.0 * 2.0 ** 100
    x[0, 1] = 2.0 ** 84

    # Both channel 1 codes are 2**-16. Their scaled product 2**-152
    # underflows FP32 before the token scale 2**100 restores it to 2**-52.
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, x.new_full((1, 16), 2.0 ** -52), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("fmt,min_exponent", [("float8_e5m2", -16), ("float8_e5m2fnuz", -17)])
def test_fp8_w8a8_fallback_retains_fp16_subnormal_operands(fmt, min_exponent):
    kernel = fp8_module.TorchFP8Linear(
        bits=8, group_size=-1, desc_act=False, sym=True, in_features=65, out_features=16,
        format=fmt, weight_scale_method="tensor", activation_quant_method="per_token",
    )
    smallest = 2.0 ** min_exponent
    weight = torch.zeros((16, 65))
    weight[:, 1] = smallest
    kernel.weight.copy_(weight.to(kernel.fp8_dtype))
    kernel.weight_scale_inv.fill_(2.0 ** -30)
    kernel = kernel.to("cuda")
    x = torch.zeros((1, 65), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = torch.finfo(kernel.fp8_dtype).max
    x[0, 1] = smallest

    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, x.new_full((1, 16), smallest ** 2 * 2.0 ** 30), rtol=0, atol=0)


@pytest.mark.parametrize("failure", [NotImplementedError, torch.OutOfMemoryError])
def test_fp8_w8a8_scaled_mm_failure_preserves_quantization_policy(monkeypatch, failure):
    kernel = _per_token_projection_kernel(64, bias=False)
    x = torch.zeros((1, 64), dtype=torch.float16)
    x[0, :2] = torch.tensor([448.0, 17.0])
    monkeypatch.setattr(kernel, "_can_use_scaled_mm", lambda _: not kernel._scaled_mm_hard_disabled)

    def reject(_):
        raise failure("injected scaled_mm failure")

    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_forward_scaled_mm", reject)
        if failure is torch.OutOfMemoryError:
            with pytest.raises(failure, match="injected scaled_mm failure"):
                kernel(x)
            assert not kernel._scaled_mm_hard_disabled
        else:
            expected = x.new_full((1, 16), 16.0)
            torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)
            assert kernel._scaled_mm_hard_disabled
            torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_w8a16_default_does_not_quantize_activations(dtype):
    """The W8A8 fallback fix must leave the default W8A16 path wide."""

    kernel = _per_token_projection_kernel(65, bias=False).to("cpu")
    kernel.set_activation_quant_method("none")
    x = torch.zeros((1, 65), dtype=dtype)
    x[0, 0] = 448.0
    x[0, 1] = 17.0

    with torch.inference_mode():
        output = kernel(x)

    expected = torch.full((1, 16), 17.0, dtype=dtype)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_fp8_w8a8_fallback_uses_wide_activations_for_input_gradients():
    kernel = _per_token_projection_kernel(65, bias=False)
    x = torch.zeros((1, 65), dtype=torch.float16)
    x[0, :2] = torch.tensor([448.0, 17.0])
    x.requires_grad_()
    with torch.no_grad():
        torch.testing.assert_close(kernel(x), x.new_full((1, 16), 16.0))

    actual = kernel(x)
    torch.testing.assert_close(actual, x.new_full((1, 16), 17.0))
    actual.sum().backward()
    expected_grad = torch.zeros_like(x)
    expected_grad[0, 1] = 16.0
    torch.testing.assert_close(x.grad, expected_grad)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="float8_e8m0fnu unavailable"
)
def test_fp8_w8a8_per_token_rejects_unsigned_e8m0_format():
    with pytest.raises(ValueError, match="e8m0"):
        fp8_module.TorchFP8Linear(
            bits=8,
            group_size=-1,
            desc_act=False,
            sym=True,
            in_features=64,
            out_features=16,
            format="float8_e8m0fnu",
            activation_quant_method="per_token",
        )

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=16,
        format="float8_e8m0fnu",
    )
    with pytest.raises(ValueError, match="e8m0"):
        kernel.set_activation_quant_method("per_token")


@pytest.mark.parametrize("weight_scale_method", ["tensor", "row"])
@pytest.mark.parametrize("case", ["decoded_weight", "autocast", "bias"])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
def test_fp8_w8a8_wide_fallback_keeps_range(weight_scale_method, case, device):
    kernel = _packed_gpu_kernel(
        bias=case == "bias",
        weight_scale_method=weight_scale_method,
        activation_quant_method="per_token",
    )
    code = 2.0**-9 if case == "autocast" else 1.0
    weight = torch.zeros(kernel.weight.shape)
    weight[:, 0] = code
    scales = torch.full_like(kernel.weight_scale_inv, 2.0**-130)
    if weight_scale_method == "row":
        scales[1::2] = 2.0**-127
    state = {"weight": weight.to(kernel.fp8_dtype), "weight_scale_inv": scales}
    if kernel.bias is not None:
        state["bias"] = torch.full_like(kernel.bias, -(2.0**127))
    kernel.load_state_dict(state)
    magnitude = 2.0**-2 if case == "bias" else 2.0**-16
    x = torch.zeros((3, kernel.in_features), dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([1.03125, 0.5, 0.0]) * magnitude
    x[:, 1] = torch.tensor([3.5, 1.75, 0.0]) * magnitude
    # The row maxima in column 1 give exact power-of-two activation scales.
    # E4M3FN rounds 132 to 128 in the first row's contributing column.
    activation = torch.tensor([[1.0], [0.5], [0.0]], dtype=torch.float64) * magnitude
    expected = activation * (code / scales.double())
    if kernel.bias is not None:
        expected = expected + state["bias"].double()
    expected = expected.expand(-1, kernel.out_features).to(x.dtype)

    if device == "cuda":
        kernel = kernel.to(device)
        x = x.to(device)

    weight_scratch = []

    class TrackWeightScratch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                isinstance(result, torch.Tensor)
                and result.shape == weight.shape
                and result.dtype in (torch.float16, torch.float32)
            ):
                weight_scratch.append(weakref.ref(result))
            return result

    with (
        torch.inference_mode(),
        torch.autocast(device, dtype=torch.float16, enabled=case == "autocast"),
        TrackWeightScratch(),
    ):
        out = kernel(x)
        repeated = kernel(x)

    assert not kernel._scaled_mm_hard_disabled
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(repeated.cpu(), expected, rtol=0, atol=0)
    assert weight_scratch and all(ref() is None for ref in weight_scratch)


@pytest.mark.parametrize("execution", ["warm_capture", "capture", "inference_capture", "compile"])
def test_fp8_w8a8_uses_current_scale_after_warmup(monkeypatch, execution):
    kernel = _packed_gpu_kernel(
        bias=False, weight_scale_method="tensor", activation_quant_method="per_token"
    )
    weight = torch.zeros(kernel.weight.shape)
    weight[:, 0] = 2.0**-9
    kernel.weight.copy_(weight.to(kernel.fp8_dtype))
    warm_scale = 2.0**-128 + 2.0**-149
    with torch.inference_mode():
        if execution == "inference_capture":
            kernel.weight_scale_inv = kernel.weight_scale_inv.clone()
        kernel.weight_scale_inv.fill_(warm_scale)
    assert kernel._scaled_mm_weight_scale_is_finite(device=kernel.weight.device)
    inverse_scale = warm_scale
    if execution != "warm_capture":
        # Load the final scale bytes into the same buffer before the first forward.
        inverse_scale = 2.0**-130
        with torch.inference_mode():
            kernel.weight_scale_inv.fill_(inverse_scale)
        assert torch.isinf(kernel.weight_scale_inv.reciprocal())
        if execution == "inference_capture":
            kernel._clear_runtime_weight_cache()

    calls = []

    def scaled_mm(x, weight, *, scale_a, scale_b, out_dtype):
        calls.append(1)
        return ((x.float() @ weight.float()) * scale_a * scale_b).to(out_dtype)

    monkeypatch.setattr(kernel, "_can_use_scaled_mm", lambda _: True)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    if execution != "compile":
        monkeypatch.setattr(fp8_module, "_probe_must_wait", lambda: True)
        run = kernel
    else:
        run = torch.compile(kernel, fullgraph=True, backend="eager")

    x = torch.zeros((1, kernel.in_features), dtype=torch.bfloat16)
    x[:, 0] = 2.0**-16
    expected = torch.full((1, kernel.out_features), 2.0**-25 / inverse_scale, dtype=x.dtype)
    with torch.inference_mode():
        result = run(x)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert len(calls) == (1 if execution == "warm_capture" else 0)


def test_fp8_w8a8_fallback_failure_keeps_native_dispatch_enabled(monkeypatch):
    kernel = _packed_gpu_kernel(bias=False, activation_quant_method="per_token")
    kernel.weight_scale_inv.fill_(2.0**-130)
    monkeypatch.setattr(kernel, "_can_use_scaled_mm", lambda _: True)

    def fail(_, bias):
        raise torch.OutOfMemoryError("W8A8 fallback allocation failed")

    x = torch.zeros((1, kernel.in_features), dtype=torch.bfloat16)
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_forward_quantized_wide_matmul", fail)
        with pytest.raises(torch.OutOfMemoryError, match="W8A8 fallback allocation failed"):
            kernel(x)
    assert not kernel._scaled_mm_hard_disabled
    torch.testing.assert_close(kernel(x), torch.zeros((1, kernel.out_features), dtype=x.dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row"])
@pytest.mark.parametrize(
    "inverse_scale", [2.0**-127, 2.0**-128, 2.0**-130], ids=["2^-127", "2^-128", "2^-130"]
)
def test_fp8_w8a8_inverse_scale_reciprocal_overflow(weight_scale_method, inverse_scale):
    """W8A8 must not hand ``_scaled_mm`` an infinite FP32 multiplier.

    An inverse scale such as ``2**-128`` has an overflowing FP32 reciprocal,
    even when every decoded weight and the output are representable. The
    module keeps per-token activation quantization and returns the finite
    product. The ``2**-127`` control exercises the native path.
    """

    code = 2.0**-9
    in_features, out_features = 128, 32
    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method=weight_scale_method,
        weight_scale_semantics="inverse",
        activation_quant_method="per_token",
    )
    weight = torch.zeros((out_features, in_features), dtype=torch.float32)
    weight[:, 0] = code
    scale_shape = (out_features,) if weight_scale_method == "row" else ()
    kernel.load_state_dict(
        {
            "weight": weight.to(torch.float8_e4m3fn),
            "weight_scale_inv": torch.full(scale_shape, inverse_scale, dtype=torch.float32),
        }
    )
    kernel = kernel.to("cuda").eval()
    kernel.post_init()

    levels = [2.0**-16, -2.0**-16, 0.0]
    x_cpu = torch.zeros((len(levels), in_features), dtype=torch.bfloat16)
    x_cpu[:, 0] = torch.tensor(levels, dtype=torch.bfloat16)
    x = x_cpu.to("cuda")

    # The trigger: the stored scale is finite, but its FP32 reciprocal is not.
    stored = torch.tensor(inverse_scale, dtype=torch.float32)
    assert torch.isfinite(stored)
    assert bool(torch.isfinite(torch.reciprocal(stored))) == (inverse_scale == 2.0**-127)

    if not kernel._can_use_scaled_mm(x):
        pytest.skip("Native FP8 rowwise scaled matmul unavailable on this GPU")
    # The decision is warmed eagerly, so ``forward`` need not synchronise.
    assert kernel._scaled_mm_weight_scale_is_finite(device=x.device) == (inverse_scale == 2.0**-127)

    decoded = weight.double()
    if weight_scale_method == "row":
        decoded = decoded / torch.full((out_features, 1), inverse_scale, dtype=torch.double)
    else:
        decoded = decoded / inverse_scale
    expected = (x_cpu.double() @ decoded.t()).to(x_cpu.dtype).to(x.device)

    with torch.inference_mode():
        out = kernel(x)

    assert not kernel._scaled_mm_hard_disabled
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # The zero token stays zero instead of inheriting ``0 * inf``.
    assert torch.equal(out[2], torch.zeros_like(out[2]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_default_forward_is_batch_invariant(fmt: str):
    """Rows must not depend on the largest activation batched beside them."""
    kernel = _packed_gpu_kernel(fmt=fmt, weight_scale_method="tensor").to("cuda")
    rows = torch.randn(4, 64, device="cuda", dtype=torch.float16)
    outlier = torch.full((1, 64), 2000.0, device="cuda", dtype=torch.float16)

    assert not kernel._can_use_scaled_mm(rows)

    with torch.inference_mode():
        alone = kernel(rows)
        batched = kernel(torch.cat([rows, outlier], dim=0))[:4]

    torch.testing.assert_close(batched, alone, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_fp8_w8a8_is_opt_in_and_uses_per_token_scales():
    """W8A8 is reachable only through the explicit method, and per token."""
    default = _packed_gpu_kernel(bias=False).to("cuda")
    opted = _packed_gpu_kernel(
        bias=False, activation_quant_method="per_token"
    ).to("cuda")

    dtype = torch.bfloat16 if fp8_module.IS_ROCM else torch.float16
    rows = torch.randn(4, 64, device="cuda", dtype=dtype)
    outlier = torch.full((1, 64), 2000.0, device="cuda", dtype=dtype)

    assert not default._can_use_scaled_mm(rows)
    # The method is the switch; whether the device's rowwise `_scaled_mm` is
    # usable is the second gate. Some devices accept the layout and return a
    # wrong result without raising, so the module measures the contract instead
    # of trusting it (#5174).
    assert opted._can_use_scaled_mm(rows) is fp8_module._scaled_mm_row_scale_supported(
        rows.device, opted._scaled_mm_out_dtype(rows)
    )

    with torch.inference_mode():
        codes_alone, scale_alone = opted._quantize_input_for_scaled_mm(rows)
        codes_batched, scale_batched = opted._quantize_input_for_scaled_mm(
            torch.cat([rows, outlier], dim=0)
        )

    assert scale_alone.shape == (4, 1)
    assert scale_batched.shape == (5, 1)
    # One scale per token: a neighbour's 2000.0 cannot move these rows.
    assert torch.equal(scale_alone, scale_batched[:4])
    assert torch.equal(codes_alone, codes_batched[:4])

    # The method is the switch; the default module never takes the path.
    default.set_activation_quant_method("per_token")
    assert default._can_use_scaled_mm(rows) is fp8_module._scaled_mm_row_scale_supported(
        rows.device, default._scaled_mm_out_dtype(rows)
    )
    default.set_activation_quant_method("none")
    assert not default._can_use_scaled_mm(rows)
    with pytest.raises(ValueError, match="activation quantization"):
        default.set_activation_quant_method("per_tensor")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("fmt", ["float8_e4m3fn"])
def test_fp8_w8a8_forward_is_batch_invariant(fmt: str):
    kernel = _packed_gpu_kernel(
        fmt=fmt, bias=False, activation_quant_method="per_token"
    ).to("cuda")
    dtype = torch.bfloat16 if fp8_module.IS_ROCM else torch.float16
    rows = torch.randn(4, 64, device="cuda", dtype=dtype)
    outlier = torch.full((1, 64), 2000.0, device="cuda", dtype=dtype)

    if not kernel._can_use_scaled_mm(rows):
        pytest.skip("Native FP8 rowwise scaled matmul unavailable on this GPU")

    with torch.inference_mode():
        alone = kernel(rows)
    assert not kernel._scaled_mm_hard_disabled, "W8A8 opt-in silently fell back"

    with torch.inference_mode():
        batched = kernel(torch.cat([rows, outlier], dim=0))[:4]

    torch.testing.assert_close(batched, alone, rtol=2e-3, atol=2e-3)


def test_fp8_forward_dequantizes_per_call_without_dense_cache(monkeypatch):
    kernel = _make_fp8_kernel()
    x = torch.randn(5, 64)

    calls = 0
    dequantize_weight = kernel.dequantize_weight

    def counted_dequantize_weight(*args, **kwargs):
        nonlocal calls
        calls += 1
        return dequantize_weight(*args, **kwargs)

    monkeypatch.setattr(kernel, "dequantize_weight", counted_dequantize_weight)

    with torch.inference_mode():
        first = kernel(x)
        second = kernel(x)

    assert calls == 2
    assert not hasattr(kernel, "_dequant_weight_cache")
    torch.testing.assert_close(second, first, rtol=0, atol=0)


def test_fp8_optimize_compiles_cpu_forward(monkeypatch):
    kernel = _make_fp8_kernel()
    x = torch.randn(7, 64)
    with torch.inference_mode():
        eager = kernel(x)

    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(kwargs)
        return lambda value, bias=None: fn(value, bias=bias)

    monkeypatch.setattr(fp8_module, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(fp8_module, "torch_compile", fake_compile)

    assert kernel.optimize(backend="inductor") is kernel
    assert kernel.optimized
    assert kernel._compiled_forward is not None
    assert calls == [{"backend": "inductor", "mode": None, "fullgraph": False}]

    with torch.inference_mode():
        compiled = kernel(x)
    torch.testing.assert_close(compiled, eager, rtol=0, atol=0)

    kernel.optimize(backend="inductor")
    assert len(calls) == 1


def test_fp8_compiled_forward_invalidates_on_move_and_state_load(monkeypatch):
    kernel = _make_fp8_kernel()
    monkeypatch.setattr(fp8_module, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        fp8_module,
        "torch_compile",
        lambda fn, **_kwargs: lambda value, bias=None: fn(value, bias=bias),
    )

    kernel.optimize()
    assert kernel._compiled_forward is not None
    kernel._apply(lambda tensor: tensor)
    assert kernel._compiled_forward is None
    assert not kernel.optimized

    kernel.optimize()
    assert kernel._compiled_forward is not None
    with torch.inference_mode():
        kernel.load_state_dict(kernel.state_dict())
    assert kernel._compiled_forward is None
    assert not kernel.optimized


def test_fp8_compiled_forward_falls_back_to_eager(monkeypatch):
    kernel = _make_fp8_kernel()
    x = torch.randn(7, 64)
    with torch.inference_mode():
        expected = kernel(x)

    def fail(_value, bias=None):
        del bias
        raise RuntimeError("compiled graph failed")

    kernel._compiled_forward = fail
    kernel.optimized = True

    with torch.inference_mode():
        actual = kernel(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert kernel._compiled_forward is None
    assert not kernel.optimized


def test_fp8_compiled_forward_reads_live_weight_without_dense_cache(monkeypatch):
    kernel = _make_fp8_kernel()
    x = torch.randn(7, 64)
    monkeypatch.setattr(fp8_module, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        fp8_module,
        "torch_compile",
        lambda fn, **_kwargs: lambda value, bias=None: fn(value, bias=bias),
    )
    kernel.optimize()

    with torch.inference_mode():
        before = kernel(x)
        kernel.weight.zero_()
        after = kernel(x)
        expected = torch.matmul(
            x,
            kernel.dequantize_weight(device=x.device, dtype=x.dtype),
        ) + kernel.bias

    assert not torch.equal(before, after)
    torch.testing.assert_close(after, expected, rtol=0, atol=0)
    assert not hasattr(kernel, "_dequant_weight_cache")


def test_fp8_optimize_skips_non_cpu_weights(monkeypatch):
    kernel = _make_fp8_kernel()
    kernel = kernel.to("meta")
    calls = []
    monkeypatch.setattr(fp8_module, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        fp8_module,
        "torch_compile",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    kernel.optimize()

    assert calls == []
    assert not kernel.optimized


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fmt", _available_fp8_quant_formats())
@pytest.mark.parametrize("weight_scale_method", ["tensor", "row"])
def test_fp8_scaled_mm_matches_dense_reference(fmt: str, weight_scale_method: str):
    torch.manual_seed(2)
    linear = nn.Linear(64, 64, bias=False).eval()

    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=64,
        bias=False,
        pack_dtype=torch.int32,
        format=fmt,
        weight_scale_method=weight_scale_method,
        activation_quant_method="per_token",
        register_buffers=False,
    )
    pack_fp8_module(kernel, linear)
    kernel = kernel.to(device="cuda").eval()

    dtype = torch.bfloat16 if fp8_module.IS_ROCM else torch.float16
    x = torch.randn(7, 64, device="cuda", dtype=dtype)
    if not kernel._can_use_scaled_mm(x):
        pytest.skip("scaled_mm is not available for this environment.")

    try:
        with torch.inference_mode():
            scaled_mm_out = kernel._forward_scaled_mm(x)
    except Exception as exc:
        pytest.skip(f"scaled_mm path unavailable: {exc}")

    with torch.inference_mode():
        x_q, scale_a = kernel._quantize_input_for_scaled_mm(x)
        x_q_dequant = x_q.float() * scale_a
        dense_out = torch.matmul(
            x_q_dequant,
            kernel.dequantize_weight(device="cuda", dtype=torch.float32),
        ).to(dtype)

    torch.testing.assert_close(scaled_mm_out, dense_out, rtol=5e-2, atol=5e-2)
