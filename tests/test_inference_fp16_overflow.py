# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FP16 inference must not round before a cancelling bias or route BF16 through FP16.

Each case uses an independent FP64 oracle. The weight is 42 on every column and
the bias is -2000, so K=128 and x=12.5 give a pre-bias product of 67200 (outside
the FP16 range) and a true result of 65200. A kernel that rounds the product
before adding the bias returns inf; a correct one returns the FP16-rounded
65216.
"""

import sys

import pytest
import torch
import torch.nn as nn
from compile_state_utils import under_compile

from gptqmodel.looper.linear_mode import LinearMode
from gptqmodel.nn_modules.qlinear._numerics import (
    _can_fuse_cpu_hip_bias,
    matmul_fp32_reduce,
)
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.cpu_features import has_avx512_bf16


K = 128
OUT = 32
WEIGHT = 42.0
BIAS = -2000.0
X_VALUE = 12.5
EXPECTED = X_VALUE * K * WEIGHT + BIAS  # 65200.0
ROUNDED = float(torch.tensor(EXPECTED, dtype=torch.float16))
NVIDIA = torch.cuda.is_available() and not torch.version.hip


def _assert_cancelled(out: torch.Tensor):
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all(), f"expected finite output, got {out.flatten()[:4]}"
    torch.testing.assert_close(
        out.float(),
        torch.full_like(out.float(), ROUNDED),
        rtol=0,
        atol=0,
    )


def _x(rows: int = 1, device="cpu") -> torch.Tensor:
    return torch.full((rows, K), X_VALUE, dtype=torch.float16, device=device)


def _gptq_fixture(cls, **kwargs):
    source = nn.Linear(K, OUT, bias=True, dtype=torch.float16)
    with torch.no_grad():
        source.weight.fill_(WEIGHT)
        source.bias.fill_(BIAS)
    module = cls(
        bits=4,
        group_size=128,
        sym=False,
        desc_act=False,
        in_features=K,
        out_features=OUT,
        bias=True,
        format=FORMAT.GPTQ_V2,
        **kwargs,
    )
    module.pack_block(
        source,
        torch.full((OUT, 1), WEIGHT / 15.0),
        torch.zeros((OUT, 1)),
        torch.arange(K, dtype=torch.int32) // 128,
        workers=1,
    )
    if hasattr(module, "_init_wf_unsqueeze_buffers"):
        module._init_wf_unsqueeze_buffers()
    return module.eval()


def _awq_fixture(cls, **kwargs):
    module = cls(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=OUT,
        bias=True,
        register_buffers=True,
        **kwargs,
    )
    module.qweight.fill_(-1)  # every nibble is 15
    module.qzeros.zero_()     # zero point 0
    module.scales.fill_(WEIGHT / 15.0)
    module.bias.fill_(BIAS)
    module.post_init()
    return module.eval()


def test_matmul_fp32_reduce_adds_bias_before_the_cpu_cast():
    weight = torch.full((K, OUT), WEIGHT, dtype=torch.float16)
    bias = torch.full((OUT,), BIAS, dtype=torch.float16)
    _assert_cancelled(matmul_fp32_reduce(_x(), weight, bias))


def test_cpu_hip_bias_fusion_scope():
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.zeros((4, 32), dtype=dtype)
        weight = torch.zeros((32, 48), dtype=dtype)
        bias = torch.zeros(48, dtype=dtype)

        # Low-precision CPU calls keep the GEMM and bias in one epilogue.
        assert _can_fuse_cpu_hip_bias(x, weight, bias) is True
        # FP32 never rounds before the add.
        assert _can_fuse_cpu_hip_bias(x.float(), weight.float(), bias.float()) is False
        assert _can_fuse_cpu_hip_bias(x, weight, None) is False
        # The operands must share a dtype.
        assert _can_fuse_cpu_hip_bias(x, weight, bias.float()) is False
        assert _can_fuse_cpu_hip_bias(x, weight.float(), bias) is False
        # Ambient autocast is disabled around the addmm epilogue, so fusion
        # stays enabled.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert _can_fuse_cpu_hip_bias(x, weight, bias) is True

        # A bias that cannot be expressed by the flattened 2D addmm input.
        x3 = torch.zeros((2, 3, 32), dtype=dtype)
        assert _can_fuse_cpu_hip_bias(x3, weight, torch.zeros((2, 1, 48), dtype=dtype)) is False
        assert _can_fuse_cpu_hip_bias(x3, weight, torch.zeros((2, 3, 48), dtype=dtype)) is True


def test_cpu_torch_aten_adds_bias_before_the_cast():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear

    _assert_cancelled(_gptq_fixture(TorchAtenLinear)(_x()))


def test_cpu_torch_aten_awq_adds_bias_before_the_cast():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear

    _assert_cancelled(_awq_fixture(TorchAtenAwqLinear, checkpoint_format=FORMAT.GEMM)(_x()))


def test_cpu_torch_fused_awq_adds_bias_before_the_cast():
    from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear

    _assert_cancelled(_awq_fixture(TorchFusedAwqLinear, checkpoint_format=FORMAT.GEMM)(_x()))


@pytest.mark.parametrize("training", [False, True])
def test_cpu_torch_fused_gptq_adds_bias_before_the_cast(training):
    from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear

    module = _gptq_fixture(TorchFusedLinear)
    module.train(training)
    _assert_cancelled(module(_x()))


@pytest.mark.parametrize(
    "cls_name",
    ["TorchAtenLinear", "TorchAtenAwqLinear", "TorchFusedAwqLinear"],
)
def test_cpu_bf16_biased_layers_keep_the_fused_path(cls_name):
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear, _has_local_int4pack_cpu_ops
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
    from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear

    if not _has_local_int4pack_cpu_ops():
        pytest.skip("PyTorch CPU int4pack ops unavailable")
    classes = {
        "TorchAtenLinear": TorchAtenLinear,
        "TorchAtenAwqLinear": TorchAtenAwqLinear,
        "TorchFusedAwqLinear": TorchFusedAwqLinear,
    }
    cls = classes[cls_name]
    module = (
        _gptq_fixture(cls)
        if cls is TorchAtenLinear
        else _awq_fixture(cls, checkpoint_format=FORMAT.GEMM)
    )
    module = module.to(dtype=torch.bfloat16).eval()
    module.bias.fill_(1.0)
    x = torch.full((1, K), X_VALUE, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = module(x)
    assert torch.isfinite(out).all()
    expected = float(torch.tensor(X_VALUE * K * WEIGHT + 1.0, dtype=torch.bfloat16))
    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), expected), rtol=0, atol=0
    )
    assert module.linear_mode == "inference"


@pytest.mark.parametrize(
    "cls_name",
    ["TorchAtenLinear", "TorchFusedLinear"],
)
def test_cpu_fp16_biased_layers_keep_the_fused_path(cls_name):
    """An FP16 bias must not force the full-weight dequantization path."""

    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import (
        TorchAtenLinear,
        _has_local_int4pack_cpu_ops,
    )
    from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear

    if not _has_local_int4pack_cpu_ops():
        pytest.skip("PyTorch CPU int4pack ops unavailable")
    classes = {
        "TorchAtenLinear": TorchAtenLinear,
        "TorchFusedLinear": TorchFusedLinear,
    }
    module = _gptq_fixture(classes[cls_name]).to(dtype=torch.float16).eval()
    with torch.inference_mode():
        out = module(_x())

    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    assert module.linear_mode in (LinearMode.INFERENCE, "inference")


@pytest.mark.parametrize("cls_name", ["TorchAtenLinear", "TorchFusedLinear"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_fused_layers_compile_through_the_int4pack_path(cls_name, dtype):
    """#4068: the fused FP32 cast must not stop Inductor from lowering int4pack."""

    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import (
        TorchAtenLinear,
        _has_local_int4pack_cpu_ops,
    )
    from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear

    if not _has_local_int4pack_cpu_ops():
        pytest.skip("PyTorch CPU int4pack ops unavailable")
    classes = {
        "TorchAtenLinear": TorchAtenLinear,
        "TorchFusedLinear": TorchFusedLinear,
    }
    module = _gptq_fixture(classes[cls_name]).to(dtype).eval()
    x = torch.full((1, K), X_VALUE, dtype=dtype)
    with torch.inference_mode():
        eager = module(x)
        compiled = torch.compile(module, backend="inductor")
        actual = compiled(x)

    for out in (eager, actual):
        assert out.dtype == dtype
        assert torch.isfinite(out).all()
        if dtype is torch.float16:
            expected = float(torch.tensor(EXPECTED, dtype=dtype))
            torch.testing.assert_close(
                out.float(), torch.full_like(out.float(), expected), rtol=0, atol=0
            )
        else:
            # BF16 spacing at this magnitude is 256; the kernel keeps the
            # pre-bias product in FP32, so it may land on an adjacent BF16
            # grid point. The invariant here is finite and one ULP from truth.
            assert (out.float() - EXPECTED).abs().max().item() <= 256.0
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)


def test_cpu_awq_torch_adds_bias_before_the_cast():
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    _assert_cancelled(_awq_fixture(AwqTorchLinear)(_x()))


@pytest.mark.skipif(not NVIDIA, reason="Native QQQ requires NVIDIA CUDA")
def test_native_qqq_bf16_activation_beyond_fp16_range_stays_finite():
    """A BF16 activation above the FP16 maximum must not overflow (#6483).

    The native W4A8 kernel has a BF16 output epilogue since #6483, so AUTO and
    an explicit QQQ backend both run it for BF16 models. ``70000`` does not fit
    in FP16; any FP16 staging of the activation or the output would turn this
    row into ``inf``/``nan``. The portable FP32 kernel is the reference.
    """

    from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
    from gptqmodel.utils.qqq import qqq_runtime_available, qqq_runtime_error

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")

    source = nn.Linear(K, 512, bias=False, dtype=torch.float16)
    with torch.no_grad():
        source.weight.fill_(WEIGHT)
        source.weight[:, 0] = 0.0
    scales = torch.full((512, 1), WEIGHT, dtype=torch.float16)
    x = torch.zeros((1, K), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 70000.0

    def build(cls):
        module = cls(
            bits=4,
            group_size=-1,
            sym=True,
            desc_act=False,
            in_features=K,
            out_features=512,
            bias=False,
            register_buffers=False,
        )
        module.pack(source, scales)
        module.post_init()
        return module.cuda().eval()

    native = build(QQQLinear)
    portable = build(QQQTorchLinear)
    with torch.inference_mode():
        got = native(x)
        want = portable(x)

    assert type(native) is QQQLinear
    assert got.dtype == torch.bfloat16
    assert want.dtype == torch.bfloat16
    assert torch.isfinite(want).all()
    assert torch.isfinite(got).all(), got.flatten()[:4]
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="bitsandbytes INT8 requires an accelerator",
)
def test_bitsandbytes_int8_bf16_keeps_row_scale_in_fp32():
    pytest.importorskip("bitsandbytes")
    from gptqmodel.nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear, bitsandbytes_available

    if not bitsandbytes_available():
        pytest.skip("bitsandbytes backend unavailable")

    source = nn.Linear(K, 512, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.fill_(WEIGHT)
        source.weight[:, 0] = 0.0
        source.bias.zero_()
    module = BitsAndBytesLinear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=512,
        bias=True,
        dtype=torch.bfloat16,
    )
    module.pack_original(linear=source, scales=None, zeros=None)
    module = module.cuda().eval()
    module.post_init()

    outlier = torch.zeros((1, K), dtype=torch.bfloat16, device="cuda")
    outlier[0, 0] = 70000.0
    with torch.inference_mode():
        out = module(outlier)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # A finite FP16-range input whose true BF16 output is far above 65504 must
    # not overflow the FP16 dequant epilogue.
    large = torch.full((1, K), 604.0, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        out = module(large)
    assert torch.isfinite(out).all()
    # One weight column is zero (set above), so 127 of the 128 terms contribute.
    # BF16 has a 7-bit mantissa; at 3.2e6 its output ulp is 16384, so the single
    # final cast may differ from the exact product by up to half an ulp.
    expected = 604.0 * (K - 1) * WEIGHT
    torch.testing.assert_close(
        out.float(),
        torch.full_like(out.float(), expected),
        rtol=float(torch.finfo(torch.bfloat16).eps),
        atol=0,
    )


def _marlin_available() -> bool:
    return NVIDIA and torch.cuda.get_device_capability()[0] >= 8


@pytest.mark.skipif(not NVIDIA, reason="ExLlamaV2 requires NVIDIA CUDA")
@pytest.mark.parametrize("backend", ["gptq", "awq"])
@pytest.mark.parametrize("rows", [1, 64])
def test_exllamav2_bias_cancels_before_the_fp16_cast(backend, rows):
    from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
    from gptqmodel.utils.exllamav2 import ScratchSpace

    cls = ExllamaV2Linear if backend == "gptq" else AwqExllamaV2Linear
    module = cls(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=128,
        bias=True,
        register_buffers=True,
        checkpoint_format=FORMAT.GPTQ_V2 if backend == "gptq" else FORMAT.GEMM,
    ).cuda().eval()
    module.qweight.fill_(-1)
    module.qzeros.fill_(-2004318072)  # every zero code is 8
    module.scales.fill_(6.0)          # (15 - 8) * 6 == 42
    module.bias.fill_(BIAS)
    module.post_init(ScratchSpace(module.scratch_space_fixed(), 0))

    _assert_cancelled(module(_x(rows, device="cuda")))


@pytest.mark.skipif(not _marlin_available(), reason="Marlin requires NVIDIA Ampere or newer")
@pytest.mark.parametrize("backend", ["gptq", "awq"])
def test_marlin_bias_cancels_before_the_fp16_cast(backend):
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear

    cls = MarlinLinear if backend == "gptq" else AwqMarlinLinear
    module = cls(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=128,
        bias=True,
        register_buffers=True,
        checkpoint_format=FORMAT.GPTQ_V2 if backend == "gptq" else FORMAT.GEMM,
    ).cuda().eval()
    module.qweight.fill_(-1)
    module.qzeros.fill_(-2004318072)
    module.scales.fill_(6.0)
    module.bias.fill_(BIAS)
    module.post_init()

    _assert_cancelled(module(_x(device="cuda")))


@pytest.mark.skipif(not NVIDIA, reason="AwqGEMM requires NVIDIA CUDA")
@pytest.mark.parametrize("rows", [1, 1025])
def test_awq_gemm_bias_cancels_before_the_fp16_cast(rows):
    from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear

    module = AwqGEMMLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=128,
        bias=True,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.fill_(-1)
    module.qzeros.zero_()
    module.scales.fill_(WEIGHT / 15.0)
    module.bias.fill_(BIAS)
    module.post_init()

    _assert_cancelled(module(_x(rows, device="cuda")))


@pytest.mark.skipif(not NVIDIA, reason="AwqExLlamaV2 requires NVIDIA CUDA")
def test_awq_exllamav2_lora_keeps_activation_and_weight_dtypes():
    from gptqmodel.adapter.adapter import Lora
    from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
    from gptqmodel.utils.exllamav2 import ScratchSpace

    module = AwqExllamaV2Linear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=128,
        bias=True,
        register_buffers=True,
        checkpoint_format=FORMAT.GEMM,
    ).cuda().eval()
    module.qweight.fill_(-1)
    module.qzeros.fill_(-2004318072)
    module.scales.fill_(6.0)
    module.bias.fill_(BIAS)
    module.post_init(ScratchSpace(module.scratch_space_fixed(), 0))
    lora_a = torch.full((K, 1), 0.01, device="cuda", dtype=torch.float16)
    lora_b = torch.full((1, 128), 0.5, device="cuda", dtype=torch.float16)
    module.adapter = Lora(rank=1, lora_A=lora_a, lora_B=lora_b)

    with torch.inference_mode():
        out = module(_x(device="cuda"))

    assert out.dtype == torch.float16
    assert module.adapter.lora_A.dtype == torch.float16
    assert module.adapter.lora_B.dtype == torch.float16


# Issue #5367: a finite decoded weight can overflow the checkpoint's FP16 scale
# dtype inside the AWQ fallback decoder. The true weight is 15 * 8192 = 122880;
# decoding it in FP16 makes it `inf`, and the zero inputs in the same row then
# produce `0 * inf == NaN`. The expected output, 0.25 * 122880 = 30720, is
# representable in FP16.
_AWQ_OVERFLOW_SCALE = 8192.0
_AWQ_OVERFLOW_WEIGHT = 15.0 * _AWQ_OVERFLOW_SCALE
_AWQ_OVERFLOW_EXPECTED = 0.25 * _AWQ_OVERFLOW_WEIGHT


def _awq_overflow_fixture(cls, out_features=16):
    module = cls(
        bits=4,
        group_size=32,
        in_features=32,
        out_features=out_features,
        sym=False,
        desc_act=False,
        register_buffers=True,
        checkpoint_format=FORMAT.GEMM,
    ).eval()
    with torch.no_grad():
        module.qweight.fill_(-1)
        module.qzeros.zero_()
        module.scales.fill_(_AWQ_OVERFLOW_SCALE)
    module.clear_weight_cache()
    return module


def _awq_overflow_input(dtype):
    x = torch.zeros(1, 32, dtype=dtype)
    x[0, 0] = 0.25
    return x.requires_grad_()


def _cpu_awq_class(cls_name):
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
    from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
    from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear

    return {
        "TorchFusedAwqLinear": TorchFusedAwqLinear,
        "TorchAtenAwqLinear": TorchAtenAwqLinear,
        "TorchCpuAvx512AwqLinear": TorchCpuAvx512AwqLinear,
    }[cls_name]


_AWQ_OVERFLOW_ACTIVATION_DTYPES = {
    "TorchFusedAwqLinear": (torch.float32, torch.float16),
    "TorchAtenAwqLinear": (torch.float32, torch.float16),
    "TorchCpuAvx512AwqLinear": (torch.bfloat16,),
}


_AWQ_OVERFLOW_AVX512_CLASS = "TorchCpuAvx512AwqLinear"


def _awq_overflow_skip_reason(cls_name):
    """Return why this host cannot run ``cls_name``, or ``None`` when it can."""

    if cls_name == _AWQ_OVERFLOW_AVX512_CLASS and not has_avx512_bf16():
        return f"{_AWQ_OVERFLOW_AVX512_CLASS} requires AVX512-BF16"
    return None


def _require_awq_overflow_case(cls_name):
    reason = _awq_overflow_skip_reason(cls_name)
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.parametrize("cls_name", list(_AWQ_OVERFLOW_ACTIVATION_DTYPES))
def test_cpu_awq_fallback_decodes_overflowing_fp16_scale(cls_name):
    """The dense fallback must decode in a dtype that holds the real weight."""

    _require_awq_overflow_case(cls_name)

    out_features = 32 if cls_name == "TorchCpuAvx512AwqLinear" else 16

    # One module per activation dtype (contracts/kernel/forward-dtype.md).
    for dtype in _AWQ_OVERFLOW_ACTIVATION_DTYPES[cls_name]:
        module = _awq_overflow_fixture(_cpu_awq_class(cls_name), out_features=out_features)
        x = _awq_overflow_input(dtype)
        out = module(x)
        assert out.dtype is dtype
        assert torch.isfinite(out).all()
        torch.testing.assert_close(
            out,
            torch.full_like(out, _AWQ_OVERFLOW_EXPECTED),
            rtol=0,
            atol=0,
        )
        if dtype is not torch.float16:
            out[0, 0].backward()
            assert x.grad is not None
            torch.testing.assert_close(
                x.grad[0, 0],
                torch.tensor(_AWQ_OVERFLOW_WEIGHT, dtype=dtype),
                rtol=0,
                atol=0,
            )

    # The reconstructed weight is call-local; nothing retains a dense copy.
    retained = (
        list(vars(module).values())
        + list(module.buffers())
        + list(module.parameters())
    )
    assert not any(
        isinstance(value, torch.Tensor) and value.shape == (32, out_features)
        for value in retained
    )


@pytest.mark.parametrize("cls_name", list(_AWQ_OVERFLOW_ACTIVATION_DTYPES))
def test_cpu_awq_fallback_compiled_decode_matches_eager(cls_name):
    """A traced fallback must read the same precomputed range answer."""

    _require_awq_overflow_case(cls_name)

    out_features = 32 if cls_name == "TorchCpuAvx512AwqLinear" else 16
    module = _awq_overflow_fixture(_cpu_awq_class(cls_name), out_features=out_features)
    assert module._decode_dtype_for_activation(torch.float16) is torch.float32

    with under_compile():
        assert module._decode_dtype_for_activation(torch.float16) is torch.float32


def test_cpu_awq_overflow_avx512_case_skips_without_hardware(monkeypatch):
    """The AVX512 parameter must skip, not fail, on an unsupported host."""

    monkeypatch.setattr(sys.modules[__name__], "has_avx512_bf16", lambda: False)

    assert _awq_overflow_skip_reason("TorchFusedAwqLinear") is None
    assert _awq_overflow_skip_reason("TorchAtenAwqLinear") is None
    with pytest.raises(pytest.skip.Exception):
        test_cpu_awq_fallback_decodes_overflowing_fp16_scale(_AWQ_OVERFLOW_AVX512_CLASS)
    with pytest.raises(pytest.skip.Exception):
        test_cpu_awq_fallback_compiled_decode_matches_eager(_AWQ_OVERFLOW_AVX512_CLASS)

    monkeypatch.setattr(sys.modules[__name__], "has_avx512_bf16", lambda: True)
    assert _awq_overflow_skip_reason(_AWQ_OVERFLOW_AVX512_CLASS) is None


# Issue #5577: the #5495 fix covered only the checkpoint-layout AWQ decode.
# The live int4pack runtime decode and the GPTQ dense fallback still decoded in
# the FP16 scale dtype, so the same layer returned `NaN` after a no-grad
# warm-up (or on every GPTQ grad forward).
_GPTQ_OVERFLOW_CLASSES = {
    "TorchFusedLinear": "gptqmodel.nn_modules.qlinear.torch_fused",
    "TorchAtenLinear": "gptqmodel.nn_modules.qlinear.torch_aten_kernel",
}


def _gptq_overflow_class(cls_name):
    import importlib

    return getattr(importlib.import_module(_GPTQ_OVERFLOW_CLASSES[cls_name]), cls_name)


def _gptq_overflow_fixture(cls):
    source = nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        source.weight.fill_(_AWQ_OVERFLOW_WEIGHT)
    module = cls(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    )
    module.pack_block(
        source,
        torch.full((32, 1), _AWQ_OVERFLOW_SCALE),
        torch.zeros((32, 1)),
        torch.arange(32, dtype=torch.int32) // 32,
        workers=1,
    )
    if hasattr(module, "_init_wf_unsqueeze_buffers"):
        module._init_wf_unsqueeze_buffers()
    return module.eval()


@pytest.mark.parametrize("cls_name", ["TorchFusedAwqLinear", "TorchAtenAwqLinear"])
def test_cpu_awq_fallback_after_warmup_decodes_overflowing_fp16_scale(cls_name):
    """A no-grad warm-up must not make the next FP16 grad decode `NaN`."""

    module = _awq_overflow_fixture(_cpu_awq_class(cls_name))
    warm = torch.zeros(1, 32, dtype=torch.float16)
    warm[0, 0] = 0.25
    with torch.no_grad():
        module(warm)

    x = _awq_overflow_input(torch.float16)
    out = module(x)
    assert out.requires_grad
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out,
        torch.full_like(out, _AWQ_OVERFLOW_EXPECTED),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("cls_name", list(_GPTQ_OVERFLOW_CLASSES))
@pytest.mark.parametrize("warm", [False, True])
def test_cpu_gptq_fallback_decodes_overflowing_fp16_scale(cls_name, warm):
    """The GPTQ dense and runtime decodes must hold the real FP16 weight."""

    # One module per activation dtype (contracts/kernel/forward-dtype.md);
    # ``warm`` runs a no-grad forward in the same dtype first.
    for dtype in (torch.float32, torch.float16):
        module = _gptq_overflow_fixture(_gptq_overflow_class(cls_name))
        if warm:
            with torch.no_grad():
                module(torch.zeros(1, 32, dtype=dtype))
        x = _awq_overflow_input(dtype)
        out = module(x)
        assert out.requires_grad
        assert out.dtype is dtype
        assert torch.isfinite(out).all()
        torch.testing.assert_close(
            out,
            torch.full_like(out, _AWQ_OVERFLOW_EXPECTED),
            rtol=0,
            atol=0,
        )
        if dtype is not torch.float16:
            out[0, 0].backward()
            assert x.grad is not None
            torch.testing.assert_close(
                x.grad[0, 0],
                torch.tensor(_AWQ_OVERFLOW_WEIGHT, dtype=dtype),
                rtol=0,
                atol=0,
            )
