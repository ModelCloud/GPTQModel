# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the native QQQ prefill activation-code scratch.

``QQQLinear.forward`` used to quantize the whole activation batch into an INT8
code plane before one native GEMM launch.  Large prefills now quantize and
multiply bounded row chunks into one preallocated output, releasing each
chunk's codes before the next one while keeping the reduce scratch no larger
than the full-batch call it replaces.  Outputs stay bitwise equal.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, mul
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize
from gptqmodel.utils.qqq import qqq_runtime_available, qqq_runtime_error
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.cuda

MIB = 1024 * 1024
_FORCED_ELEMENTS = 4096


def _require_qqq() -> None:
    if not requires_nvidia_cuda():
        pytest.skip("NVIDIA CUDA required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")


def _build(
    in_features: int,
    out_features: int,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    bias: bool = False,
    seed: int = 20261231,
) -> QQQLinear:
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
        if bias:
            linear.bias.normal_(0, 0.05)
    module = QQQLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=False,
    )
    if group_size == -1:
        scales = torch.rand(out_features, 1, dtype=torch.float16) * 0.02 + 0.005
        module.pack(linear, scales)
    else:
        groups = in_features // group_size
        scales = torch.rand(out_features, groups, dtype=torch.float16) * 0.02 + 0.005
        s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(device="cuda").eval()


def _full_forward(module: QQQLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change full-row native forward, used as the parity reference."""

    rows = module.input_rows(x)
    out_shape = x.shape[:-1] + (module.out_features,)
    quant_a, s1 = module.dynamic_quant(x)
    if quant_a.shape != (rows, x.shape[-1]):
        quant_a = quant_a.reshape(rows, x.shape[-1])
    if s1.shape != (rows, 1):
        s1 = s1.reshape(rows, 1)
    out = torch.empty(rows, module.out_features, dtype=x.dtype, device=x.device)
    mul(
        quant_a,
        module.B,
        module._reduce_scratch(x.device, rows=rows),
        out,
        s1,
        module.s_channel,
        module.s_group,
        module._split_k_locks(x.device),
        max_par=module.max_par,
        bias=module._kernel_bias(x.device),
    )
    return out.reshape(out_shape)


def _oracle(module: QQQLinear, x: torch.Tensor) -> torch.Tensor:
    """Independent FP64 decode and integer GEMM over the checkpoint words."""

    packed = module.B
    packed_u32 = packed.to(torch.int64)
    packed_u32 = torch.where(packed_u32 < 0, packed_u32 + (1 << 32), packed_u32)
    divisors = torch.tensor(
        [1, 16, 256, 4096, 65536, 1048576, 16777216, 268435456],
        dtype=torch.int64,
        device=packed.device,
    )
    quotients = torch.floor_divide(packed_u32.unsqueeze(-1), divisors)
    lanes = (quotients - torch.floor_divide(quotients, 16) * 16).reshape(
        packed.shape[0], packed.shape[1] * 8
    )
    perm_i = module._perm_i.to(device=packed.device)
    codes = lanes.reshape(-1, perm_i.numel())[:, perm_i].reshape(
        module.in_features // module.tile, module.out_features * module.tile
    )
    codes = (
        codes.reshape(
            module.in_features // module.tile,
            module.out_features // module.tile,
            module.tile,
            module.tile,
        )
        .permute(0, 2, 1, 3)
        .reshape(module.in_features, module.out_features)
    )
    if module.group_size != module.in_features:
        s_group = module._unpermute_scales(
            module.s_group, module._scale_perm_i
        ).to(torch.float64)
        group_idx = torch.div(
            torch.arange(module.in_features, dtype=torch.int64, device=codes.device),
            module.group_size,
            rounding_mode="floor",
        )
        weight = (
            ((codes.to(torch.float64) - 8.0) * s_group[group_idx])
            .round()
            .clamp(-128.0, 127.0)
        )
        channel = module._unpermute_scales(
            module.s_channel, module._scale_perm_single_i
        ).to(torch.float64)
    else:
        signed = torch.where(codes >= 8, codes - 16, codes).to(torch.float64) * 16.0
        weight = signed
        channel = module._unpermute_scales(
            module.s_channel, module._scale_perm_single_i
        ).to(torch.float64)
    activation, activation_scale = qqq_activation_quantize(
        x.reshape(-1, x.shape[-1])
    )
    # The integer dot product is exact; apply the documented FP32 scale
    # epilogue order and the single output cast on top of an FP64 oracle.
    accum = torch.matmul(
        activation.to(torch.float64), weight.to(torch.float64)
    ).to(torch.float32)
    s1 = activation_scale.to(torch.float32)
    channel = channel.to(torch.float32)
    # The native kernel multiplies the channel scale first and only falls back
    # to the activation-first order when that intermediate overflows.
    scaled = (accum * channel) * s1
    alternate = (accum * s1) * channel
    result = torch.where(
        torch.isinf(scaled) & torch.isfinite(channel), alternate, scaled
    )
    if module.bias is not None:
        result = result + module.bias.to(torch.float32)
    return result.to(x.dtype).reshape(*x.shape[:-1], module.out_features)


def _peak_mib(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / MIB


def test_native_prefill_bounds_activation_code_scratch(monkeypatch):
    """8192 x 14336 prefill must not keep the full 112 MiB code plane live."""

    _require_qqq()
    module = _build(14336, 4096, dtype=torch.bfloat16)
    x = torch.randn(8192, 14336, dtype=torch.bfloat16, device="cuda")

    calls = []
    original = module.dynamic_quant

    def counted(value):
        calls.append(value.shape[0])
        return original(value)

    monkeypatch.setattr(module, "dynamic_quant", counted)
    with torch.inference_mode():
        module(x[:1])
        calls.clear()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    assert actual.shape == (8192, 4096)
    assert actual.dtype is torch.bfloat16
    # The pre-change full plane peaks at 176 MiB on a 128-SM RTX 4090 (64 MiB
    # output + 112 MiB codes) and at 192 MiB where the 1024-row C scratch is
    # required.  The chunked path holds 64 MiB output + 59 MiB codes plus any
    # C rows the full batch already required.
    assert peak < 150 * MIB, f"prefill peak {peak / MIB:.2f} MiB"
    assert calls == [4096, 4096]

    # Small and mid batches keep the single full-row path.
    assert module._native_activation_chunk_rows(x[:1], 1) is None
    assert module._native_activation_chunk_rows(x[:512], 512) is None
    assert module._native_activation_chunk_rows(x[:2048], 2048) is None
    assert module._native_activation_chunk_rows(x[:4096], 4096) is None

    # The geometry guard keeps the chunk's C allocation no wider than the full
    # batch it replaces.
    wide = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")
    wide_module = _build(4096, 14336, dtype=torch.bfloat16)
    wide_chunk = wide_module._native_activation_chunk_rows(wide, 8192)
    assert wide_chunk is not None and 1024 <= wide_chunk < 8192


def _force_chunks(monkeypatch) -> None:
    monkeypatch.setattr(
        qqq_module, "_GPU_ACTIVATION_CODE_CHUNK_ELEMENTS", _FORCED_ELEMENTS
    )
    monkeypatch.setattr(
        qqq_module,
        "_GPU_ACTIVATION_OUTPUT_CHUNK_ELEMENTS",
        _FORCED_ELEMENTS,
    )


@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_chunked_native_forward_matches_full_path_and_oracle(
    monkeypatch, group_size, dtype, bias
):
    """Every chunked launch must reproduce the full-row path bit for bit."""

    _require_qqq()
    _force_chunks(monkeypatch)
    in_features = 512
    out_features = 256
    module = _build(
        in_features,
        out_features,
        group_size=group_size,
        dtype=dtype,
        bias=bias,
    )
    module.max_par = 1
    x = torch.randn(128, in_features, dtype=dtype, device="cuda")
    calls = []
    original = module.dynamic_quant

    def counted(value):
        calls.append(value.shape[0])
        return original(value)

    monkeypatch.setattr(module, "dynamic_quant", counted)
    with torch.inference_mode():
        module(x[:1])
        calls.clear()
        actual = module(x)
        assert calls == [64, 64]
        expected = _full_forward(module, x)
        oracle = _oracle(module, x)

    assert actual.dtype is dtype
    assert actual.shape == (128, out_features)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual.float(), oracle.float(), rtol=0, atol=0)
    normalized = (actual.double() - oracle.double()).norm() / oracle.double().norm().clamp_min(1e-12)
    assert normalized < 1e-6


@pytest.mark.parametrize("layout", ["batch_tail", "leading_singleton"])
def test_chunked_noncontiguous_native_activation_matches_full_path(
    monkeypatch, layout
):
    """Strided N-D views must keep flattened row order across chunks."""

    _require_qqq()
    _force_chunks(monkeypatch)
    module = _build(512, 256, dtype=torch.bfloat16)
    module.max_par = 1
    if layout == "batch_tail":
        base = torch.randn(64, 2, 512, dtype=torch.bfloat16, device="cuda")
        x = base.permute(1, 0, 2)  # [2, 64, 512]
    else:
        base = torch.randn(128, 2, 512, dtype=torch.bfloat16, device="cuda")
        x = base[:, :1, :]  # [128, 1, 512]
    assert not x.is_contiguous()

    with torch.inference_mode():
        module(x[:1].contiguous())
        actual = module(x)
        expected = _full_forward(module, x)
        contiguous = module(x.contiguous())

    assert torch.equal(actual, expected)
    assert torch.equal(actual, contiguous)
    assert actual.dtype is torch.bfloat16


def test_small_decode_keeps_single_call(monkeypatch):
    """Decode and smaller batches must not pay the chunk loop."""

    _require_qqq()
    module = _build(4096, 4096, dtype=torch.bfloat16)
    x = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda")
    calls = []
    original = module.dynamic_quant

    def counted(value):
        calls.append(value.shape[0])
        return original(value)

    monkeypatch.setattr(module, "dynamic_quant", counted)
    with torch.inference_mode():
        module(x)
    assert calls == [16]
    assert module._native_activation_chunk_rows(x, 16) is None
