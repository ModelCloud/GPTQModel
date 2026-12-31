# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the portable QQQ fused-GEMM activation-code scratch.

The fused Triton GEMM consumes an INT8 activation-code plane whose size grows
with the token batch.  Large prefills now quantize and multiply bounded row
chunks into one preallocated output, releasing each chunk's codes before the
next one.  Outputs stay bitwise equal to the unchunked path.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
from tests.kernels.test_qqq_torch_gpu_gemm import (
    GROUP_SIZE,
    IN_FEATURES,
    OUT_FEATURES,
    _build,
    _oracle,
    _require_fused_family,
)


pytestmark = pytest.mark.cuda

MIB = 1024 * 1024
_FORCED_CODE_ELEMENTS = 4096
_FORCED_OUTPUT_ELEMENTS = 4096


def _fast_module(
    in_features: int = 4096,
    out_features: int = 4096,
    *,
    dtype: torch.dtype = torch.bfloat16,
    group_size: int = GROUP_SIZE,
) -> QQQTorchLinear:
    """Build a module without the independent CPU oracle's per-row loop."""

    torch.manual_seed(20261231)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
    module = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    if group_size == in_features:
        scales = torch.rand(out_features, 1, dtype=torch.float16) * 0.02 + 0.005
        module.pack(linear, scales)
    else:
        scales = torch.rand(out_features, in_features // group_size, dtype=torch.float16) * 0.02 + 0.005
        s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(device="cuda").eval()


def _full_gpu_path(module: QQQTorchLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change full-row fused forward, used as the parity reference."""

    rows = module.input_rows(x)
    quant_a, s1 = module.dynamic_quant(x)
    if quant_a.shape != (rows, module.in_features):
        quant_a = quant_a.reshape(rows, module.in_features)
    if s1.shape != (rows, 1):
        s1 = s1.reshape(rows, 1)
    out = module._gpu_qqq_forward(quant_a, s1, x.dtype)
    return out.reshape(x.shape[:-1] + (module.out_features,))


def _force_chunks(monkeypatch) -> None:
    monkeypatch.setattr(qqq_module, "_GPU_ACTIVATION_CODE_CHUNK_ELEMENTS", _FORCED_CODE_ELEMENTS)
    monkeypatch.setattr(
        qqq_module,
        "_GPU_ACTIVATION_OUTPUT_CHUNK_ELEMENTS",
        _FORCED_OUTPUT_ELEMENTS,
    )


def test_prefill_bounds_activation_code_scratch(monkeypatch):
    """8192 x 4096 prefill must not keep the full 32 MiB code plane live."""

    _require_fused_family()
    module = _fast_module(4096, 4096, dtype=torch.bfloat16)
    x = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")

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
    # The pre-change full plane peaks at 96 MiB (64 MiB output + 32 MiB codes).
    assert peak < 84 * MIB, f"prefill peak {peak / MIB:.2f} MiB"
    assert calls == [4096, 4096]

    # Small and mid batches keep the single full-row path; only large prefills
    # are split, with row chunks aligned to the GEMM launch tile.
    assert module._gpu_activation_chunk_rows(x[:1], 1) is None
    assert module._gpu_activation_chunk_rows(x[:16], 16) is None
    assert module._gpu_activation_chunk_rows(x[:512], 512) is None
    assert module._gpu_activation_chunk_rows(x[:2048], 2048) is None
    assert module._gpu_activation_chunk_rows(x[:4096], 4096) is None
    assert module._gpu_activation_chunk_rows(x, 8192) == 4096


@pytest.mark.parametrize("group_size", [GROUP_SIZE, -1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_chunked_forward_matches_full_path_and_oracle(monkeypatch, group_size, dtype, bias):
    """Every chunked launch must reproduce the full-row path bit for bit."""

    _require_fused_family()
    _force_chunks(monkeypatch)
    module, codes, raw_scales, s_extra = _build(group_size, dtype, bias=bias)
    x = torch.randn(64, IN_FEATURES, dtype=dtype, device="cuda")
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

    assert calls == [32, 32]
    assert actual.dtype is dtype
    assert actual.shape == (64, OUT_FEATURES)
    expected = _full_gpu_path(module, x)
    assert torch.equal(actual, expected)
    oracle = _oracle(module, codes, raw_scales, s_extra, x, dtype)
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("layout", ["batch_tail", "leading_singleton"])
def test_chunked_noncontiguous_nd_activation_matches_full_path(monkeypatch, layout):
    """Strided 3-D views must keep row order across chunks."""

    _require_fused_family()
    _force_chunks(monkeypatch)
    module, _, _, _ = _build(GROUP_SIZE, torch.bfloat16, in_features=IN_FEATURES, out_features=OUT_FEATURES)
    if layout == "batch_tail":
        base = torch.randn(32, 2, IN_FEATURES, dtype=torch.bfloat16, device="cuda")
        x = base.permute(1, 0, 2)  # [2, 32, 512]
    else:
        base = torch.randn(64, 2, IN_FEATURES, dtype=torch.bfloat16, device="cuda")
        x = base[:, :1, :]  # [64, 1, 512]
    assert not x.is_contiguous()

    with torch.inference_mode():
        module(x[:1].contiguous())
        actual = module(x)
        expected = _full_gpu_path(module, x)
        contiguous = module(x.contiguous())

    assert torch.equal(actual, expected)
    assert torch.equal(actual, contiguous)
    assert actual.dtype is torch.bfloat16


def test_compiled_chunked_prefill_matches_eager(monkeypatch):
    """A compiled large prefill must use the same chunked graph semantics."""

    _require_fused_family()
    _force_chunks(monkeypatch)
    module, _, _, _ = _build(GROUP_SIZE, torch.float16, bias=True)
    x = torch.randn(64, IN_FEATURES, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        module(x[:1])
        eager = module(x)
        compiled = torch.compile(module.forward, fullgraph=True, backend="inductor")
        actual = compiled(x)
    torch.cuda.synchronize()
    assert torch.equal(actual, eager)
    assert actual.dtype is torch.float16
