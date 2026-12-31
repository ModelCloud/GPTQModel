# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the portable block-scale FP8 lean staging.

The portable block branch of ``TorchFP8Linear._forward_lean_scaled_matmul``
used to cast the whole ``[out, in]`` FP8 weight to the activation dtype and
hold its full FP32 product before one GEMM.  It runs for payloads the native
block decode cannot serve: ``torch.compile``/``export``, non-contiguous
activations, CUDA-graph capture without a warmed block plan, and ROCm targets
whose native cast is bit-exact.  Output columns are independent in the block
decode, the FP32-reduced GEMM and the bias, so the portable path now decodes
one block-aligned output-column panel at a time under the same 80 MiB budget
as the single-pass block decode.

These tests pin the panel trigger, the peak transient allocation, independent
FP64-oracle parity, exact-fixture bitwise equality across a tile boundary, the
differentiable bias path, CUDA-graph replay and the eligibility check ordering.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)
_MIB = 1024 * 1024
_BUDGET = 80 * _MIB


def _make_kernel(
    out_features: int,
    in_features: int,
    *,
    codes: torch.Tensor | None = None,
    scale: torch.Tensor | float = 1.0,
    bias: torch.Tensor | None = None,
    semantics: str = "inverse",
) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        format="float8_e4m3fn",
        weight_scale_method="block",
        weight_block_size=(128, 128),
        weight_scale_semantics=semantics,
        register_buffers=False,
    )
    if codes is None:
        codes = torch.ones((out_features, in_features), dtype=torch.float32)
    module.register_buffer("weight", codes.to(torch.float8_e4m3fn))
    if isinstance(scale, torch.Tensor):
        scale_tensor = scale.to(torch.float32)
    else:
        scale_tensor = torch.full(
            (out_features // 128, in_features // 128),
            scale,
            dtype=torch.float32,
        )
    module.register_buffer("weight_scale_inv", scale_tensor)
    module.register_buffer("bias", None if bias is None else bias.to(torch.float32))
    module._invalidate_compiled()
    return module.to("cuda").eval()


def _peak_cuda_mib(fn) -> float:
    with torch.inference_mode():
        output = fn()
        del output
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB
        del output
    torch.cuda.empty_cache()
    return peak


def _matmul_calls(monkeypatch) -> list[int]:
    calls: list[int] = []
    original = fp8_module.matmul_fp32_reduce

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fp8_module, "matmul_fp32_reduce", counted)
    return calls


@_CUDA
def test_fp8_lean_block_portable_bounds_peak_scratch(monkeypatch):
    out_features, in_features, rows = 14336, 4096, 2048
    module = _make_kernel(out_features, in_features, scale=1.0)
    base = torch.ones(
        (rows, in_features + 1), dtype=torch.bfloat16, device="cuda"
    )
    x = base[:, :in_features]
    assert not x.is_contiguous()
    calls = _matmul_calls(monkeypatch)

    with torch.inference_mode():
        actual = module(x)
    # The portable path must split the 14336-wide projection into bounded
    # output-column panels instead of one whole-weight cast and GEMM.
    assert len(calls) >= 2, (
        "the portable block path did not split its output columns into panels"
    )
    assert actual.dtype == torch.bfloat16
    assert actual.shape == (rows, out_features)
    assert float(actual[0, 0]) == float(in_features)
    assert float(actual[-1, -1]) == float(in_features)

    peak = _peak_cuda_mib(lambda: module(x))
    # Before the fix this shape held the 112 MiB BF16 weight cast, the 112 MiB
    # FP32 product and the output together (about 280 MiB).
    assert peak < 200.0, f"portable block lean peak was {peak:.2f} MiB"


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("bias_kind", ["none", "row", "broadcast"])
def test_fp8_lean_block_tiled_path_matches_fp64_oracle(
    monkeypatch, dtype, semantics, bias_kind
):
    out_features, in_features, rows = 1024, 512, 257
    generator = torch.Generator(device="cuda").manual_seed(23)
    codes = (
        torch.rand((out_features, in_features), generator=generator, device="cuda")
        * 2.0
        - 1.0
    ).to(torch.float8_e4m3fn)
    scale = (
        torch.rand(
            (out_features // 128, in_features // 128),
            generator=generator,
            device="cuda",
        )
        + 0.5
    )
    if bias_kind == "none":
        bias = None
    elif bias_kind == "row":
        bias = torch.rand(out_features, generator=generator, device="cuda") - 0.5
    else:
        bias = (
            torch.rand(1, out_features, generator=generator, device="cuda") - 0.5
        )
    module = _make_kernel(
        out_features,
        in_features,
        codes=codes,
        scale=scale,
        bias=bias,
        semantics=semantics,
    )
    base = torch.randn(
        (rows, in_features + 1), generator=generator, device="cuda", dtype=dtype
    )
    x = base[:, :in_features]
    calls = _matmul_calls(monkeypatch)
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )

    with torch.inference_mode():
        actual = module(x)
    assert len(calls) >= 2
    assert actual.dtype == dtype

    weight64 = module.weight.to(torch.float64)
    scale64 = module.weight_scale_inv.to(torch.float64)
    blocks = weight64.reshape(
        out_features // 128, 128, in_features // 128, 128
    )
    if semantics == "inverse":
        decoded = blocks / scale64[:, None, :, None]
    else:
        decoded = blocks * scale64[:, None, :, None]
    expected = x.to(torch.float64) @ decoded.reshape(
        out_features, in_features
    ).t()
    if bias is not None:
        expected = expected + bias.to(torch.float64)

    limit = 2e-3 if dtype == torch.float16 else 8e-3
    relative = (
        (actual.to(torch.float64) - expected).abs().max() / expected.abs().max()
    )
    assert float(relative) <= limit


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
def test_fp8_lean_block_tiled_fixture_is_bitwise_equal(
    monkeypatch, dtype, semantics
):
    out_features, in_features, rows = 1024, 512, 257
    codes = torch.full((out_features, in_features), 2.0, dtype=torch.float32)
    scale_value = 2.0 if semantics == "inverse" else 0.5
    bias = torch.ones(out_features, dtype=torch.float32)
    module = _make_kernel(
        out_features,
        in_features,
        codes=codes,
        scale=scale_value,
        bias=bias,
        semantics=semantics,
    )
    base = torch.ones((rows, in_features + 1), dtype=dtype, device="cuda")
    x = base[:, :in_features]

    with torch.inference_mode():
        monkeypatch.setattr(
            fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", 1 << 60, raising=False
        )
        full = module(x)
        monkeypatch.setattr(
            fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
        )
        tiled = module(x)

    assert tiled.shape == full.shape
    assert tiled.dtype == dtype
    torch.testing.assert_close(tiled, full, rtol=0, atol=0)
    # Each element is sum(1 * 1) over K = 512, plus a unit bias.
    torch.testing.assert_close(
        tiled, torch.full_like(tiled, float(in_features + 1)), rtol=0, atol=0
    )


@_CUDA
def test_fp8_lean_block_tiled_bias_gradient_matches_full_width(monkeypatch):
    out_features, in_features, rows = 1024, 512, 257
    bias = torch.ones(out_features, dtype=torch.float32)
    module = _make_kernel(
        out_features, in_features, scale=128.0, bias=bias
    )
    module.bias.requires_grad_(True)
    base = torch.ones((rows, in_features + 1), dtype=torch.bfloat16, device="cuda")
    x = base[:, :in_features]

    def run(budget: int):
        monkeypatch.setattr(
            fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", budget, raising=False
        )
        module.zero_grad(set_to_none=True)
        output = module(x)
        loss = output.float().sum()
        (grad_bias,) = torch.autograd.grad(loss, (module.bias,))
        return output.detach(), grad_bias.detach()

    tiled_out, tiled_grad = run(_MIB)
    full_out, full_grad = run(1 << 60)
    torch.testing.assert_close(tiled_out, full_out, rtol=0, atol=0)
    torch.testing.assert_close(tiled_grad, full_grad, rtol=0, atol=0)
    torch.testing.assert_close(
        tiled_grad, torch.full_like(tiled_grad, float(rows)), rtol=0, atol=0
    )


@_CUDA
def test_fp8_lean_block_tiled_path_is_cuda_graph_capturable(monkeypatch):
    out_features, in_features, rows = 1024, 512, 257
    module = _make_kernel(out_features, in_features, scale=128.0)
    base = torch.randn((rows, in_features + 1), dtype=torch.bfloat16, device="cuda")
    static = base[:, :in_features]
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )

    with torch.inference_mode():
        eager = module(static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(static)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        changed = torch.randn_like(base)
        base.copy_(changed)
        graph.replay()
        torch.cuda.synchronize()
        expected = module(static)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@_CUDA
def test_fp8_lean_block_tiled_path_is_fullgraph_compilable(monkeypatch):
    out_features, in_features, rows = 1024, 512, 257
    module = _make_kernel(out_features, in_features, scale=128.0)
    x = torch.ones((rows, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", _MIB, raising=False
    )
    calls = _matmul_calls(monkeypatch)

    with torch.inference_mode():
        module(x)  # warm the payload bound before tracing
        calls.clear()
        compiled = torch.compile(
            module._forward_dequant_matmul, fullgraph=True, backend="eager"
        )
        actual = compiled(x)
    assert len(calls) >= 2, (
        "the compiled portable block path did not trace its output-column panels"
    )
    assert actual.dtype == x.dtype
    expected = torch.full_like(actual, float(in_features / 128))
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


class _FullWeightCastProbe(TorchDispatchMode):
    def __init__(self, numel: int, dtype: torch.dtype):
        super().__init__()
        self.numel = numel
        self.dtype = dtype
        self.hits: list[int] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        target_dtype = None
        if func is torch.ops.aten._to_copy.default:
            target_dtype = kwargs.get("dtype")
        elif func is torch.ops.aten.to.dtype:
            target_dtype = args[1] if len(args) > 1 else kwargs.get("dtype")
        if target_dtype is not None and args:
            source = args[0]
            if (
                isinstance(source, torch.Tensor)
                and source.numel() == self.numel
                and target_dtype == self.dtype
            ):
                self.hits.append(source.numel())
        return func(*args, **kwargs)


@_CUDA
def test_fp8_lean_block_checks_native_eligibility_before_cast(monkeypatch):
    out_features, in_features = 1024, 512
    module = _make_kernel(out_features, in_features, scale=128.0)
    x = torch.ones((8, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(module, "_block_decode_eligible", lambda *a, **k: True)

    calls: list[int] = []

    def sentinel(value, bias=None):
        calls.append(1)
        return torch.zeros(
            (value.shape[0], out_features), dtype=value.dtype, device=value.device
        )

    monkeypatch.setattr(module, "_forward_block_decode", sentinel)
    probe = _FullWeightCastProbe(module.weight.numel(), x.dtype)
    with torch.inference_mode(), probe:
        output = module._forward_lean_scaled_matmul(x)
    assert calls == [1], "the native block decode was not selected"
    assert output.shape == (8, out_features)
    assert probe.hits == [], (
        "the portable block path cast the whole weight before checking native eligibility"
    )
