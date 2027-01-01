# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the FP8 block-scale fallback staging scratch.

The block-scale W8A16/W8A8 fallbacks used to decode the whole ``[out, in]``
weight plane beside the full activation and product planes. Output columns and
activation rows are independent, so the fallback now decodes bounded panels
and writes each result directly into the activation-dtype output.

These tests pin the peak transient memory on CPU and CUDA, independent FP64
oracle parity over padded and divisible block grids, small-M decode and
large-M prefill, deterministic repeated calls, differentiable fallback parity,
and the release of every decoded panel after the forward.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_MIB = 1024 * 1024


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_cpu_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    for _ in range(rounds):
        gc.collect()
        baseline = _rss_bytes()
        observed = [0]
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                observed[0] = max(observed[0], _rss_bytes())
                time.sleep(0.001)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            output = fn()
            del output
            gc.collect()
        finally:
            stop.set()
            sampler.join(timeout=1)
        peak = max(peak, max(0, observed[0] - baseline) / _MIB)
    return peak


def _peak_cuda_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    with torch.inference_mode():
        for _ in range(rounds):
            output = fn()
            del output
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            output = fn()
            torch.cuda.synchronize()
            peak = max(
                peak,
                (torch.cuda.max_memory_allocated() - baseline) / _MIB,
            )
            del output
    torch.cuda.empty_cache()
    return peak


def _make_kernel(
    out_features: int,
    in_features: int,
    *,
    device: str = "cpu",
    per_token: bool = False,
    semantics: str = "inverse",
    bias_kind: str = "none",
    block: tuple[int, int] = (128, 128),
    seed: int = 23,
) -> TorchFP8Linear:
    generator = torch.Generator(device=device).manual_seed(seed)
    codes = (
        torch.rand(
            (out_features, in_features),
            generator=generator,
            device=device,
        )
        * 2.0
        - 1.0
    ).to(torch.float8_e4m3fn)
    block_rows, block_cols = block
    scale = (
        torch.rand(
            (
                (out_features + block_rows - 1) // block_rows,
                (in_features + block_cols - 1) // block_cols,
            ),
            generator=generator,
            device=device,
        )
        + 0.5
    )
    if bias_kind == "none":
        bias = None
    elif bias_kind == "row":
        bias = torch.rand(out_features, generator=generator, device=device) - 0.5
    elif bias_kind == "broadcast":
        bias = torch.rand((1, out_features), generator=generator, device=device) - 0.5
    else:
        raise ValueError(f"unknown bias kind: {bias_kind}")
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
        weight_block_size=block,
        weight_scale_semantics=semantics,
        activation_quant_method="per_token" if per_token else "none",
        register_buffers=False,
    )
    module.register_buffer("weight", codes)
    module.register_buffer("weight_scale_inv", scale.to(torch.float32))
    module.register_buffer("bias", None if bias is None else bias.to(torch.float32))
    module._invalidate_compiled()
    module = module.to(device).eval()
    if per_token:
        module._scaled_mm_hard_disabled = True
    module.post_init()
    return module


def _force_block_tiling(monkeypatch) -> None:
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_FULL_BYTES", 1, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_ACT_BYTES", 32 * 1024, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_PANEL_BYTES", 64 * 1024, raising=False)


def _force_w8a8_tiling(monkeypatch) -> None:
    monkeypatch.setattr(fp8_module, "_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES", 1, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_W8A8_BLOCK_ACT_BYTES", 16 * 1024, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_PANEL_BYTES", 64 * 1024, raising=False)


def _decoded_weight_fp64(module: TorchFP8Linear) -> torch.Tensor:
    """Independent block-grid decode in FP64."""

    weight = module.weight.to(torch.float64)
    scale = module.weight_scale_inv.to(torch.float64)
    out_features, in_features = weight.shape
    block_rows, block_cols = (int(v) for v in module.weight_block_size)
    row_blocks = torch.arange(out_features, device=weight.device) // block_rows
    col_blocks = torch.arange(in_features, device=weight.device) // block_cols
    block_scale = scale[row_blocks[:, None], col_blocks[None, :]]
    if module.weight_scale_semantics == "multiplier":
        return weight * block_scale
    return weight / block_scale


def _oracle_relative_error(
    module: TorchFP8Linear,
    x: torch.Tensor,
    actual: torch.Tensor,
) -> float:
    decoded = _decoded_weight_fp64(module)
    if module.activation_quant_method == "per_token":
        x_q, scale_a = module._quantize_input_for_scaled_mm(x)
        expected = x_q.to(torch.float64) @ decoded.t()
        expected = expected * scale_a.to(torch.float64)
    else:
        expected = x.to(torch.float64) @ decoded.t()
    if module.bias is not None:
        bias = module.bias.to(torch.float64)
        if bias.ndim == 2 and bias.shape[0] == 1:
            bias = bias.reshape(-1)
        expected = expected + bias
    error = (actual.to(torch.float64) - expected).abs().max()
    return float(error / expected.abs().max().clamp_min(1e-12))


def _error_limit(dtype: torch.dtype) -> float:
    if dtype == torch.float16:
        return 2e-3
    if dtype == torch.bfloat16:
        return 8e-3
    if dtype == torch.float32:
        return 2e-5
    raise AssertionError(f"unexpected dtype {dtype}")


def _run_with_cuda_autocast(module, x, dtype):
    if x.device.type == "cuda":
        with torch.autocast("cuda", dtype=dtype):
            return module(x)
    return module(x)


@_CUDA
@pytest.mark.parametrize(
    "rows,limit",
    [(1, 128.0), (2048, 224.0)],
    ids=["decode", "prefill"],
)
def test_fp8_block_cuda_w8a16_fallback_peak_is_bounded(rows, limit):
    out_features, in_features = 14336, 4096
    module = _make_kernel(out_features, in_features, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return module(x)

    peak = _peak_cuda_mib(run)
    assert peak < limit, f"W8A16 autocast rows={rows} peak {peak:.2f} MiB exceeded {limit:.2f}"


@_CUDA
@pytest.mark.parametrize(
    "rows,limit",
    [(1, 96.0), (2048, 200.0)],
    ids=["decode", "prefill"],
)
def test_fp8_block_cuda_padded_w8a16_peak_is_bounded(rows, limit):
    out_features, in_features = 14335, 4095
    module = _make_kernel(out_features, in_features, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    peak = _peak_cuda_mib(lambda: module(x))
    assert peak < limit, f"padded W8A16 rows={rows} peak {peak:.2f} MiB exceeded {limit:.2f}"


@_CUDA
def test_fp8_block_cuda_padded_w8a8_peak_is_bounded():
    out_features, in_features = 14335, 4095
    per_token = _make_kernel(out_features, in_features, device="cuda", per_token=True)
    x = torch.randn((2048, in_features), dtype=torch.bfloat16, device="cuda")
    peak = _peak_cuda_mib(lambda: per_token(x))
    assert peak < 260.0, f"padded W8A8 M=2048 peak {peak:.2f} MiB exceeded 260"


def test_fp8_block_cpu_w8a16_peak_is_bounded():
    module = _make_kernel(8192, 4096, device="cpu")
    x = torch.randn((1, 4096), dtype=torch.bfloat16)
    with torch.inference_mode():
        peak = _peak_cpu_mib(lambda: module(x))
    assert peak < 112.0, f"CPU W8A16 peak {peak:.2f} MiB exceeded 112"


def test_fp8_block_cpu_w8a8_peak_is_bounded():
    per_token = _make_kernel(8192, 4096, device="cpu", per_token=True)
    x = torch.randn((16, 4096), dtype=torch.bfloat16)
    with torch.inference_mode():
        peak = _peak_cpu_mib(lambda: per_token(x))
    assert peak < 112.0, f"CPU W8A8 peak {peak:.2f} MiB exceeded 112"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("shape", [(256, 256), (385, 257)], ids=["divisible", "padded"])
@pytest.mark.parametrize("rows", [17, 257], ids=["decode", "prefill"])
def test_fp8_block_w8a16_tiled_fallback_matches_fp64_oracle(monkeypatch, device, dtype, semantics, shape, rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    out_features, in_features = shape
    module = _make_kernel(out_features, in_features, device=device, semantics=semantics)
    x = torch.randn((rows, in_features), dtype=dtype, device=device)
    _force_block_tiling(monkeypatch)
    with torch.inference_mode():
        actual = _run_with_cuda_autocast(module, x, dtype)
    assert actual.dtype == dtype
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(dtype), (
        f"W8A16 {device} {dtype} {semantics} {shape} M={rows}: relative error {relative:.6g}"
    )


@_CUDA
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("shape", [(256, 256), (385, 257)], ids=["divisible", "padded"])
@pytest.mark.parametrize("rows", [17, 257], ids=["decode", "prefill"])
def test_fp8_block_w8a16_portable_tiled_matches_fp64_oracle(monkeypatch, dtype, semantics, shape, rows):
    out_features, in_features = shape
    module = _make_kernel(out_features, in_features, device="cuda", semantics=semantics)
    base = torch.randn((rows, in_features + 1), dtype=dtype, device="cuda")
    x = base[:, :in_features]
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_DECODE_SCRATCH_BYTES", 64 * 1024, raising=False)
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == dtype
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(dtype), (
        f"portable W8A16 {dtype} {semantics} {shape} M={rows}: relative error {relative:.6g}"
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
@pytest.mark.parametrize("shape", [(256, 256), (385, 257)], ids=["divisible", "padded"])
@pytest.mark.parametrize("rows", [17, 257], ids=["decode", "prefill"])
def test_fp8_block_w8a8_tiled_fallback_matches_fp64_oracle(monkeypatch, device, dtype, semantics, shape, rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    out_features, in_features = shape
    module = _make_kernel(
        out_features,
        in_features,
        device=device,
        per_token=True,
        semantics=semantics,
    )
    x = torch.randn((rows, in_features), dtype=dtype, device=device)
    _force_w8a8_tiling(monkeypatch)
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == dtype
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(dtype), (
        f"W8A8 {device} {dtype} {semantics} {shape} M={rows}: relative error {relative:.6g}"
    )


@pytest.mark.parametrize("bias_kind", ["row", "broadcast"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("semantics", ["inverse", "multiplier"])
def test_fp8_block_w8a16_bias_tiling_matches_fp64_oracle(monkeypatch, bias_kind, device, semantics):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    out_features, in_features = 385, 257
    module = _make_kernel(
        out_features,
        in_features,
        device=device,
        bias_kind=bias_kind,
        semantics=semantics,
    )
    x = torch.randn((33, in_features), dtype=torch.bfloat16, device=device)
    _force_block_tiling(monkeypatch)
    with torch.inference_mode():
        actual = _run_with_cuda_autocast(module, x, torch.bfloat16)
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(torch.bfloat16), (
        f"W8A16 bias {bias_kind} {device} {semantics}: relative error {relative:.6g}"
    )


@pytest.mark.parametrize("bias_kind", ["row", "broadcast"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fp8_block_w8a8_bias_tiling_matches_fp64_oracle(monkeypatch, bias_kind, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    out_features, in_features, rows = 385, 257, 33
    module = _make_kernel(
        out_features,
        in_features,
        device=device,
        per_token=True,
        bias_kind=bias_kind,
    )
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device=device)
    _force_w8a8_tiling(monkeypatch)
    with torch.inference_mode():
        actual = module(x)
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(torch.bfloat16), f"W8A8 bias {bias_kind} {device}: relative error {relative:.6g}"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fp8_block_row_outer_tiling_matches_fp64_oracle(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    out_features = in_features = 257
    rows = 1024
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device=device)
    module = _make_kernel(out_features, in_features, device=device)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_FULL_BYTES", 1, raising=False)
    monkeypatch.setattr(
        fp8_module,
        "_FP8_BLOCK_FALLBACK_ACT_BYTES",
        256 * in_features * 4,
        raising=False,
    )
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_PANEL_BYTES", 300 * 1024, raising=False)
    with torch.inference_mode():
        actual = _run_with_cuda_autocast(module, x, torch.bfloat16)
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(torch.bfloat16), f"row-outer W8A16 {device}: relative error {relative:.6g}"

    per_token = _make_kernel(out_features, in_features, device=device, per_token=True)
    monkeypatch.setattr(fp8_module, "_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES", 1, raising=False)
    monkeypatch.setattr(
        fp8_module,
        "_FP8_W8A8_BLOCK_ACT_BYTES",
        256 * in_features * 4,
        raising=False,
    )
    with torch.inference_mode():
        actual = per_token(x)
    relative = _oracle_relative_error(per_token, x, actual)
    assert relative <= _error_limit(torch.bfloat16), f"row-outer W8A8 {device}: relative error {relative:.6g}"


@_CUDA
def test_fp8_block_decode_chunked_partial_grid_matches_fp64_oracle(
    monkeypatch,
):
    out_features, in_features, rows = 385, 257, 17
    module = _make_kernel(out_features, in_features, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_FULL_BYTES", 1, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_ACT_BYTES", 32 * 1024, raising=False)
    monkeypatch.setattr(fp8_module, "_FP8_BLOCK_FALLBACK_PANEL_BYTES", 300 * 1024, raising=False)
    monkeypatch.setattr(
        fp8_module,
        "_FP8_BLOCK_PANEL_CHUNK_BYTES",
        128 * in_features * 8,
        raising=False,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual = module(x)
    relative = _oracle_relative_error(module, x, actual)
    assert relative <= _error_limit(torch.bfloat16), f"chunked padded W8A16 relative error {relative:.6g}"


@_CUDA
def test_fp8_block_fp32_fallback_grad_matches_legacy(monkeypatch):
    out_features, in_features, rows = 385, 257, 129
    module = _make_kernel(
        out_features,
        in_features,
        device="cuda",
        bias_kind="row",
    )
    module.bias.requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(37)
    x_base = torch.randn(
        (rows, in_features),
        generator=generator,
        dtype=torch.bfloat16,
        device="cuda",
    )

    def run(full_budget: int):
        monkeypatch.setattr(
            fp8_module,
            "_FP8_BLOCK_FALLBACK_FULL_BYTES",
            full_budget,
            raising=False,
        )
        x = x_base.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = module(x)
        loss = output.float().sum()
        grad_x, grad_bias = torch.autograd.grad(loss, [x, module.bias])
        return output.detach(), grad_x, grad_bias

    legacy = run(1 << 60)
    _force_block_tiling(monkeypatch)
    tiled = run(1)
    torch.testing.assert_close(tiled[0], legacy[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tiled[1], legacy[1], rtol=2e-2, atol=0.07)
    torch.testing.assert_close(tiled[2], legacy[2], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("per_token", [False, True], ids=["w8a16", "w8a8"])
def test_fp8_block_fallback_is_deterministic_and_retains_no_cache(monkeypatch, per_token):
    out_features, in_features, rows = 385, 257, 17
    module = _make_kernel(
        out_features,
        in_features,
        device="cpu",
        per_token=per_token,
    )
    if per_token:
        _force_w8a8_tiling(monkeypatch)
    else:
        _force_block_tiling(monkeypatch)
    x = torch.randn((rows, in_features), dtype=torch.bfloat16)
    with torch.inference_mode():
        module(x)
    attrs_before = set(module.__dict__)
    buffers_before = {name: (tensor.dtype, tuple(tensor.shape)) for name, tensor in module.named_buffers()}
    with torch.inference_mode():
        first = module(x)
        second = module(x)
    assert first.dtype == x.dtype
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8)), (
        "repeated block fallback forward was not bitwise deterministic"
    )
    assert set(module.__dict__) == attrs_before
    assert {name: (tensor.dtype, tuple(tensor.shape)) for name, tensor in module.named_buffers()} == buffers_before


@pytest.mark.skipif(
    not hasattr(TorchFP8Linear, "_decode_block_panel"),
    reason="base implementation has no bounded block panel decoder",
)
def test_fp8_block_decoded_panels_are_released(monkeypatch):
    out_features, in_features, rows = 385, 257, 17
    x = torch.randn((rows, in_features), dtype=torch.bfloat16)
    references: list[weakref.ref] = []
    original = TorchFP8Linear._decode_block_panel

    def tracked(self, *args, **kwargs):
        panel = original(self, *args, **kwargs)
        references.append(weakref.ref(panel))
        return panel

    monkeypatch.setattr(TorchFP8Linear, "_decode_block_panel", tracked)
    for per_token in (False, True):
        module = _make_kernel(
            out_features,
            in_features,
            device="cpu",
            per_token=per_token,
        )
        if per_token:
            _force_w8a8_tiling(monkeypatch)
        else:
            _force_block_tiling(monkeypatch)
        with torch.inference_mode():
            output = module(x)
        del output
    gc.collect()
    assert references, "the bounded panel decoder did not run"
    assert all(ref() is None for ref in references), "a decoded block panel outlived its forward"
