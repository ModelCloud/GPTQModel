# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ Torch forward tiling: exact output, bounded scratch, no dense cache."""

import contextlib

import pytest
import torch

import gptqmodel.nn_modules.qlinear.torch_awq as torch_awq
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from tests.kernels.blas_workspace import isolated_blas_workspace


_CUDA = torch.cuda.is_available()
_CUDA_DEVICE = torch.device("cuda", 0)
_MIB = 1024**2


def _packed_module(
    in_features: int,
    out_features: int,
    *,
    group_size: int = 16,
    dtype: torch.dtype = torch.float16,
    scale_dtype: torch.dtype = torch.float16,
    bias_dtype: torch.dtype | None = torch.float16,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> AwqTorchLinear:
    generator = torch.Generator().manual_seed(seed)
    module_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else torch.float16
    module = AwqTorchLinear(
        bits=4,
        group_size=group_size,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias_dtype is not None,
        dtype=module_dtype,
        register_buffers=True,
    ).to(device=device)
    groups = (in_features + group_size - 1) // group_size
    module.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            module.qweight.shape,
            dtype=torch.int32,
            generator=generator,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            0,
            2**31 - 1,
            module.qzeros.shape,
            dtype=torch.int32,
            generator=generator,
        )
    )
    module.scales = (
        torch.rand((groups, out_features), generator=generator) * 0.04 + 0.001
    ).to(device=device, dtype=scale_dtype)
    if bias_dtype is not None:
        module.bias = (
            torch.randn(out_features, generator=generator) * 0.05
        ).to(device=device, dtype=bias_dtype)
    module.post_init()
    module.eval()
    return module


def _random_module(
    in_features: int,
    out_features: int,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
    device: torch.device = _CUDA_DEVICE,
    seed: int = 0,
) -> AwqTorchLinear:
    generator = torch.Generator(device=device).manual_seed(seed)
    module = AwqTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=dtype,
        register_buffers=True,
    ).to(device=device)
    module.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            module.qweight.shape,
            dtype=torch.int32,
            device=device,
            generator=generator,
        )
    )
    module.qzeros.zero_()
    module.scales.fill_(0.5)
    module.bias.zero_()
    module.post_init()
    module.eval()
    return module


def _force_small_tiles(monkeypatch, columns: int = 16) -> None:
    values = {
        "_AWQ_TORCH_TILE_THRESHOLD_BYTES": 0,
        "_AWQ_TORCH_TILE_MIN_OUT_FEATURES": 8,
        "_AWQ_TORCH_SMALL_ROW_MAX": 64,
        "_AWQ_TORCH_SMALL_ROW_TILE_MAX_COLUMNS": columns,
        "_AWQ_TORCH_TILE_MAX_COLUMNS": columns,
        "_AWQ_TORCH_TILE_MAX_ROWS": 2048,
        "_AWQ_TORCH_TILE_BUDGET_BYTES": 64 * 1024 * 1024,
    }
    for name, value in values.items():
        monkeypatch.setattr(torch_awq, name, value, raising=False)


def _manual_unpack_int4(packed: torch.Tensor, columns: int) -> torch.Tensor:
    raw = packed.cpu().to(torch.int64) & 0xFFFFFFFF
    lanes = torch.empty((raw.shape[0], raw.shape[1], 8), dtype=torch.int64)
    for lane in range(8):
        lanes[:, :, lane] = (raw >> (4 * lane)) & 15
    natural = lanes[:, :, [0, 4, 1, 5, 2, 6, 3, 7]]
    return natural.reshape(raw.shape[0], -1)[:, :columns]


def _manual_oracle(module: AwqTorchLinear, x: torch.Tensor) -> torch.Tensor:
    codes = _manual_unpack_int4(module.qweight, module.out_features)
    zeros = _manual_unpack_int4(module.qzeros, module.out_features)
    groups = torch.arange(codes.shape[0]) // module.group_size
    groups = groups.clamp(max=module.scales.shape[0] - 1)
    weight = (
        codes.double() - zeros.double()[groups]
    ) * module.scales.cpu().double()[groups]
    output = x.cpu().double() @ weight
    if module.bias is not None:
        output = output + module.bias.cpu().double()
    return output.to(dtype=x.dtype)


def _peak_delta_mib(module: AwqTorchLinear, x: torch.Tensor):
    with torch.inference_mode():
        for _ in range(2):
            output = module(x)
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with isolated_blas_workspace():
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        with torch.inference_mode():
            output = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
    return peak / _MIB, output


@pytest.mark.parametrize(
    ("activation_dtype", "scale_dtype", "bias_dtype", "autocast"),
    [
        (torch.float16, torch.float16, torch.float16, False),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, False),
        (torch.float16, torch.float32, torch.float32, False),
        (torch.float16, torch.float16, torch.float32, False),
        (torch.float32, torch.float32, torch.float64, False),
        (torch.float16, torch.float16, torch.float16, True),
    ],
)
def test_tiled_forward_matches_independent_oracle(
    monkeypatch, activation_dtype, scale_dtype, bias_dtype, autocast
):
    _force_small_tiles(monkeypatch)
    module = _packed_module(
        64,
        64,
        group_size=16,
        dtype=activation_dtype,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )
    x = torch.randn(
        4,
        64,
        dtype=activation_dtype,
        generator=torch.Generator().manual_seed(2),
    )
    expected = _manual_oracle(module, x)

    autocast_context = (
        torch.autocast("cpu", dtype=torch.bfloat16)
        if autocast
        else contextlib.nullcontext()
    )
    with autocast_context:
        actual = module(x)
        with monkeypatch.context() as patch:
            patch.setattr(
                torch_awq,
                "_AWQ_TORCH_TILE_MIN_OUT_FEATURES",
                1 << 30,
                raising=False,
            )
            full = module(x)
    assert torch.equal(actual, full), "tiling must preserve the full-path result bitwise"

    assert actual.dtype is activation_dtype
    tolerance = 1e-2 if activation_dtype is torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("which", ["input", "scales", "bias"])
def test_tiled_dispatch_keeps_trainable_operands_on_full_path(monkeypatch, which):
    _force_small_tiles(monkeypatch)
    module = _packed_module(64, 64, group_size=16, dtype=torch.float16)
    if which == "input":
        x = torch.randn(4, 64, dtype=torch.float16, requires_grad=True)
    else:
        x = torch.randn(4, 64, dtype=torch.float16)
    if which == "scales":
        module.scales.requires_grad_(True)
    elif which == "bias":
        module.bias.requires_grad_(True)

    calls = []
    original = torch_awq.dequantize_gemm

    def spy(*args, **kwargs):
        calls.append(kwargs["scales"].shape[-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch_awq, "dequantize_gemm", spy)
    output = module(x)
    output.sum().backward()

    assert calls == [module.out_features], (
        "a trainable operand must keep the full differentiable decode path"
    )


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA/ROCm device")
def test_large_layer_decodes_in_column_tiles(monkeypatch):
    module = _random_module(2048, 9216)
    x = torch.randn(2, 2048, dtype=torch.float16, device=_CUDA_DEVICE)
    calls = []
    original = torch_awq.dequantize_gemm

    def spy(*args, **kwargs):
        calls.append(kwargs["scales"].shape[-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch_awq, "dequantize_gemm", spy)
    with torch.inference_mode():
        output = module(x)

    assert output.shape == (2, 9216)
    tile_calls = list(calls)
    assert len(tile_calls) > 1, "a wide layer must not reconstruct one full weight"
    assert max(tile_calls) < module.out_features

    with monkeypatch.context() as patch:
        patch.setattr(torch_awq, "_AWQ_TORCH_TILE_MIN_OUT_FEATURES", 1 << 30)
        with torch.inference_mode():
            full = module(x)
    torch.testing.assert_close(output, full, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA/ROCm device")
def test_large_decode_peak_is_bounded():
    in_features, out_features = 4096, 28672
    module = _random_module(in_features, out_features)
    x = torch.randn(1, in_features, dtype=torch.float16, device=_CUDA_DEVICE)

    with isolated_blas_workspace():
        peak, first = _peak_delta_mib(module, x)
        assert peak <= 96, f"decode forward peaked at {peak:.1f} MiB"

        with torch.inference_mode():
            second = module(x)
    assert torch.equal(first, second)
    retained = list(vars(module).values()) + list(module.buffers()) + list(
        module.parameters()
    )
    assert not any(
        isinstance(value, torch.Tensor)
        and tuple(value.shape) == (in_features, out_features)
        for value in retained
    )


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA/ROCm device")
def test_large_prefill_peak_is_bounded():
    in_features, out_features, rows = 4096, 11008, 2048
    module = _random_module(in_features, out_features)
    x = torch.randn(rows, in_features, dtype=torch.float16, device=_CUDA_DEVICE)

    peak, output = _peak_delta_mib(module, x)
    assert output.shape == (rows, out_features)
    assert peak <= 144, f"prefill forward peaked at {peak:.1f} MiB"


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA/ROCm device")
def test_tiled_forward_cuda_graph_replay(monkeypatch):
    _force_small_tiles(monkeypatch, columns=16)
    module = _packed_module(64, 64, group_size=16, device=_CUDA_DEVICE)
    static_x = torch.randn(4, 64, dtype=torch.float16, device=_CUDA_DEVICE)

    with torch.inference_mode():
        eager = module(static_x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(static_x)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        replacement = torch.randn(4, 64, dtype=torch.float16, device=_CUDA_DEVICE)
        expected = module(replacement)
        static_x.copy_(replacement)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def test_tiled_forward_traces_without_graph_breaks(monkeypatch):
    _force_small_tiles(monkeypatch)
    module = _packed_module(64, 64, group_size=16, dtype=torch.float16)
    x = torch.randn(4, 64, dtype=torch.float16)
    with torch.inference_mode():
        explained = torch._dynamo.explain(module)(x)
    assert explained.graph_break_count == 0, [
        reason.reason for reason in explained.break_reasons
    ]
