# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA block-float scratch bounds and tiled GEMM parity.

The cuBLAS prefill path used to allocate an FP32 result buffer for the whole
batch beside the expanded weight.  The fused fallback allocated the whole
expanded weight.  Both now work in bounded row/column tiles.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel.utils import tt_blockfloat_cuda as bf_cuda
from gptqmodel.utils.kernel import KernelConfig, configure_kernel
from gptqmodel.utils.tt_blockfloat_quant import _unpack_codes, recompose_blockfloat
from tests.accelerator_gates import cuda_only_skip_reason


ROOT = Path(__file__).resolve().parents[1]


def _skip_reason() -> str | None:
    reason = cuda_only_skip_reason("Tenstorrent block-float")
    if reason is not None:
        return reason
    if not torch.cuda.is_available():
        return "Tenstorrent block-float CUDA kernels need a CUDA device"
    if not bf_cuda.supported() or not bf_cuda.available():
        return "Tenstorrent block-float CUDA extension is unavailable"
    return None


_SKIP_REASON = _skip_reason()
pytestmark = pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")


@contextlib.contextmanager
def _cublas_enabled(enabled: bool):
    configure_kernel(KernelConfig(blockfloat_cublas=enabled))
    try:
        yield
    finally:
        configure_kernel(KernelConfig())


def _quantized_weight(n: int, k: int, bits: int = 4):
    generator = torch.Generator(device="cuda").manual_seed(311)
    weight = torch.randn((n, k), dtype=torch.float32, device="cuda", generator=generator) * 0.05
    codes, exponents = bf_cuda.quantize(weight, bits)
    return codes, exponents.reshape(-1)


def _oracle(codes, exponents, n, k, bits, x, bias):
    """Independent dequantise-then-FP32-GEMM reference over the packed grid."""

    decoded = _unpack_codes(codes, bits, (n, k))
    exponents_2d = exponents.reshape(n, k // 16)
    weight = recompose_blockfloat(decoded, exponents_2d, bits=bits, block=16)
    ref = x.float() @ weight.T
    if bias is not None:
        ref = ref + bias.float()
    return ref


def _assert_relative_error(actual, reference, gate=5e-3):
    assert actual.dtype is torch.bfloat16 or actual.dtype is torch.float16
    err = (actual.float() - reference).abs().max().item()
    scale = reference.abs().max().item()
    assert err <= gate * max(scale, 1e-3), f"max error {err:.6g}, scale {scale:.6g}"


@pytest.mark.parametrize("bias", [False, True])
def test_cublas_prefill_tiles_rows_and_matches_slices(bias):
    """The cuBLAS row tiles are bitwise equal to independent slice calls."""

    m, n, k, bits = 2049, 4096, 64, 4
    codes, exponents = _quantized_weight(n, k, bits)
    generator = torch.Generator(device="cuda").manual_seed(312)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=generator) * 0.5
    bias_tensor = torch.randn(n, dtype=torch.float32, device="cuda", generator=generator) if bias else None

    with torch.inference_mode():
        actual = bf_cuda.linear(x, codes, exponents, bits, bias_tensor)
        reference = _oracle(codes, exponents, n, k, bits, x, bias_tensor)
        # 1024 + 1024 + 1 row tiles; each slice call uses the same cuBLAS shape.
        first = bf_cuda.linear(x[:1024], codes, exponents, bits, bias_tensor)
        middle = bf_cuda.linear(x[1024:2048], codes, exponents, bits, bias_tensor)
        tail = bf_cuda.linear(x[2048:], codes, exponents, bits, bias_tensor)

    assert torch.equal(actual[:1024], first)
    assert torch.equal(actual[1024:2048], middle)
    assert torch.equal(actual[2048:], tail)
    _assert_relative_error(actual, reference)


def test_fused_fallback_tiles_columns_and_matches_slices():
    """The fallback's output-column tiles are bitwise equal to slice calls."""

    m, n, k, bits = 256, 8192, 2176, 4
    codes, exponents = _quantized_weight(n, k, bits)
    generator = torch.Generator(device="cuda").manual_seed(313)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=generator) * 0.5
    bias = torch.randn(n, dtype=torch.float32, device="cuda", generator=generator)

    row_bytes = k * bits // 8
    exponent_row = k // 16
    split = 4096
    codes_lo, codes_hi = codes[: split * row_bytes], codes[split * row_bytes :]
    exps_lo = exponents[: split * exponent_row]
    exps_hi = exponents[split * exponent_row :]
    bias_lo, bias_hi = bias[:split], bias[split:]

    with _cublas_enabled(False), torch.inference_mode():
        actual = bf_cuda.linear(x, codes, exponents, bits, bias)
        left = bf_cuda.linear(x, codes_lo, exps_lo, bits, bias_lo)
        right = bf_cuda.linear(x, codes_hi, exps_hi, bits, bias_hi)
        reference = _oracle(codes, exponents, n, k, bits, x, bias)

    assert torch.equal(actual[:, :split], left)
    assert torch.equal(actual[:, split:], right)
    _assert_relative_error(actual, reference)


_MEASURE_SCRIPT = r"""
import ctypes, json, sys
import torch
from gptqmodel.utils import tt_blockfloat_cuda as bf
from gptqmodel.utils.kernel import KernelConfig, configure_kernel

m, n, k, cublas = (int(sys.argv[i]) for i in range(1, 5))
configure_kernel(KernelConfig(blockfloat_cublas=bool(cublas)))
runtime = ctypes.CDLL("libcudart.so.13")
runtime.cudaMemGetInfo.argtypes = [
    ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
]

def free_bytes():
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    status = runtime.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    assert status == 0, status
    return free.value

torch.cuda.init()
torch.cuda.synchronize()
codes = torch.full((n * k // 2,), 0x88, dtype=torch.uint8, device="cuda")
exponents = torch.zeros((n * (k // 16),), dtype=torch.int8, device="cuda")
x = torch.ones((m, k), dtype=torch.bfloat16, device="cuda")
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch_reserved_before = torch.cuda.memory_reserved()
free_before = free_bytes()
out = bf.linear(x, codes, exponents, 4)
torch.cuda.synchronize()
del out
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch_reserved_after = torch.cuda.memory_reserved()
free_after = free_bytes()
pool_delta = (
    (free_before - free_after) - (torch_reserved_after - torch_reserved_before)
) / 2**20
print("RESULT=" + json.dumps({"pool_delta_mib": pool_delta}))
"""


def _measure_pool_delta_mib(m: int, n: int, k: int, cublas: bool) -> float:
    """Reserved bytes in the private CUDA scratch pool, from a fresh process."""

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    props = torch.cuda.get_device_properties(0)
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{props.uuid}"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _MEASURE_SCRIPT,
            str(m),
            str(n),
            str(k),
            "1" if cublas else "0",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT="):
            return float(json.loads(line[len("RESULT=") :])["pool_delta_mib"])
    raise AssertionError(f"measurement produced no result: {proc.stdout}\n{proc.stderr}")


def test_cublas_prefill_scratch_is_bounded():
    """A long prefill must not reserve the whole FP32 batch result."""

    delta = _measure_pool_delta_mib(8192, 4096, 4096, cublas=True)
    # Pre-change scratch is the 32 MiB expanded weight plus a 128 MiB FP32
    # result; the bounded row tile keeps the pool under 96 MiB.
    assert 0 < delta <= 110.0, f"cuBLAS scratch reserved {delta:.1f} MiB"


def test_fused_fallback_scratch_is_bounded():
    """The no-cuBLAS fallback must not reserve the full expanded weight."""

    delta = _measure_pool_delta_mib(512, 14336, 4096, cublas=False)
    # Pre-change workspace is the 112 MiB expanded weight; the bounded column
    # tile reserves one 32 MiB tile.
    assert 0 < delta <= 80.0, f"fused fallback scratch reserved {delta:.1f} MiB"
