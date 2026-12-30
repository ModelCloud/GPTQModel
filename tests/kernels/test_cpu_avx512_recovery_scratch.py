# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transient scratch bounds for the AVX512 INT4 group-scaled recovery path.

The native ``gemm_int4`` recovery used to materialise the full ``[M, K]``
activation in FP64 and expanded zero/scale planes for every 128-column weight
tile.  These tests pin the bounded activation row tiles, the in-place decoded
column tile, bitwise parity with an independent FP64 oracle, and the normal
AVX512-BF16 path as a control.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
import time

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import (
    TorchCpuAvx512Linear,
    unpack_hf_int4,
)
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.quantization import FORMAT


pytestmark = pytest.mark.cpu

MIB = 1024 * 1024
BITS = 4
GROUP_SIZE = 128
# The kernel bounds activation scratch to one 64 MiB FP64 row tile and reuses
# one 128-column decoded tile.  A 12 MiB allowance covers the reusable decoded
# tile and elementwise temporaries; the old full-M FP64 plane and expanded
# zero/scale planes exceeded this bound.
INPUT_TILE_BYTES = 64 * MIB
RECOVERY_SLACK = 12 * MIB

CLASSES = (
    (TorchCpuAvx512Linear, False),
    (TorchCpuAvx512AwqLinear, True),
)


def _require_available(cls):
    available, error = cls.cached_validate_once()
    if not available:
        pytest.skip(str(error))


def _new_module(cls, *, awq, in_features, out_features, group_size, bias):
    kwargs = {
        "bits": BITS,
        "group_size": group_size,
        "sym": not awq,
        "desc_act": False,
        "in_features": in_features,
        "out_features": out_features,
        "bias": bias,
        "pack_dtype": torch.int32,
        "register_buffers": True,
    }
    if not awq:
        kwargs["format"] = FORMAT.GPTQ_V2
    return cls(**kwargs)


def _deterministic_module(cls, awq, *, in_features, out_features, group_size, trigger, bias):
    module = _new_module(
        cls,
        awq=awq,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=bias,
    )
    groups = in_features // group_size
    if trigger == "subnormal":
        module.qweight.fill_(0x77777777)
        module.qzeros.fill_(0x66666666)
        scales = torch.full((groups, out_features), 0.5, dtype=torch.float32)
        scales[0].fill_(2.0 ** (126 if awq else 15))
    elif trigger == "overflow":
        module.qweight.fill_(-1)
        module.qzeros.fill_(0)
        scales = torch.full((groups, out_features), 0.0625, dtype=torch.float32)
    else:
        module.qweight.fill_(0x77777777)
        module.qzeros.fill_(0x66666666)
        scales = torch.full((groups, out_features), 0.5, dtype=torch.float32)
    module.scales = scales
    if not awq:
        module.g_idx.zero_()
    if bias:
        module.bias = torch.full((out_features,), 0.5, dtype=torch.float32)
    module.post_init()
    module.eval()
    # Install the packed runtime layout with a benign call so the measured call
    # exercises only the recovery kernel.
    with torch.inference_mode():
        module(torch.zeros(2, in_features, dtype=torch.bfloat16))
    return module


def _random_module(cls, awq, *, in_features, out_features, group_size, bias, seed):
    module = _new_module(
        cls,
        awq=awq,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=bias,
    )
    generator = torch.Generator().manual_seed(seed)
    module.qweight.copy_(
        torch.randint(
            0, 2**31, module.qweight.shape, generator=generator, dtype=torch.int64
        ).to(torch.int32)
    )
    module.qzeros.copy_(
        torch.randint(
            0, 2**31, module.qzeros.shape, generator=generator, dtype=torch.int64
        ).to(torch.int32)
    )
    module.scales.copy_(
        (torch.rand(module.scales.shape, generator=generator) * 0.25 + 0.5).to(
            module.scales.dtype
        )
    )
    if not awq:
        module.g_idx.zero_()
    if bias:
        module.bias.copy_(
            (torch.randn(module.bias.shape, generator=generator) * 0.1).to(
                module.bias.dtype
            )
        )
    module.post_init()
    module.eval()
    return module


def _trigger_input(trigger, rows, in_features, *, seed=17):
    generator = torch.Generator().manual_seed(seed)
    if trigger == "subnormal":
        x = (torch.randn(rows, in_features, generator=generator) * 0.5).to(
            torch.bfloat16
        )
        x[0, 0] = torch.tensor(2.0**-127, dtype=torch.bfloat16)
        return x
    if trigger == "overflow":
        x = (torch.randn(rows, in_features, generator=generator) * 0.5).to(
            torch.bfloat16
        )
        x[0, 0] = torch.finfo(torch.bfloat16).max
        return x
    raise AssertionError(f"unknown trigger {trigger}")


def _deterministic_input(trigger, rows, in_features):
    x = torch.zeros(rows, in_features, dtype=torch.bfloat16)
    x[0, 0] = (
        torch.tensor(2.0**-127, dtype=torch.bfloat16)
        if trigger == "subnormal"
        else torch.finfo(torch.bfloat16).max
    )
    return x


def _deterministic_expected(trigger, awq, rows, out_features, *, bias_value):
    if trigger == "subnormal":
        value = (2.0**-127) * (2.0 ** (126 if awq else 15))
    else:
        value = torch.finfo(torch.bfloat16).max * 15.0 * 0.0625
    result = torch.full(
        (rows, out_features), bias_value, dtype=torch.float64
    )
    result[0].add_(value)
    return result.to(torch.bfloat16)


def _fp64_oracle(module, x):
    in_features = module.in_features
    out_features = module.out_features
    group_size = max(int(module.group_size), 1)
    codes = unpack_hf_int4(
        module.qweight, out_features=out_features, in_features=in_features
    )
    zeros = (
        module.qzeros.t().to(torch.float64).repeat_interleave(group_size, 1)
    )
    scales = (
        module.scales.t().to(torch.float64).repeat_interleave(group_size, 1)
    )
    decoded = (codes.to(torch.float64) - zeros) * scales
    result = x.to(torch.float64) @ decoded.t()
    if module.bias is not None:
        result = result + module.bias.to(torch.float64)
    return result.to(x.dtype)


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _rss_peak(fn):
    if not sys.platform.startswith("linux"):
        pytest.skip("RSS sampling requires Linux /proc")
    libc = ctypes.CDLL("libc.so.6")
    gc.collect()
    libc.malloc_trim(0)

    stop = threading.Event()
    start = threading.Event()
    peak = [0]

    def sample():
        start.wait()
        while not stop.is_set():
            value = _rss_bytes()
            if value > peak[0]:
                peak[0] = value
            time.sleep(0.0002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    time.sleep(0.01)
    baseline = _rss_bytes()
    peak[0] = baseline
    start.set()
    try:
        result = fn()
    finally:
        stop.set()
        sampler.join(timeout=2)
    return max(0, peak[0] - baseline), result


@pytest.mark.parametrize(('cls', 'awq'), CLASSES)
@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize(
    ('in_features', 'out_features', 'group_size', 'rows'),
    [
        (128, 32, 16, 1),
        (128, 160, 32, 4),
        (512, 256, 64, 25),
        (1024, 160, 128, 129),
        (4096, 512, 128, 600),
    ],
)
def test_recovery_matches_fp64_oracle(
    cls, awq, bias, in_features, out_features, group_size, rows
):
    _require_available(cls)
    module = _random_module(
        cls,
        awq,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=bias,
        seed=in_features + out_features + group_size,
    )
    x = _trigger_input("subnormal", rows, in_features)
    with torch.inference_mode():
        actual = module(x)
    if not awq:
        assert module._ret_idx_is_identity()
    expected = _fp64_oracle(module, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(('cls', 'awq'), CLASSES)
@pytest.mark.parametrize('trigger', ['subnormal', 'overflow'])
@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize(
    ('in_features', 'out_features', 'group_size', 'rows'),
    [(32, 160, 32, 4), (4096, 512, 128, 600)],
)
def test_deterministic_recovery_matches_fp64_expected(
    cls, awq, trigger, bias, in_features, out_features, group_size, rows
):
    _require_available(cls)
    module = _deterministic_module(
        cls,
        awq,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        trigger=trigger,
        bias=bias,
    )
    x = _deterministic_input(trigger, rows, in_features)
    with torch.inference_mode():
        actual = module(x)
    if trigger == "subnormal":
        # The AVX512-BF16 path flushes subnormal operands to zero; recovery
        # must preserve the visible scaled contribution.
        assert actual[0].abs().max() > 0
    else:
        assert torch.isfinite(actual).all()
    expected = _deterministic_expected(
        trigger, awq, rows, out_features, bias_value=0.5 if bias else 0.0
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(('cls', 'awq'), CLASSES)
@pytest.mark.parametrize('trigger', ['subnormal', 'overflow'])
@pytest.mark.parametrize(
    ('rows', 'in_features', 'out_features'),
    [
        (1, 4096, 4096),
        (512, 4096, 4096),
        (2048, 4096, 512),
        (2048, 4096, 4096),
        (4096, 4096, 512),
    ],
)
def test_recovery_peak_is_bounded(
    cls, awq, trigger, rows, in_features, out_features
):
    _require_available(cls)
    module = _deterministic_module(
        cls,
        awq,
        in_features=in_features,
        out_features=out_features,
        group_size=GROUP_SIZE,
        trigger=trigger,
        bias=False,
    )
    x = _deterministic_input(trigger, rows, in_features)
    with torch.inference_mode():
        peak, actual = _rss_peak(lambda: module(x))
    if trigger == "subnormal":
        assert actual[0].abs().max() > 0
    else:
        assert torch.isfinite(actual).all()
    expected = _deterministic_expected(
        trigger, awq, rows, out_features, bias_value=0.0
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    activation_tile_rows = min(
        rows,
        max(1, INPUT_TILE_BYTES // max(1, in_features * 8)),
    )
    budget = (
        activation_tile_rows * in_features * 8
        + rows * out_features * 2
        + RECOVERY_SLACK
    )
    assert peak <= budget, (
        f"recovery peak {peak / MIB:.2f} MiB exceeds "
        f"{budget / MIB:.2f} MiB budget"
    )


@pytest.mark.parametrize(('cls', 'awq'), CLASSES)
def test_normal_path_control(cls, awq):
    _require_available(cls)
    rows, in_features, out_features = 2048, 4096, 512
    module = _deterministic_module(
        cls,
        awq,
        in_features=in_features,
        out_features=out_features,
        group_size=GROUP_SIZE,
        trigger="normal",
        bias=False,
    )
    # A unit activation with exact group scaling exercises the native
    # AVX512-BF16 path without triggering recovery.
    x = torch.zeros(rows, in_features, dtype=torch.bfloat16)
    x[0, 0] = 1.0
    with torch.inference_mode():
        peak, actual = _rss_peak(lambda: module(x))
    expected = torch.zeros(rows, out_features, dtype=torch.bfloat16)
    expected[0] = 0.5
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert peak <= rows * out_features * 2 + 4 * MIB, (
        f"normal path peak {peak / MIB:.2f} MiB unexpectedly large"
    )
