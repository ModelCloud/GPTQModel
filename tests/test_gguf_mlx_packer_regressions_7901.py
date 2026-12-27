# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU-only regressions for the MLX GGUF tiny-block fix in #7901.

The Metal kernels only run on macOS, so these tests pin the two parts of the
contract that are checkable on every host: the CPU encoder (and the matching
Torch oracle) preserve a finite nonzero block whose scales underflow FP16, and
the Metal source keeps the 2^-24 floor / clamped-base rebuild for Q4_K, Q5_K,
Q4_0 and Q8_0.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from gptqmodel.nn_modules.qlinear.gguf import (
    _dequantize_gguf_tensor_numpy,
    _fallback_gguf_quantize,
)
from gptqmodel.quantization import mlx_gguf
from tests.gguf_mlx_oracles import (
    _torch_gguf_q4_0_oracle,
    _torch_gguf_q4_k_oracle,
    _torch_gguf_q5_k_oracle,
    _torch_gguf_q8_0_oracle,
)


FORMATS = (
    ("Q4_K", _torch_gguf_q4_k_oracle, 256),
    ("Q5_K", _torch_gguf_q5_k_oracle, 256),
    ("Q4_0", _torch_gguf_q4_0_oracle, 32),
    ("Q8_0", _torch_gguf_q8_0_oracle, 32),
)


@pytest.mark.parametrize("qtype,oracle,block_size", FORMATS)
def test_tiny_alternating_block_survives_cpu_and_oracle(
    qtype, oracle, block_size
):
    # The #7901 repro: alternating +/-2^-24 makes every block scale (and the
    # K-quant minimum) round to zero in FP16 while the CPU encoder preserves
    # all values. The oracle must describe the same bytes as the CPU encoder.
    weight = np.full((1, block_size), np.float32(2.0**-24), dtype=np.float32)
    weight[0, ::2] *= -1

    packed = _fallback_gguf_quantize(weight, qtype)
    np.testing.assert_array_equal(oracle(weight), packed)

    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert np.count_nonzero(decoded) == block_size
    assert np.all(decoded[0, ::2] < 0)
    assert np.all(decoded[0, 1::2] > 0)


_KERNEL_MARKERS = {
    "_gguf_q4_k_kernel": (
        "header=_FP16_SCALE_HEADER",
        "base_underflow",
        "min_underflow",
        "fp16_min_subnormal",
        "candidate <= 63",
    ),
    "_gguf_q5_k_kernel": (
        "header=_FP16_SCALE_HEADER",
        "base_underflow",
        "min_underflow",
        "fp16_min_subnormal",
        "candidate <= 63",
    ),
    "_gguf_q4_0_kernel": (
        "header=_FP16_SCALE_HEADER",
        "metal::abs(scale) < fp16_min_subnormal",
        "-fp16_min_subnormal",
    ),
    "_gguf_q8_0_kernel": (
        "header=_FP16_SCALE_HEADER",
        "gguf_nonzero_fp16_scale(scale)",
    ),
}


@pytest.mark.parametrize("kernel_name,markers", _KERNEL_MARKERS.items())
def test_mlx_kernel_floors_underflowing_scales(kernel_name, markers):
    # The Metal source is the only part of #7901 that cannot run on Linux.
    # Guard the per-format floor and clamped-base rebuild here.
    source = inspect.getsource(getattr(mlx_gguf, kernel_name))
    for marker in markers:
        assert marker in source, (kernel_name, marker)
