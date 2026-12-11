# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU-only regressions for the MLX GGUF packer fixes in #7851 and #7850.

The Metal kernels themselves only run on macOS, so these tests pin the byte
contract that the MLX packers and their Torch oracles must satisfy: the CPU
fallback and the oracles are importable and comparable on every host.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gptqmodel.nn_modules.qlinear.gguf import (
    _dequantize_gguf_tensor_numpy,
    _fallback_gguf_quantize,
)
from tests.gguf_mlx_oracles import (
    _torch_gguf_q4_k_oracle,
    _torch_gguf_q5_k_oracle,
    _torch_gguf_q6_k_oracle,
    _torch_gguf_tq1_0_oracle,
    _torch_gguf_tq2_0_oracle,
)


K_ORACLES = (("Q4_K", _torch_gguf_q4_k_oracle), ("Q5_K", _torch_gguf_q5_k_oracle))
TQ_ORACLES = (
    ("TQ1_0", _torch_gguf_tq1_0_oracle, -2),
    ("TQ2_0", _torch_gguf_tq2_0_oracle, -2),
)


@pytest.mark.parametrize("qtype,oracle", K_ORACLES)
def test_zero_block_k_oracle_header_is_canonical(qtype, oracle):
    # #7851: negating a zero block minimum produced a negative-zero FP16
    # header (`00 00 00 80`). The encoders write `00 00 00 00`.
    weight = np.zeros((1, 256), dtype=np.float32)
    packed = oracle(weight)
    assert packed[0, :4].tobytes() == b"\x00\x00\x00\x00"
    np.testing.assert_array_equal(packed, _fallback_gguf_quantize(weight, qtype))


@pytest.mark.parametrize("qtype,oracle,scale_offset", TQ_ORACLES)
@pytest.mark.parametrize("value", [2.0**-25, -(2.0**-25)])
def test_tiny_tq_block_keeps_nonzero_scale(qtype, oracle, scale_offset, value):
    # #7850: a nonzero block whose scale underflows FP16 used to be written
    # with a zero scale, erasing the block on decode.
    weight = np.full((1, 256), np.float32(value), dtype=np.float32)
    packed = oracle(weight)
    np.testing.assert_array_equal(packed, _fallback_gguf_quantize(weight, qtype))
    assert packed[0, scale_offset:].tobytes() != b"\x00\x00"
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert np.all(decoded != 0)
    assert np.sign(decoded[0, 0]) == np.sign(value)


@pytest.mark.parametrize("value", [2.0**-25, -(2.0**-25)])
def test_tiny_q6_k_block_keeps_nonzero_scale(value):
    # Q6_K stores max(abs(weight)) / (31 * 127) as its FP16 base scale.
    magnitude = np.float32(value) * np.float32(31 * 127)
    weight = np.full((1, 256), magnitude, dtype=np.float32)
    packed = _torch_gguf_q6_k_oracle(weight)
    np.testing.assert_array_equal(packed, _fallback_gguf_quantize(weight, "Q6_K"))
    assert packed[0, 208:210].tobytes() != b"\x00\x00"
    decoded = _dequantize_gguf_tensor_numpy(packed, "Q6_K")
    assert np.all(decoded != 0)
    assert np.sign(decoded[0, 0]) == np.sign(value)


def test_mlx_packers_floor_underflowing_scales():
    # The Metal source is the only part of #7850 that cannot run on Linux.
    # Guard the subnormal floor so a regression is still caught here.
    source = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel/quantization/mlx_gguf.py"
    ).read_text()
    # TQ1_0/TQ2_0 scalar and parallel kernels, plus the Q6_K base floor.
    assert source.count("maximum < 0x1p-24f") == 4
    assert "bool underflow = base_f32 > 0.0f" in source
    assert "candidate <= 127" in source
