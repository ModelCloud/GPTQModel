# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for cached MACaQ Hadamard matrices (#10634)."""

import math

import torch

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization import macaq
from gptqmodel.utils import macaq_triton


def _oracle_hadamard(n: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    rows = [[(-1.0) ** (i & j).bit_count() for j in range(n)] for i in range(n)]
    return torch.tensor(rows, dtype=dtype, device=device) / math.sqrt(n)


def test_make_hadamard_reuses_matrix_for_same_key():
    first = macaq.make_hadamard(64)
    second = macaq.make_hadamard(64)

    assert second is first
    expected = _oracle_hadamard(64, dtype=torch.float32, device=torch.device("cpu"))
    assert torch.equal(first, expected)


def test_make_hadamard_cache_separates_dtype_and_device():
    cpu = torch.device("cpu")
    float32 = macaq.make_hadamard(32, device=cpu, dtype=torch.float32)
    bfloat16 = macaq.make_hadamard(32, device=cpu, dtype=torch.bfloat16)
    float16 = macaq.make_hadamard(
        32,
        device=cpu,
        dtype=torch.float16,
    )

    assert float32 is not bfloat16
    assert float32 is not float16
    assert float32.dtype is torch.float32
    assert bfloat16.dtype is torch.bfloat16
    assert float16.dtype is torch.float16
    for matrix in (float32, bfloat16, float16):
        expected = _oracle_hadamard(32, dtype=matrix.dtype, device=cpu)
        assert torch.equal(matrix, expected)

    if torch.cuda.is_available():
        cuda = macaq.make_hadamard(
            32,
            device=torch.device("cuda:0"),
            dtype=torch.float32,
        )
        assert cuda is not float32
        assert cuda.device == torch.device("cuda:0")
        assert torch.equal(cuda.cpu(), float32)

        if torch.cuda.device_count() > 1:
            cuda1 = macaq.make_hadamard(
                32,
                device=torch.device("cuda:1"),
                dtype=torch.float32,
            )
            assert cuda1 is not cuda
            assert cuda1.device == torch.device("cuda:1")
            assert torch.equal(cuda1.cpu(), float32)


def test_triton_hadamard_reuses_matrix_for_same_key():
    first = macaq_triton.make_hadamard(64)
    second = macaq_triton.make_hadamard(64)

    assert second is first
    expected = _oracle_hadamard(64, dtype=torch.float32, device=torch.device("cpu"))
    assert torch.equal(first, expected)


def test_macaq_layers_do_not_share_mutable_bh_buffer():
    def build() -> MacaqLinear:
        return MacaqLinear(
            bits=4,
            group_size=32,
            in_features=64,
            out_features=8,
            bias=False,
            activation_precision="w4a16",
            rotation="hadamard",
            pre_mode="none",
            dtype=torch.float32,
        )

    first = build()
    second = build()
    expected = macaq.make_hadamard(
        first.had_block,
        device=first.BH.device,
        dtype=first.BH.dtype,
    ).clone()

    assert first.BH is not second.BH
    assert first.BH.data_ptr() != second.BH.data_ptr()
    first.BH.zero_()
    assert torch.equal(second.BH, expected)
