# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for cached MACaQ Hadamard matrices (#10634)."""

import math

import pytest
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


@pytest.mark.parametrize("api", [macaq, macaq_triton])
def test_inference_warmup_allows_backward(api):
    with torch.inference_mode():
        api.make_hadamard(8, device="cpu")

    x = torch.ones(1, 8, requires_grad=True)
    api.rotate_blocks(x, api.make_hadamard(8, device="cpu")).sum().backward()
    expected = _oracle_hadamard(8, dtype=x.dtype, device=x.device)
    torch.testing.assert_close(x.grad, expected.sum(dim=1).unsqueeze(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU streams")
@pytest.mark.parametrize("api", [macaq, macaq_triton])
def test_hadamard_stream_isolation(api):
    with torch.cuda.stream(torch.cuda.Stream()):
        first = api.make_hadamard(16, device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        second = api.make_hadamard(16, device="cuda")
        assert second is api.make_hadamard(16, device=second.device)
        snapshot = second.clone().cpu()
    assert second is not first
    assert torch.equal(snapshot, _oracle_hadamard(16, dtype=snapshot.dtype, device=snapshot.device))


def test_fake_hadamard_does_not_escape_to_eager():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        macaq.make_hadamard(4, device="cpu")
    actual = macaq.make_hadamard(4, device="cpu")
    assert torch.equal(actual, _oracle_hadamard(4, dtype=actual.dtype, device=actual.device))
