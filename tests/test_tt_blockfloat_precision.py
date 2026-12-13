# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-float forwards must not narrow weights or the stored FP32 bias early.

Regression for #3863.  The linear fallback dequantised the packed grid and the
stored float32 bias to the activation dtype before the reduction, and the
native bindings rounded the bias to the activation dtype before their float32
epilogue.  A finite result then came back as ``0.0`` for the bf16 cancellation
case or ``-inf`` for the fp16 range case even though a float32 accumulation
over the same grid is exact.  The tied output head had the same early weight
narrowing without a bias.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.tt_blockfloat import (
    TTBlockfloatEmbedding,
    TTBlockfloatLinear,
    TTBlockfloatTiedHead,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.tt_blockfloat_quant import decompose_blockfloat


def _packed(weight: torch.Tensor, bias: torch.Tensor | None, *, bits: int = 8) -> TTBlockfloatLinear:
    source = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    with torch.no_grad():
        source.weight.copy_(weight)
        if bias is not None:
            source.bias.copy_(bias)
    return TTBlockfloatLinear(
        bits=bits,
        in_features=weight.shape[1],
        out_features=weight.shape[0],
        bias=bias is not None,
        backend=BACKEND.TT_BLOCKFLOAT,
        dtype=torch.float32,
    ).pack(source)


def _oracle(layer: TTBlockfloatLinear, x: torch.Tensor) -> torch.Tensor:
    """Independent float64 GEMM over the exact grid plus the stored FP32 bias."""

    grid = layer.dequantize(dtype=torch.float32).to(torch.float64)
    out = x.to(torch.float64) @ grid.T
    if layer.bias is not None:
        out = out + layer.bias.to(torch.float64)
    return out.to(x.dtype)


def _bf16_cancellation():
    weight = torch.zeros(1, 16)
    weight[0, 0] = 1024.0
    bias = torch.tensor([-1023.5])
    x = torch.zeros(1, 16, dtype=torch.bfloat16)
    x[0, 0] = 1
    return weight, bias, x


def _fp16_range():
    weight = torch.full((1, 16), 4096.0)
    bias = torch.tensor([-65536.0])
    x = torch.ones(1, 16, dtype=torch.float16)
    return weight, bias, x


def _cuda_kernel_available() -> bool:
    from tests.accelerator_gates import cuda_only_skip_reason

    if cuda_only_skip_reason("block-float") is not None:
        return False
    if not torch.cuda.is_available():
        return False
    from gptqmodel.utils import tt_blockfloat_cuda as bf_cuda

    # SM support alone is not native availability: the JIT extension must be
    # loadable or buildable, otherwise only the dense fallback can run.
    return bf_cuda.available()


def _hip_kernel_available() -> bool:
    from gptqmodel.utils.tt_blockfloat_hip import tt_blockfloat_hip_supported

    return tt_blockfloat_hip_supported()


@pytest.mark.parametrize("case", [_bf16_cancellation, _fp16_range], ids=["bf16-cancellation", "fp16-range"])
def test_dense_fallback_accumulates_grid_and_bias_in_float32(case):
    weight, bias, x = case()
    layer = _packed(weight, bias)

    # CPU has no block-float kernel, so this is the dense fallback.
    assert layer._kernel_linear(x, layer.bias) is None

    got = layer(x)
    expected = _oracle(layer, x)

    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)
    # The fallback releases its temporary dense weight.
    assert "weight" not in vars(layer)


@pytest.mark.parametrize("autocast", [False, True])
def test_tied_head_fallback_does_not_narrow_the_shared_grid(autocast):
    """The wide fallback also runs under an ambient FP16 autocast (#5796).

    Autocast narrowed the explicitly float32 operands back to float16 before
    the reduction, so the cancelling ``+65536 / -65536`` dot came back as NaN
    instead of the exact zero. The call must disable autocast locally and
    leave the caller's context active.
    """

    grid = torch.zeros(1, 16)
    grid[0, 0] = 65536.0
    grid[0, 1] = -65536.0

    embedding = TTBlockfloatEmbedding(1, 16, bits=8, dtype=torch.float16)
    embedding.set_quantized_state(*decompose_blockfloat(grid, 8))
    head = TTBlockfloatTiedHead(embedding)

    hidden = torch.zeros(1, 16, dtype=torch.float16)
    hidden[0, 0] = 1
    hidden[0, 1] = 1

    if autocast:
        with torch.autocast("cpu", dtype=torch.float16):
            got = head(hidden)
            assert torch.is_autocast_enabled("cpu")
    else:
        got = head(hidden)
        assert not torch.is_autocast_enabled("cpu")
    expected = (hidden.float() @ grid.T).to(torch.float16)
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)


def test_tied_head_cuda_branch_reads_a_defined_execution_policy():
    """Regression for #4482: the CUDA branch read an undefined policy.

    A tied head delegates to the embedding's ``_kernel_linear``, which read
    ``self.kernel.blockfloat_cublas``.  The embedding is a plain ``nn.Module``
    and never defined ``kernel``, so the supported CUDA tied-head path raised
    ``AttributeError`` before the native matmul.  The storage owner must hold a
    policy and forward it to the binding.
    """

    from unittest import mock

    from torch._subclasses.fake_tensor import FakeTensorMode

    from gptqmodel.utils import tt_blockfloat_cuda as bf_cuda
    from gptqmodel.utils.kernel import KernelConfig, configure_kernel

    calls = []

    def fake_linear(x, *args, **kwargs):
        calls.append(kwargs.get("cublas"))
        return x.new_zeros(x.shape[0], 16)

    # A non-default value proves the embedding snapshots and forwards its own
    # policy rather than reading whatever the process default happens to be.
    configure_kernel(KernelConfig(blockfloat_cublas=False))
    try:
        with FakeTensorMode():
            # Force the CUDA branch so the regression is exercised on a HIP
            # build too; the policy under test is the CUDA one.
            with mock.patch.object(
                TTBlockfloatEmbedding, "hip_dispatch", return_value=False
            ), mock.patch.object(bf_cuda, "ready", return_value=True), mock.patch.object(
                bf_cuda, "linear", side_effect=fake_linear
            ):
                embedding = TTBlockfloatEmbedding(16, 32, bits=4, block=16).to("cuda:0")
                head = TTBlockfloatTiedHead(embedding)
                out = head(torch.ones(1, 32, device="cuda:0"))
    finally:
        configure_kernel(KernelConfig())

    assert tuple(out.shape) == (1, 16)
    assert embedding.kernel.blockfloat_cublas is False
    assert calls == [False]


@pytest.mark.skipif(
    not _cuda_kernel_available(),
    reason="block-float CUDA kernels need a loadable or buildable extension on sm_80+",
)
@pytest.mark.parametrize("case", [_bf16_cancellation, _fp16_range], ids=["bf16-cancellation", "fp16-range"])
def test_cuda_kernel_adds_the_float32_bias_before_the_final_cast(case):
    weight, bias, x = case()
    layer = _packed(weight, bias).cuda()
    x = x.cuda()

    assert layer._kernel_linear(x, layer.bias) is not None

    got = layer(x)
    expected = _oracle(layer, x)

    assert got.dtype is x.dtype
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)


@pytest.mark.skipif(not _hip_kernel_available(), reason="block-float HIP kernels need a ROCm GPU")
@pytest.mark.parametrize("case", [_bf16_cancellation, _fp16_range], ids=["bf16-cancellation", "fp16-range"])
def test_hip_kernel_adds_the_float32_bias_before_the_final_cast(case):
    weight, bias, x = case()
    layer = _packed(weight, bias).cuda()
    x = x.cuda()

    assert layer._kernel_linear(x, layer.bias) is not None

    got = layer(x)
    expected = _oracle(layer, x)

    assert got.dtype is x.dtype
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)


@pytest.mark.parametrize("compiled", [False, True])
def test_cpu_bf16_rescale_keeps_pre_bias_product_finite(compiled):
    grid = torch.zeros(1, 16)
    grid[0, 0] = 2
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    x[0, 0] = torch.finfo(x.dtype).max
    x[1, 0] = 1
    bias = -x[0, :1].float()
    layer = _packed(grid, bias).eval()
    expected = (x.double() @ grid.double().T + bias.double()).to(x.dtype)
    run = torch.compile(layer, backend="inductor") if compiled else layer
    with torch.inference_mode():
        ordinary = run(torch.ones_like(x))
        actual = run(x)
    assert torch.equal(ordinary, bias.to(x.dtype).expand_as(ordinary))
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pack_keeps_bias_independent_of_dense_source():
    source = torch.nn.Linear(32, 4, bias=True, dtype=torch.float32)
    with torch.no_grad():
        source.weight.fill_(0.5)
        source.bias.fill_(1.25)
    packed = TTBlockfloatLinear(
        bits=8, in_features=32, out_features=4, bias=True,
        dtype=torch.float32, backend=BACKEND.TT_BLOCKFLOAT,
    ).pack(source).eval()
    with torch.no_grad():
        source.bias.fill_(2.5)
        got = packed(torch.ones(1, 32))
    torch.testing.assert_close(got, torch.full((1, 4), 17.25), rtol=0, atol=0)
    torch.testing.assert_close(packed.state_dict()["bias"], torch.full((4,), 1.25), rtol=0, atol=0)
    assert packed.bias.data_ptr() != source.bias.data_ptr()


@pytest.mark.parametrize("bits", [4, 8])
def test_cpu_fp16_output_recovers_fp32_accumulation_overflow(bits):
    levels = 1 << (bits - 2)
    codes = torch.full((1, 16), 2 * levels - 1, dtype=torch.uint8)
    codes[:, :2] += levels
    layer = TTBlockfloatLinear(
        bits=bits, in_features=16, out_features=1, bias=True,
        backend=BACKEND.TT_BLOCKFLOAT, dtype=torch.float16,
    ).eval()
    layer.set_quantized_state(codes, torch.tensor([[127]], dtype=torch.int8))
    layer.bias.fill_(1)
    x = torch.zeros((1, 16), dtype=torch.float16)
    x[0, :2] = torch.tensor([2, -2], dtype=x.dtype)
    weight = torch.zeros((1, 16), dtype=torch.float64)
    weight[0, :2] = 2.0**127
    assert torch.equal(layer.dequantize().double(), weight)
    expected = (x.double() @ weight.T + 1).half()
    assert expected.item() == 1
    assert torch.equal(layer(x), expected)
