# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused GPTQ GEMV/GEMM must honor a strided ``g_idx`` layout (issue #10439).

The fused kernels used to load ``g_idx_ptr + row`` without the tensor's
element stride.  A valid non-contiguous ``g_idx`` (same logical indices as a
contiguous one) therefore decoded different quantization groups and changed
decode numerics while the dequantize+matmul path stayed correct.
"""

from __future__ import annotations

import pytest
import torch


triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.triton_utils.gptq_gemm import gptq_gemm
from gptqmodel.nn_modules.triton_utils.gptq_gemv import gptq_gemv
from gptqmodel.nn_modules.triton_utils.gptq_indexing import g_idx_offsets
from gptqmodel.quantization import FORMAT


N = 1024
GROUP = 128
BITS = (2, 4, 8)
M_VALUES = (1, 4, 256)


def _strided_g_idx(g_idx: torch.Tensor, stride: int, offset: int = 0) -> torch.Tensor:
    """Return a 1-D view of ``g_idx`` with the requested non-contiguous layout.

    Each logical entry is repeated ``stride`` times, then the view takes one
    element per repeat block.  The unused storage holds valid duplicate group
    indices, matching a real strided view rather than an adversarial filler.
    """
    if stride == 1 and offset == 0:
        return g_idx
    storage = g_idx.repeat_interleave(stride)
    return storage[offset:offset + g_idx.numel() * stride:stride]


def _make_module(bits: int, g_idx_transform=None) -> TorchLinear:
    def make():
        return TorchLinear(
            bits=bits,
            group_size=GROUP,
            sym=True,
            desc_act=True,
            in_features=N,
            out_features=N,
            bias=False,
            pack_dtype=torch.int32,
            format=FORMAT.GPTQ_V2,
            compile=False,
        )

    scales = torch.arange(1, 9, dtype=torch.float16).expand(N, 8).contiguous() / 16
    groups = torch.arange(N, dtype=torch.int32) % 8
    linear = torch.nn.Linear(N, N, bias=False)
    with torch.no_grad():
        linear.weight.copy_(scales[:, groups.long()])
    source = make()
    source.pack_block(
        linear,
        scales,
        torch.full_like(scales, 2 ** (bits - 1)).float(),
        groups,
    )

    state = source.cuda().state_dict()
    if g_idx_transform is not None:
        state["g_idx"] = g_idx_transform(state["g_idx"])

    module = make().cuda().eval()
    module.load_state_dict(state, assign=True)
    module.post_init()
    return module


def _oracle_fp64(x: torch.Tensor, module: TorchLinear) -> torch.Tensor:
    """Independent Torch decode of the packed words, accumulated in FP64."""
    pack_factor = 32 // module.bits
    maxq = (1 << module.bits) - 1
    group_index = module.g_idx.to(torch.int64)
    shifts = torch.arange(pack_factor, device=x.device, dtype=torch.int64) * module.bits
    codes = (module.qweight.to(torch.int64).unsqueeze(1) >> shifts[None, :, None]) & maxq
    codes = codes.reshape(module.in_features, module.out_features)
    zeros = (module.qzeros.to(torch.int64).unsqueeze(-1) >> shifts[None, None, :]) & maxq
    zeros = zeros.reshape(module.scales.shape[0], module.out_features)
    weights = (codes - zeros[group_index]).double() * module.scales[group_index].double()
    return x.double() @ weights


def _probe_module() -> TorchLinear:
    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=128,
        out_features=128,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    ).cuda().eval()
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(-2**31, 2**31, module.qweight.shape, device="cuda", dtype=torch.int32)
        )
        module.qzeros.copy_(
            torch.randint(-2**31, 2**31, module.qzeros.shape, device="cuda", dtype=torch.int32)
        )
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    return module


@pytest.fixture(scope="module")
def fused_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm device required for the fused GPTQ kernels")
    module = _probe_module()
    x1 = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    x4 = torch.zeros(4, 128, device="cuda", dtype=torch.float16)
    if not (module._can_use_rocm_gemv(x1) and module._can_use_rocm_gemm(x4)):
        pytest.skip("fused GPTQ GEMV/GEMM is not enabled on this device")
    return torch.device("cuda")


@triton.jit
def _store_group_offsets(out_ptr, in_features: tl.constexpr, stride: tl.constexpr):
    rows = tl.arange(0, in_features)
    tl.store(out_ptr + rows, g_idx_offsets(rows, in_features, stride))


@pytest.mark.parametrize("stride", [0, 1, (2**31 - 1) // 31, (2**31 - 1) // 31 + 1])
def test_g_idx_offsets_preserve_int64_values(fused_device, stride):
    # Test the address arithmetic without allocating the strided backing storage.
    in_features = 32
    actual = torch.empty(in_features, device=fused_device, dtype=torch.int64)
    _store_group_offsets[(1,)](actual, in_features, stride)
    expected = torch.arange(in_features, device=fused_device, dtype=torch.int64) * stride
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("stride,offset", [(1, 0), (2, 0), (2, 1), (3, 0)])
def test_fused_gptq_matches_contiguous_and_oracle_with_strided_g_idx(
    fused_device, bits, stride, offset,
):
    contiguous = _make_module(bits)
    strided = _make_module(
        bits, g_idx_transform=lambda g: _strided_g_idx(g, stride, offset)
    )

    assert torch.equal(strided.g_idx, contiguous.g_idx), "logical group indices differ"
    assert strided.g_idx.stride() == (stride,)
    assert strided.g_idx.storage_offset() == offset
    if stride > 1:
        assert not strided.g_idx.is_contiguous()

    for rows in M_VALUES:
        x = torch.zeros(rows, N, device="cuda", dtype=torch.float16)
        x[:, 7] = 1
        with torch.inference_mode():
            expected = _oracle_fp64(x, contiguous)
            reference = contiguous(x)
            actual = strided(x)

        # The fused GEMV (M=1) and small-M GEMM (M=4) must serve these cases;
        # M=256 takes the dequantize+matmul path as the control.
        if rows == 1:
            assert contiguous._can_use_rocm_gemv(x)
            assert strided._can_use_rocm_gemv(x)
        elif rows == 4:
            assert contiguous._can_use_rocm_gemm(x)
            assert strided._can_use_rocm_gemm(x)
        else:
            assert not contiguous._can_use_rocm_gemv(x)
            assert not contiguous._can_use_rocm_gemm(x)

        assert torch.all(actual == 0.5), f"M={rows} produced {actual[0, 0].item()} instead of 0.5"
        assert torch.equal(actual, reference), f"M={rows} differs from the contiguous layout"
        torch.testing.assert_close(actual.double(), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("stride,offset", [(2, 0), (2, 1), (3, 0)])
def test_fused_kernel_wrappers_honor_strided_g_idx(fused_device, bits, stride, offset):
    contiguous = _make_module(bits)
    strided = _make_module(
        bits, g_idx_transform=lambda g: _strided_g_idx(g, stride, offset)
    )
    assert torch.equal(strided.g_idx, contiguous.g_idx)

    x1 = torch.zeros(1, N, device="cuda", dtype=torch.float16)
    x1[:, 7] = 1
    x4 = torch.zeros(4, N, device="cuda", dtype=torch.float16)
    x4[:, 7] = 1

    with torch.inference_mode():
        for x, kernel, extra in (
            (x1, gptq_gemv, {}),
            (x4, gptq_gemm, {"uniform_group": False}),
        ):
            reference = kernel(
                x,
                contiguous.qweight,
                contiguous.scales,
                contiguous.qzeros,
                contiguous.g_idx,
                out_dtype=torch.float32,
                bits=bits,
                **extra,
            )
            actual = kernel(
                x,
                strided.qweight,
                strided.scales,
                strided.qzeros,
                strided.g_idx,
                out_dtype=torch.float32,
                bits=bits,
                **extra,
            )
            assert torch.equal(actual, reference)
            assert torch.all(actual == 0.5)


def test_warm_dispatch_cache_serves_strided_g_idx_correctly(fused_device):
    module = _make_module(4)
    x1 = torch.zeros(1, N, device="cuda", dtype=torch.float16)
    x1[:, 7] = 1
    x4 = torch.zeros(4, N, device="cuda", dtype=torch.float16)
    x4[:, 7] = 1

    with torch.inference_mode():
        assert module._can_use_rocm_gemv(x1)
        assert module._can_use_rocm_gemm(x4)
        module(x1)
        module(x4)

    # Same device and shape, different layout: the cached eligibility verdict
    # must remain valid and the kernels must read the logical values.
    module.g_idx = _strided_g_idx(module.g_idx, 2, 0)
    assert module.g_idx.stride() == (2,)
    assert not module.g_idx.is_contiguous()

    with torch.inference_mode():
        assert module._can_use_rocm_gemv(x1)
        assert module._can_use_rocm_gemm(x4)
        out1 = module(x1)
        out4 = module(x4)

    assert torch.all(out1 == 0.5)
    assert torch.all(out4 == 0.5)


@pytest.mark.parametrize("rows", [1, 4])
def test_fused_gptq_graph_replays_strided_g_idx(fused_device, rows):
    module = _make_module(4, g_idx_transform=lambda g: _strided_g_idx(g, 2, 1))
    x = torch.zeros(rows, N, device=fused_device, dtype=torch.float16)
    x[:, 7] = 1

    with torch.inference_mode():
        can_fuse = module._can_use_rocm_gemv if rows == 1 else module._can_use_rocm_gemm
        assert can_fuse(x)
        expected = module(x)
        assert torch.all(expected == 0.5)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)
        graph.replay()
        assert torch.equal(captured, expected)

        x.zero_()
        x[:, 1] = 1
        graph.replay()
        expected = module(x)
        assert torch.all(expected == 0.125)
        assert torch.equal(captured, expected)
