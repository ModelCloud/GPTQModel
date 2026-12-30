# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Row-chunked wide reductions bound transient Paro and SINQ scratch."""

from __future__ import annotations

import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear import paro as paro_module
from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module
from gptqmodel.nn_modules.qlinear import sinq as sinq_module
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    AWQ_ORDER,
    pack_awq_columns,
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024 * 1024
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU required")
requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA Paro path required",
)


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak live storage bytes of tensors produced by Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _packed_buffers(bits, in_features, out_features, group_size, *, seed=0):
    torch.manual_seed(seed)
    groups = in_features // group_size
    codes = torch.randint(0, 1 << bits, (in_features, out_features), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (groups, out_features), dtype=torch.int32)
    qweight = pack_awq_columns(codes, bits, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, bits, order=AWQ_ORDER)
    scales = torch.rand(groups, out_features, dtype=torch.float32) * 0.5 + 0.25
    return qweight, qzeros, scales


def _paro_module(
    cls,
    in_features,
    out_features,
    *,
    device,
    dtype=torch.float16,
    seed=0,
    group_size=128,
):
    module = cls(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=dtype)
    qweight, qzeros, scales = _packed_buffers(4, in_features, out_features, group_size, seed=seed)
    module.qweight.copy_(qweight.to(device=device))
    module.qzeros.copy_(qzeros.to(device=device))
    module.scales = scales.to(device=device, dtype=torch.float32)
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=group_size,
        krot=8,
        dtype=dtype,
        device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def _oracle_weight_fp64(qweight, qzeros, scales, bits, group_size):
    iweight, izeros = unpack_awq(qweight.cpu(), qzeros.cpu(), bits)
    iweight, izeros = reverse_awq_order(iweight, izeros, bits)
    mask = (1 << bits) - 1
    iweight = torch.bitwise_and(iweight, mask).double()
    izeros = torch.bitwise_and(izeros, mask).double()
    group_index = torch.arange(iweight.shape[0]) // group_size
    return (iweight - izeros[group_index]) * scales.cpu().double()[group_index]


def _assert_oracle(actual, x, module):
    weight = _oracle_weight_fp64(module.qweight, module.qzeros, module.scales, module.bits, module.group_size)
    flat_x = x.cpu().reshape(-1, x.shape[-1]).double()
    expected = flat_x @ weight
    if module.bias is not None:
        expected = expected + module.bias.cpu().double()
    expected = expected.reshape(x.shape[:-1] + (weight.shape[-1],)).to(x.dtype)
    expected = expected.to(device=actual.device)
    assert actual.dtype == x.dtype
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    eps = torch.finfo(actual.dtype).eps
    scale = max(1.0, expected.float().abs().max().item())
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=max(1e-3, 4 * eps),
        atol=max(1e-3, 4 * eps * scale),
    )


def _peak_delta_cuda(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paro_dense_row_chunks_keep_fp64_oracle(monkeypatch, dtype):
    module = _paro_module(ParoLinear, 128, 256, device="cpu", dtype=dtype, seed=41)
    x = torch.randn(512, 128, dtype=dtype)
    monkeypatch.setattr(paro_module, "PARO_DENSE_ROW_CHUNK_BYTES", 64 * 1024, raising=False)
    monkeypatch.setattr(paro_module, "PARO_DENSE_ROW_CHUNK_MIN_ROWS", 1, raising=False)
    with torch.inference_mode():
        actual = module._dense_matmul_for_dtype(x, torch.float32)
    _assert_oracle(actual, x, module)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dense_non_tiled_row_chunks_bound_peak():
    module = _paro_module(ParoLinear, 2048, 8192, device="cuda")
    x = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta_cuda(lambda: module._dense_matmul_for_dtype(x, torch.float32))
    assert peak < 140 * MIB, f"dense non-tiled peak {peak / MIB:.1f} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dense_tiled_row_chunks_bound_peak():
    module = _paro_module(ParoLinear, 4096, 8192, device="cuda")
    x = torch.randn(1024, 4096, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta_cuda(lambda: module._dense_matmul_for_dtype(x, torch.float32))
    assert peak < 108 * MIB, f"dense tiled peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.float32])
def test_paro_tiled_matmul_row_chunks_keep_fp64_oracle(monkeypatch, bias_dtype):
    module = _paro_module(ParoLinear, 64, 64, device="cpu", dtype=torch.float16, seed=42, group_size=64)
    if bias_dtype is None:
        module.bias = None
    else:
        module.bias = torch.randn(64, dtype=bias_dtype)
    x = torch.randn(2048, 64, dtype=torch.float16)
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        actual = module._dense_matmul_tiled(x, torch.float32, bias, 16)
    _assert_oracle(actual, x, module)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_batch_tiled_row_chunks_bound_peak():
    module = _paro_module(ParoLinear, 2048, 8192, device="cuda")
    x = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta_cuda(lambda: module._forward_dense_batch(x))
    assert peak < 92 * MIB, f"batch tiled peak {peak / MIB:.1f} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_batch_tiled_row_chunks_match_oracle():
    module = _paro_module(ParoLinear, 128, 4096, device="cuda", seed=43)
    x = torch.randn(2048, 128, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        actual = module._forward_dense_batch_tiled(x, bias, 4096)
    _assert_oracle(actual, x, module)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_wide_row_chunks_bound_peak():
    pytest.importorskip("triton")
    module = _paro_module(ParoTritonLinear, 2048, 8192, device="cuda")
    x = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        peak = _peak_delta_cuda(lambda: module._forward_triton_dense(x))
    assert peak < 88 * MIB, f"triton dense peak {peak / MIB:.1f} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paro_triton_wide_row_chunks_match_oracle(monkeypatch, dtype):
    pytest.importorskip("triton")
    module = _paro_module(ParoTritonLinear, 128, 256, device="cuda", dtype=dtype, seed=44)
    x = torch.randn(8, 128, dtype=dtype, device="cuda")
    monkeypatch.setattr(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_MIN_TOTAL_ROWS", 4, raising=False)
    monkeypatch.setattr(paro_triton_module, "PARO_TRITON_WIDE_CHUNK_MIN_OUTPUT_BYTES", 1, raising=False)
    with torch.inference_mode():
        # The module's own scale dtype is FP32, so this exercises the direct
        # decode path while the small shape forces the row-chunk loop.
        actual = module._forward_triton_dense(x)
    _assert_oracle(actual, x, module)


def test_sinq_tiled_row_chunks_keep_fp64_oracle(monkeypatch):
    module = SinqLinear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=128,
        bias=True,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook="uniform",
        tiling_mode="2d",
    )
    torch.manual_seed(45)
    module.qweight = torch.randint(0, 2**31 - 1, ((128 // 32) * 4, 128), dtype=torch.int32)
    module.scales = (torch.rand(2, 128, dtype=torch.float32) * 0.01 + 0.001).to(torch.float16)
    module.qzeros = torch.randint(0, 2**31 - 1, (2, 128 // 8), dtype=torch.int32)
    module.g_idx = (torch.arange(128) // 64).to(torch.int32)
    module.sinq_scale = torch.rand(2, 128, dtype=torch.float32) * 0.5 + 0.5
    module.bias = torch.randn(128, dtype=torch.float32)
    module.adapter = None
    module.qzero_format(format=2)
    module.post_init()
    x = torch.randn(512, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(sinq_module.SinqLinear, "DECODE_ACT_CHUNK_BYTES", 16 * 1024, raising=False)
    with torch.no_grad():
        actual = module(x)
        weight = module.effective_weight(dtype=torch.float64)
        expected = F.linear(
            x.double(),
            weight.T,
            bias=module.bias.double() if module.bias is not None else None,
        ).to(x.dtype)
    assert actual.dtype == x.dtype
    eps = torch.finfo(x.dtype).eps
    scale = max(1.0, expected.float().abs().max().item())
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=max(1e-3, 4 * eps),
        atol=max(1e-3, 4 * eps * scale),
    )


def test_sinq_tiled_row_chunks_bound_cpu_peak():
    module = SinqLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        in_features=256,
        out_features=256,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook="uniform",
        tiling_mode="2d",
    )
    torch.manual_seed(46)
    module.qweight = torch.randint(0, 2**31 - 1, ((256 // 32) * 4, 256), dtype=torch.int32)
    module.scales = (torch.rand(2, 256, dtype=torch.float32) * 0.01 + 0.001).to(torch.float16)
    module.qzeros = torch.randint(0, 2**31 - 1, (2, 256 // 8), dtype=torch.int32)
    module.g_idx = (torch.arange(256) // 128).to(torch.int32)
    module.sinq_scale = torch.rand(2, 256, dtype=torch.float32) * 0.5 + 0.5
    module.bias = None
    module.adapter = None
    module.qzero_format(format=2)
    module.post_init()
    x = torch.randn(32768, 256, dtype=torch.bfloat16)
    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad(), probe:
        module(x)
    assert probe.peak < 60 * MIB, f"SINQ CPU peak {probe.peak / MIB:.1f} MiB"


@requires_cuda
@pytest.mark.cuda
def test_sinq_tiled_row_chunks_bound_cuda_peak():
    module = SinqLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        in_features=2048,
        out_features=2048,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook="uniform",
        tiling_mode="2d",
    ).to("cuda")
    torch.manual_seed(47)
    module.qweight = torch.randint(0, 2**31 - 1, ((2048 // 32) * 4, 2048), dtype=torch.int32, device="cuda")
    module.scales = (torch.rand(16, 2048, dtype=torch.float32, device="cuda") * 0.01 + 0.001).to(torch.float16)
    module.qzeros = torch.randint(0, 2**31 - 1, (16, 2048 // 8), dtype=torch.int32, device="cuda")
    module.g_idx = (torch.arange(2048, device="cuda") // 128).to(torch.int32)
    module.sinq_scale = torch.rand(16, 2048, dtype=torch.float32, device="cuda") * 0.5 + 0.5
    module.bias = None
    module.adapter = None
    module.qzero_format(format=2)
    module.post_init()
    x = torch.randn(4096, 2048, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        peak = _peak_delta_cuda(lambda: module(x))
    assert peak < 50 * MIB, f"SINQ CUDA peak {peak / MIB:.1f} MiB"


def test_paro_dense_tiled_row_chunks_bound_cpu_peak():
    module = _paro_module(ParoLinear, 128, 256, device="cpu", dtype=torch.float16, seed=48)
    x = torch.randn(2048, 128, dtype=torch.float16)
    with torch.inference_mode():
        bias = module._bias_for_compute(device=x.device)
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            module._dense_matmul_tiled(x, torch.float32, bias, 128)
    assert probe.peak < 2.5 * MIB, f"Paro CPU tiled peak {probe.peak / MIB:.1f} MiB"
