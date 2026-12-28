# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SINQ tiled forward must not retain a full compute-dtype output copy.

The 2D and codebook SINQ paths decode bounded output-column tiles.  The old
forward collected every tile product into a Python list and concatenated them
in FP32/FP64 before rounding the visible output, so one call held two full
compute-dtype outputs at once.  The decoder also materialized separate
tile-sized gathers for the zero points and scales.  These tests bound the peak
transient storage and compare the result with an independent dense oracle.
"""

from __future__ import annotations

import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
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


def _build_module(
    codebook: str,
    device: torch.device | str,
    *,
    in_features: int = 512,
    out_features: int = 512,
    group_size: int = 64,
) -> SinqLinear:
    device = torch.device(device)
    torch.manual_seed(1234)
    bits = 4
    pack_factor = 32 // bits
    module = SinqLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook=codebook,
        tiling_mode="2d",
    ).to(device)
    groups = (in_features + group_size - 1) // group_size
    rows = (out_features + group_size - 1) // group_size
    module.qweight = torch.randint(
        0,
        2**31 - 1,
        ((in_features // 32) * bits, out_features),
        dtype=torch.int32,
        device=device,
    )
    module.scales = (
        torch.rand(groups, out_features, dtype=torch.float32, device=device) * 0.01
        + 0.001
    ).to(torch.float16)
    module.qzeros = torch.randint(
        0,
        2**31 - 1,
        (groups, out_features // pack_factor),
        dtype=torch.int32,
        device=device,
    )
    module.g_idx = (torch.arange(in_features, device=device) // group_size).to(
        torch.int32
    )
    module.sinq_scale = (
        torch.rand(rows, in_features, dtype=torch.float32, device=device) * 0.5 + 0.5
    )
    if codebook != "uniform":
        module.sinq_zero = torch.randn(
            groups, out_features, dtype=torch.float32, device=device
        )
    module.bias = None
    module.adapter = None
    module.qzero_format(format=2)
    module.post_init()
    return module


@pytest.mark.parametrize("codebook", ["uniform", "nf4"])
@pytest.mark.parametrize("device", DEVICES)
def test_sinq_tiled_forward_bounds_visible_output_scratch(codebook, device):
    module = _build_module(codebook, device)
    # Force many narrow tiles so the per-tile products cannot hide a
    # full-output staging copy.
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(256, module.in_features, dtype=torch.bfloat16, device=device)

    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad():
        with probe:
            actual = module(x)
    # Old path: flat_x (512 KiB) + FP32 pieces (512 KiB) + FP32 cat (512 KiB)
    # + BF16 cast (256 KiB) = ~1.8 MiB.  The visible-output path stays below
    # 1.3 MiB (flat_x + BF16 output + one narrow tile).
    assert probe.peak < 1.3 * MIB

    with torch.no_grad():
        weight = module.effective_weight(dtype=torch.float64)
        expected = F.linear(x.double(), weight.T).to(x.dtype)
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("codebook", ["uniform", "nf4"])
def test_sinq_tiled_decode_bounds_cuda_scratch(codebook):
    module = _build_module(
        codebook, "cuda", in_features=2048, out_features=2048, group_size=128
    )
    x = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        module(x)
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / MIB

    # The decoder used to hold two tile-sized gathers plus the difference and
    # product (16-21 MiB); folding in place keeps one bounded tile.
    assert peak < 14.0
