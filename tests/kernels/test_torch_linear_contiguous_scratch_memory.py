# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient planes for contiguous-group Torch 2/4/8-bit decode.

The canonical ``g_idx`` broadcast path used to unpack the complete input-row
plane before writing the dense output, materializing an INT32 shift plane and
an INT8/INT16 code plane beside the result.  It now unpacks group-aligned row
tiles.  These tests pin bitwise equality with the per-row gather path across
tile boundaries and a CPU/CUDA peak ceiling the full-plane path exceeds.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.torch import _decode_248_weight


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._track(out)
        return out


def _operands(bits, in_features, out_features, group_size, device):
    generator = torch.Generator().manual_seed(7)
    pack_factor = 32 // bits
    maxq = (1 << bits) - 1
    dequant_dtype = torch.int16 if bits == 8 else torch.int8
    rows = (in_features + pack_factor - 1) // pack_factor
    groups = (in_features + group_size - 1) // group_size
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (rows, out_features),
        generator=generator, dtype=torch.int32,
    )
    zeros = torch.randint(
        0, maxq + 1, (groups, out_features),
        generator=generator, dtype=dequant_dtype,
    )
    scales = (
        torch.rand(groups, out_features, generator=generator) * 0.02 + 1e-4
    ).to(torch.float16)
    g_idx = torch.arange(in_features, dtype=torch.int64) // group_size
    shifts = torch.arange(0, 32, bits, dtype=torch.int32).reshape(1, pack_factor, 1)
    return (
        qweight.to(device),
        zeros.to(device),
        g_idx.to(device),
        scales.to(device),
        shifts.to(device),
        pack_factor,
        maxq,
        dequant_dtype,
    )


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(
            actual.detach().cpu().contiguous().view(torch.uint8),
            expected.detach().cpu().contiguous().view(torch.uint8),
        )
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16])
def test_contiguous_tiled_decode_matches_gather_across_tiles(device, decode_dtype):
    in_features, out_features, group_size = 2048, 2048, 128
    target = torch.device(device)
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        4, in_features, out_features, group_size, target
    )
    common = {
        "pack_factor": pack_factor,
        "wf_unsqueeze_neg_one": shifts,
        "dequant_dtype": dequant_dtype,
        "maxq": maxq,
        "in_features": in_features,
        "decode_dtype": decode_dtype,
        "num_itr": 1,
    }
    gather = _decode_248_weight(
        qweight, zeros, g_idx, scales, contiguous_group_size=None, **common
    )
    tiled = _decode_248_weight(
        qweight, zeros, g_idx, scales, contiguous_group_size=group_size, **common
    )
    assert _bitwise_equal(tiled, gather)


@pytest.mark.parametrize("device", DEVICES)
def test_contiguous_decode_peak_is_bounded(device):
    in_features, out_features, group_size = 4096, 4096, 128
    target = torch.device(device)
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        4, in_features, out_features, group_size, target
    )
    operands = (qweight, zeros, g_idx, scales, shifts)
    kwargs = {
        "pack_factor": pack_factor,
        "wf_unsqueeze_neg_one": shifts,
        "dequant_dtype": dequant_dtype,
        "maxq": maxq,
        "in_features": in_features,
        "decode_dtype": torch.float16,
        "num_itr": 1,
        "contiguous_group_size": group_size,
    }
    if target.type == "cuda":
        torch.cuda.synchronize(target)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(target)
        baseline = torch.cuda.memory_allocated(target)
        output = _decode_248_weight(qweight, zeros, g_idx, scales, **kwargs)
        torch.cuda.synchronize(target)
        peak = (torch.cuda.max_memory_allocated(target) - baseline) / MIB
    else:
        probe = _LiveBytesProbe(ignore=operands)
        with torch.inference_mode(), probe:
            output = _decode_248_weight(qweight, zeros, g_idx, scales, **kwargs)
        peak = probe.peak / MIB
    output_bytes = output.numel() * output.element_size()
    assert output_bytes == 32 * MIB
    assert peak < 70.0, f"contiguous decode peak {peak:.1f} MiB"
