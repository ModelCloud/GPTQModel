# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Construct the tiled NF28 representation directly from canonical groups."""

import ctypes
import functools
import importlib.util
from pathlib import Path

import torch

from . import nf28
from ._nf28_planes import NF28Planes


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


@functools.cache
def _kernel(device, aligned, write):
    source = Path(__file__).resolve().parents[1] / "gptqmodel_ext/nfx/nf28_pack.cu"
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(source, b"cutlass_nf28_pack", [
        f"-arch=sm_{major}{minor}", f"-DALIGNED={int(aligned)}", f"-DWRITE={int(write)}",
    ])


_TYPES = (ctypes.c_void_p,) * 10 + (ctypes.c_longlong,) * 5 + (ctypes.c_int,) * 4


def prepare_tiles(packed, escapes, exp_base, n, k, *, stage_on_cpu=False):
    """Build 64-by-64 tiles with bounded scratch, or return None for the tagged layout."""
    if (not packed.is_cuda or min(n, k) <= 0 or n % 64 or k % 64 or k * n >= 2**31
            or packed.is_neg() or escapes.is_neg()):
        return None
    if (packed.dtype != torch.uint8 or packed.shape != (n, k // 8 * nf28.GROUP_BYTES) or escapes.dtype != torch.int32
            or escapes.ndim != 2 or escapes.shape[1] != 8 or escapes.device != packed.device
            or not 0 <= exp_base <= nf28.SPEC.max_exp_base):
        raise ValueError("invalid NF28 packed operands")
    # NVIDIA uses native packing exclusively. Missing CUDA bindings let
    # prepare_nf28_planes fall through to its portable tagged layout.
    if torch.version.hip:
        if importlib.util.find_spec("triton") is None:
            return None
    elif driver is None:
        return None
    tiles = k * n // 4096
    device = packed.device
    aligned = packed.data_ptr() % 4 == 0 and packed.stride(0) % 4 == 0 and packed.stride(1) == 1
    with torch.cuda.device(device):
        counts = torch.empty(tiles, dtype=torch.int32, device=device)
        status = torch.empty((3, tiles), dtype=torch.uint8, device=device)
        if torch.version.hip:
            from ._nf28_pack_triton import cutlass_scan, cutlass_write

            args = (n, exp_base, escapes.shape[0], *packed.stride(), *escapes.stride(), aligned)
            cutlass_scan[(tiles,)](packed, escapes, counts, status, *args, tiles, num_warps=4, enable_fp_fusion=False)

            def write(size, buffers, start, first_id):
                cutlass_write[(size,)](packed, escapes, prefix, *buffers, start, first_id,
                                       *args, num_warps=4, enable_fp_fusion=False)
        else:
            stream = torch.cuda.current_stream(device).cuda_stream
            inputs = (packed.data_ptr(), escapes.data_ptr(), counts.data_ptr(), status.data_ptr())
            shape = (*packed.stride(), *escapes.stride(), escapes.shape[0], n, exp_base)

            def launch(size, outputs, start, first_id, writing):
                _, kernel = _kernel(device, aligned, writing)
                params = (*inputs, *outputs, *shape, start, first_id)
                _check(driver.cuLaunchKernel(kernel, size, 1, 1, 512, 1, 1, 0, stream, (params, _TYPES), 0))

            launch(tiles, (0,) * 6, 0, 0, False)

            def write(size, buffers, start, first_id):
                launch(size, (prefix.data_ptr(), *(b.data_ptr() for b in buffers)), start, first_id, True)

        prefix = torch.cumsum(counts, dim=0, dtype=torch.int32)
        count, unsafe, unsafe_doubled, invalid = torch.cat((prefix[-1:], status.amax(1).int())).tolist()
        if invalid:
            raise ValueError("escape index out of range")
        ids_bytes = tiles * 32 * 2
        total_bytes = ids_bytes + (count + 1) * 128
        safe = not unsafe or not unsafe_doubled
        if count > 32767 or total_bytes >= n * k // 2 or (torch.version.hip and not safe):
            return None

        if stage_on_cpu and not safe:
            return None
        output_device = "cpu" if stage_on_cpu else device
        high = torch.empty((k, n), dtype=torch.uint16, device=output_device)
        mid = torch.empty((k, n), dtype=torch.uint8, device=output_device)
        tail = torch.empty((k, n // 2), dtype=torch.uint8, device=output_device)
        data = torch.empty(total_bytes, dtype=torch.uint8, device=output_device)
        ids = data[:ids_bytes].view(torch.int16)
        corrections = data[ids_bytes:].view(torch.int8)
        corrections[:128].zero_()
        if stage_on_cpu:
            # Stage one MiB of tiled data at a time, preserving global correction indices.
            slab = 64
            ends = prefix[slab - 1::slab].tolist()
            if tiles % slab:
                ends.append(count)
            previous = 0
            for start, last in zip(range(0, tiles, slab), ends):
                stop = min(start + slab, tiles)
                destinations = [tensor.flatten()[start * width:stop * width] for tensor, width in
                                ((high, 4096), (mid, 4096), (tail, 2048), (ids, 32))]
                destinations.append(corrections[(previous + 1) * 128:(last + 1) * 128])
                buffers = [torch.empty_like(part, device=device) for part in destinations]
                write(stop - start, buffers, start, previous + 1)
                for part, buffer in zip(destinations, buffers):
                    part.copy_(buffer)
                del buffers, buffer
                previous = last
        else:
            write(tiles, (high, mid, tail, ids, corrections), 0, 0)
        return NF28Planes(high, mid, tail, data.view(torch.int32), -2, exp_base, safe, 4096 if not unsafe else 8192)


def prepare_tiles_host(packed, escapes, exp_base, n, k):
    """Stage immutable canonical GPU weights into compact tiled CPU buffers."""
    return prepare_tiles(packed, escapes, exp_base, n, k, stage_on_cpu=True)
