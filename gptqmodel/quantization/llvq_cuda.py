# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native CUDA integer LLVQ ranking and stable Golay shortlist selection."""

import ctypes
import functools
from pathlib import Path

import torch

from gptqmodel_torch._nvrtc import _check, compile_cuda, driver

from .llvq_codec import COSET_BUCKET_SHIFT


_ROOT = Path(__file__).resolve().parents[2] / "gptqmodel_ext/llvq"
_WALK = (ctypes.c_void_p,) * 8 + (ctypes.c_longlong,)
_SHORTLIST = (ctypes.c_void_p,) * 2


@functools.cache
def _kernel(device, name, option):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_ROOT / f"{name}.cu", f"cutlass_llvq_{name}".encode(), [
        f"-arch=sm_{major}{minor}", f"-DSHIFT={COSET_BUCKET_SHIFT}", option,
    ])


def walk(data, cosets, tables):
    encode = cosets is not None
    n = data.shape[0]
    shape = (n,) if encode else (n, 24)
    output = torch.empty(shape, device=data.device, dtype=torch.int64 if encode else torch.float32)
    if n:
        data = data.to(torch.float32 if encode else torch.int64).contiguous().resolve_neg()
        if encode:
            cosets = cosets.long().contiguous().resolve_neg()
        with torch.cuda.device(data.device):
            _, fn = _kernel(data.device, "walk", f"-DENCODE={int(encode)}")
            args = (
                data.data_ptr(), cosets.data_ptr() if encode else 0, tables.order.data_ptr(),
                tables.group.data_ptr(), tables.offsets.data_ptr(), tables.cumulative.data_ptr(),
                tables.coset_buckets.data_ptr(), output.data_ptr(), n,
            )
            stream = torch.cuda.current_stream(data.device).cuda_stream
            # Single-warp blocks reduce the long tail of independent suffix walks on large batches.
            threads = 32 if not encode and n > 65536 else 128
            blocks = (n + threads - 1) // threads
            _check(driver.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, (args, _WALK), 0))
    return output


def shortlist(costs, k):
    rows = costs.shape[0]
    costs = costs.float().contiguous().resolve_neg()
    result = torch.empty((rows, k), dtype=torch.int64, device=costs.device)
    if rows:
        with torch.cuda.device(costs.device):
            _, fn = _kernel(costs.device, "shortlist", f"-DK={k}")
            args = (costs.data_ptr(), result.data_ptr())
            stream = torch.cuda.current_stream(costs.device).cuda_stream
            _check(driver.cuLaunchKernel(fn, rows, 1, 1, 256, 1, 1, 0, stream, (args, _SHORTLIST), 0))
    return result
