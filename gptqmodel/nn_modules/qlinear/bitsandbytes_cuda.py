# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decode NF4 and FP4 on CUDA without retaining an expanded weight."""

import ctypes
import functools
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/bitsandbytes/dequant.cu"
_OUTPUTS = (torch.float32, torch.float16, torch.bfloat16)
_ABSMAX_ARGS = (ctypes.c_void_p,) * 5 + (ctypes.c_longlong,)
_DECODE_ARGS = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) * 2
_COMPRESSED_DECODE_ARGS = (ctypes.c_void_p,) * 7 + (ctypes.c_longlong,) * 2
# Elements expanded per chunk by the portable compressed-scale fallback.
# Keeping this bounded avoids materializing a full-width INT64 index tensor
# beside the FP32 scale vector on ROCm, CPU and installations without NVRTC.
_PORTABLE_EXPAND_CHUNK = 1 << 16


@functools.cache
def _supported(device):
    return (driver is not None and device.type == "cuda" and torch.version.hip is None
            and torch.cuda.get_device_capability(device)[0] >= 8)


@functools.cache
def _kernel(device, kind, blocksize, compressed=False, nested_blocksize=1):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [
        f"-arch=sm_{major}{minor}", f"-DTYPE={kind}", f"-DBS={blocksize}",
        f"-DCOMPRESSED={1 if compressed else 0}",
    ]
    if compressed:
        flags.append(f"-DNBS={nested_blocksize}")
    return compile_cuda(
        _SOURCE, b"cutlass_bnb_decode" if kind else b"cutlass_bnb_absmax", flags
    )


def _launch(out, kind, blocksize, args, *, compressed=False, nested_blocksize=1):
    with torch.cuda.device(out.device):
        _, kernel = _kernel(
            out.device, kind, blocksize, compressed, nested_blocksize if compressed else 1
        )
        stream = torch.cuda.current_stream(out.device).cuda_stream
        tile = 1024 if kind else 256
        blocks = (out.numel() + tile - 1) // tile
        if not kind:
            types = _ABSMAX_ARGS
        elif compressed:
            types = _COMPRESSED_DECODE_ARGS
        else:
            types = _DECODE_ARGS
        _check(driver.cuLaunchKernel(kernel, blocks, 1, 1, 256, 1, 1, 0, stream, (args, types), 0))


def _compressed_scale_metadata(quant_state):
    """Return the nested codebook, scales, offset and block size.

    ``compress_statistics`` stores ``absmax`` as blockwise-quantized ``uint8``;
    the nested metadata expands it to a scale tensor, never a dequantized
    weight.  Validate the nested block size before either the native CUDA or
    portable expansion reads it.
    """

    absmax = quant_state.absmax
    state2 = getattr(quant_state, "state2", None)
    if state2 is None:
        raise RuntimeError("bitsandbytes compressed absmax is missing its nested state")
    code = state2.code
    nested = state2.absmax
    blocksize = int(state2.blocksize)
    offset = quant_state.offset
    if blocksize <= 0 or nested.numel() * blocksize < absmax.numel():
        raise ValueError("Invalid bitsandbytes nested block size or scales")
    # Native launches consume physical storage without PyTorch view flags.
    if isinstance(offset, torch.Tensor):
        offset = offset.resolve_neg()
    return code.resolve_neg(), nested.resolve_neg(), offset, blocksize


def _expand_absmax_portable(absmax, code, nested, blocksize, offset) -> torch.Tensor:
    """Expand compressed absmax in bounded chunks without a full index vector."""

    flat = absmax.reshape(-1)
    size = flat.numel()
    out = torch.empty(size, dtype=torch.float32, device=absmax.device)
    if size == 0:
        return out
    groups = max(1, _PORTABLE_EXPAND_CHUNK // blocksize)
    step = groups * blocksize
    for start in range(0, size, step):
        stop = min(start + step, size)
        values = code.index_select(0, flat[start:stop].long())
        first_group = start // blocksize
        full = (stop - start) // blocksize
        if full:
            values[: full * blocksize].view(full, blocksize).mul_(
                nested[first_group : first_group + full, None]
            )
        remainder = (stop - start) - full * blocksize
        if remainder:
            values[full * blocksize :].mul_(nested[first_group + full])
        values.add_(offset)
        out[start:stop] = values
    return out


def _absmax_fp32(quant_state) -> torch.Tensor:
    """Return a flat FP32 absmax vector for ``quant_state``.

    ``compress_statistics`` stores absmax as blockwise-quantized ``uint8``; the
    expansion is a scale tensor (``numel / block_size`` entries), never a
    dequantized weight, so materializing it does not violate the no-dense-cache
    rule.
    """

    absmax = quant_state.absmax.resolve_neg()
    if absmax.dtype != torch.uint8:
        return absmax.reshape(-1).float().contiguous()

    code, nested, offset, blocksize = _compressed_scale_metadata(quant_state)
    code = code.to(torch.float32)
    nested = nested.to(torch.float32).reshape(-1)
    if (
        _supported(absmax.device) and absmax.is_contiguous() and absmax.numel() > 0
        and code.is_contiguous() and code.ndim == 1 and code.numel() >= 256
        and nested.is_contiguous()
        and isinstance(offset, torch.Tensor) and offset.ndim == 0 and offset.dtype == torch.float32
        and offset.device == code.device == nested.device == absmax.device
    ):
        size = absmax.numel()
        out = torch.empty(size, dtype=torch.float32, device=absmax.device)
        _launch(out, 0, blocksize, (
            absmax.data_ptr(), code.data_ptr(), nested.data_ptr(), offset.data_ptr(), out.data_ptr(), size,
        ))
        return out

    return _expand_absmax_portable(absmax, code, nested, blocksize, offset)


def _codebook(quant_state, device) -> torch.Tensor:
    code = getattr(quant_state, "code", None)
    if code is None:
        import bitsandbytes as bnb

        code = bnb.functional.get_4bit_type(quant_state.quant_type, device="cpu")
    return code.to(device=device, dtype=torch.float32).reshape(-1).contiguous().resolve_neg()


def _uniform_flat_stride(tensor: torch.Tensor) -> Optional[int]:
    """Return the element stride for a uniform flat view, or ``None``."""

    if tensor.numel() <= 1:
        return 1
    if tensor.is_contiguous():
        return 1
    if any(stride <= 0 for stride in tensor.stride()):
        return None
    base = None
    expected = None
    for dim in range(tensor.ndim - 1, -1, -1):
        if tensor.shape[dim] == 1:
            continue
        stride = tensor.stride(dim)
        if base is None:
            base = stride
            expected = stride * tensor.shape[dim]
        elif stride != expected:
            return None
        else:
            expected *= tensor.shape[dim]
    return base if base is not None else 1


def _packed_bytes(qweight: torch.Tensor):
    """Return a byte-addressable packed view and its element stride.

    Contiguous or uniformly strided ``uint8`` weights are passed to the kernel
    directly.  Other storage layouts keep the previous contiguous copy.
    """

    if qweight.dtype == torch.uint8:
        stride = _uniform_flat_stride(qweight)
        if stride is not None:
            return qweight, stride
    return qweight.reshape(-1).contiguous().view(torch.uint8), 1


def dequantize_4bit(qweight: torch.Tensor, quant_state, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Dequantize a bitsandbytes 4-bit weight in global nibble order."""

    out_features, in_features = quant_state.shape
    dtype = out_dtype or quant_state.dtype
    out = torch.empty((out_features, in_features), device=qweight.device, dtype=dtype)
    count = out.numel()
    if not count:
        return out
    qweight = qweight.resolve_neg()
    packed, packed_stride = _packed_bytes(qweight)
    blocksize = int(quant_state.blocksize)
    absmax = quant_state.absmax.resolve_neg()
    compressed = absmax.dtype == torch.uint8
    metadata = _compressed_scale_metadata(quant_state) if compressed else None
    table = _codebook(quant_state, qweight.device)
    if (blocksize <= 0 or packed.numel() * 2 < count or table.numel() < 16
            or absmax.numel() * blocksize < count or absmax.device != packed.device):
        raise ValueError("Invalid bitsandbytes packed weight, codebook or scales")
    kind = _OUTPUTS.index(dtype) + 1 if dtype in _OUTPUTS else None
    if _supported(out.device) and kind is not None and blocksize % 4 == 0:
        if compressed:
            code, nested, offset, nested_blocksize = metadata
            if (
                isinstance(offset, torch.Tensor) and offset.ndim == 0
                and offset.dtype == torch.float32
                and absmax.is_contiguous()
                and code.device == packed.device == nested.device == offset.device
                and code.is_contiguous() and code.ndim == 1 and code.numel() >= 256
                and code.dtype == torch.float32
                and nested.is_contiguous() and nested.dtype == torch.float32
            ):
                _launch(out, kind, blocksize, (
                    packed.data_ptr(), table.data_ptr(), absmax.data_ptr(),
                    code.data_ptr(), nested.data_ptr(), offset.data_ptr(),
                    out.data_ptr(), count, packed_stride,
                ), compressed=True, nested_blocksize=nested_blocksize)
                return out
        elif (
            absmax.dtype == torch.float32 and absmax.is_contiguous()
            and absmax.device == packed.device
        ):
            _launch(out, kind, blocksize, (
                packed.data_ptr(), table.data_ptr(), absmax.data_ptr(),
                out.data_ptr(), count, packed_stride,
            ))
            return out
        scales = _absmax_fp32(quant_state)
        if scales.numel() * blocksize < count or scales.device != packed.device:
            raise ValueError("Invalid bitsandbytes packed weight, codebook or scales")
        _launch(out, kind, blocksize, (
            packed.data_ptr(), table.data_ptr(), scales.data_ptr(),
            out.data_ptr(), count, packed_stride,
        ))
        return out

    # Bound temporary indices on ROCm, CPU and installations without NVRTC.
    scales = _absmax_fp32(quant_state)
    if scales.numel() * blocksize < count or scales.device != packed.device:
        raise ValueError("Invalid bitsandbytes packed weight, codebook or scales")
    packed = qweight.reshape(-1).contiguous().view(torch.uint8)
    flat = out.view(-1)
    for start in range(0, count, 1 << 20):
        stop = min(count, start + (1 << 20))
        data = packed[start // 2:(stop + 1) // 2]
        codes = torch.stack((data >> 4, data & 15), dim=1).flatten()[:stop - start]
        factors = scales[torch.arange(start, stop, device=out.device) // blocksize]
        flat[start:stop] = table[codes.long()] * factors
    return out


def dequantize_4bit_rows(
    qweight: torch.Tensor,
    quant_state,
    row_start: int,
    row_stop: int,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize a contiguous output-row range of a packed 4-bit weight.

    The packed nibbles and block scales are flat over ``(out_features,
    in_features)``.  A row tile whose first element is aligned to a scale
    block can be decoded from a bounded slice of the packed bytes and block
    scales without materializing the full weight.  Compressed nested scales
    additionally require the first block to align with the nested block size.
    """

    out_features, in_features = quant_state.shape
    if not (0 <= row_start < row_stop <= out_features):
        raise ValueError(f"Invalid 4-bit row range [{row_start}, {row_stop})")
    blocksize = int(quant_state.blocksize)
    start_element = row_start * in_features
    stop_element = row_stop * in_features
    if blocksize <= 0 or start_element % blocksize != 0:
        raise ValueError("4-bit row tile is not aligned to its scale block")
    count = stop_element - start_element
    if count <= 0:
        raise ValueError("4-bit row tile is empty")

    packed = qweight.reshape(-1)
    tile_packed = packed[start_element // 2 : (stop_element + 1) // 2]
    absmax = quant_state.absmax
    start_block = start_element // blocksize
    block_count = (count + blocksize - 1) // blocksize
    tile_absmax = absmax[start_block : start_block + block_count]
    code = getattr(quant_state, "code", None)
    quant_type = getattr(quant_state, "quant_type", None)
    state = SimpleNamespace(
        shape=(row_stop - row_start, in_features),
        dtype=quant_state.dtype,
        code=code,
        quant_type=quant_type,
        absmax=tile_absmax,
        blocksize=blocksize,
    )
    if absmax.dtype == torch.uint8:
        state2 = getattr(quant_state, "state2", None)
        if state2 is None:
            raise RuntimeError("bitsandbytes compressed absmax is missing its nested state")
        nested_blocksize = int(state2.blocksize)
        if nested_blocksize <= 0 or start_block % nested_blocksize != 0:
            raise ValueError("4-bit row tile is not aligned to its nested scale block")
        nested_start = start_block // nested_blocksize
        nested_count = (block_count + nested_blocksize - 1) // nested_blocksize
        state.state2 = SimpleNamespace(
            code=state2.code,
            absmax=state2.absmax[nested_start : nested_start + nested_count],
            blocksize=nested_blocksize,
        )
        state.offset = quant_state.offset
    tile_dtype = out_dtype or quant_state.dtype
    if _supported(qweight.device) and tile_dtype in _OUTPUTS and blocksize % 4 == 0:
        return dequantize_4bit(tile_packed, state, out_dtype=tile_dtype)

    # ROCm and CPU use bitsandbytes' own blockwise kernels for the row tile.
    # Rebuilding the nested QuantState keeps the expanded scales bounded to the
    # tile's block count.
    import bitsandbytes as bnb

    codebook = code
    if codebook is None:
        codebook = bnb.functional.get_4bit_type(quant_state.quant_type, device="cpu")
    codebook = codebook.to(device=tile_packed.device, dtype=torch.float32)
    nested_state = None
    if absmax.dtype == torch.uint8:
        nested_state = bnb.functional.QuantState(
            absmax=state.state2.absmax,
            shape=(state.state2.absmax.numel(),),
            code=state.state2.code.to(device=tile_packed.device, dtype=torch.float32),
            blocksize=state.state2.blocksize,
            dtype=torch.float32,
        )
    bnb_state = bnb.functional.QuantState(
        absmax=state.absmax,
        shape=state.shape,
        code=codebook,
        blocksize=blocksize,
        quant_type=quant_state.quant_type,
        dtype=tile_dtype,
        offset=state.offset if absmax.dtype == torch.uint8 else None,
        state2=nested_state,
    )
    return bnb.functional.dequantize_4bit(tile_packed.view(-1, 1), quant_state=bnb_state)
