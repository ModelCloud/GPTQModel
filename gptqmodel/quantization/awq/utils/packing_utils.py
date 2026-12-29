# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq

import threading

import torch

from gptqmodel_torch.awq import (
    _AWQ_DEQUANT_TILE_BYTES,
    AWQ_REVERSE_ORDER,
    _derive_awq_shifts,
    _pack_contiguous,
)
from gptqmodel_torch.awq import (
    AWQ_ORDER as AWQ_ORDER,
)
from gptqmodel_torch.awq import (
    _unpack_columnwise as _unpack_columnwise,
)
from gptqmodel_torch.awq import (
    dequantize_gemm as _decode_awq,
)
from gptqmodel_torch.awq import (
    pack_awq as pack_awq,
)
from gptqmodel_torch.awq import (
    pack_awq_columns as pack_awq_columns,
)
from gptqmodel_torch.awq import (
    reverse_awq_order as reverse_awq_order,
)
from gptqmodel_torch.awq import (
    unpack_awq as unpack_awq,
)
from gptqmodel_torch.layout import is_transformers_conv1d

from ....utils.torch import dynamo_is_compiling


def source_weight_out_in(linear: torch.nn.Module) -> torch.Tensor:
    """Return ``linear``'s weight in the Linear ``[out_features, in_features]`` layout.

    ``transformers.Conv1D`` (GPT-2 and friends) stores ``[in_features,
    out_features]``. AWQ pads and groups along the input-channel axis, so every
    AWQ packer must transpose a Conv1D before packing, exactly like the GPTQ
    packer does (#4887). A Linear weight is returned unchanged.
    """

    weight = linear.weight.detach()
    if is_transformers_conv1d(linear):
        weight = weight.t()
    return weight


def pack_exllama(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    if bits == 4:
        shifts = torch.arange(0, 32, bits, device=iweights.device)
        iweights = iweights.view(iweights.shape[0] // 8, 8, -1)
        if iweights.device.type == "npu":
            powers = torch.pow(torch.full_like(shifts, 2, dtype=torch.int64), shifts.to(torch.int64))
            qweight = (iweights.to(torch.int64) * powers[None, :, None]).sum(dim=1).to(torch.int32)
        else:
            # Pack one lane at a time in INT32. The modulo-2^32 sum matches
            # the previous INT64 sum narrowed to INT32, while avoiding the
            # full-width INT64 shifted copy of every code.
            qweight = torch.zeros((iweights.shape[0], iweights.shape[2]), dtype=torch.int32, device=iweights.device)
            for lane in range(8):
                shifted = iweights[:, lane, :].to(dtype=torch.int32, copy=True)
                shifted.bitwise_left_shift_(lane * bits)
                qweight.add_(shifted)
                del shifted
        izeros = izeros.view(-1, izeros.shape[1] // 8, 8)
        if izeros.device.type == "npu":
            powers = torch.pow(torch.full_like(shifts, 2, dtype=torch.int64), shifts.to(torch.int64))
            qzeros = (izeros.to(torch.int64) * powers[None, None, :]).sum(dim=-1).to(torch.int32)
        else:
            qzeros = torch.zeros((izeros.shape[0], izeros.shape[1]), dtype=torch.int32, device=izeros.device)
            for lane in range(8):
                shifted = izeros[:, :, lane].to(dtype=torch.int32, copy=True)
                shifted.bitwise_left_shift_(lane * bits)
                qzeros.add_(shifted)
                del shifted
        return qweight, qzeros
    # GPTQ/ExLlama packs the input axis of qweight and the output axis of
    # qzeros. Transposing lets the same continuous stream helper cover both.
    return _pack_contiguous(iweights.T, bits).T.contiguous(), _pack_contiguous(izeros, bits)


def unpack_reorder_pack(qweight, qzeros, bits):
    # The reverse extraction offsets emit INT4 codes in natural column order
    # directly, and every unpacked code is already masked to its bit width.
    # Decoding as INT32 avoids the full INT64 code plane and the separate
    # column gather that ``reverse_awq_order`` used to allocate.
    shifts = _derive_awq_shifts(qweight.device, bits) if bits == 4 else None
    iweight = _unpack_columnwise(qweight, bits, dtype=torch.int32, shifts=shifts)
    izeros = _unpack_columnwise(qzeros, bits, dtype=torch.int32, shifts=shifts) if qzeros is not None else qzeros

    # Pack the qweight and qzeros tensors
    qweight, qzeros = pack_exllama(iweight, izeros, bits)

    return qweight, qzeros


# Extraction offsets for a four-bit decode, in AWQ reverse lane order. The
# table is derived with device-side arithmetic because a host-to-device copy is
# rejected inside a CUDA-graph capture and must not run on every portable AWQ
# forward (#4914). Keep one buffer per device.
#
# Two rules govern publication:
#
# * A capture records device work instead of running it, so a table first built
#   inside `torch.cuda.graph(...)` holds uninitialized memory until the graph
#   is replayed. Publishing it would make every later eager dequant decode with
#   those zeros after an abandoned capture (#5094). A capture therefore gets an
#   uncached tensor and only an eager call publishes.
# * Device arithmetic is only *enqueued* on the caller's current stream.
#   Publishing it before that work runs let another stream's lock-free cache
#   hit launch `dequantize_gemm` with uninitialized offsets (#5191). An eager
#   miss therefore copies a tiny pinned host table with a blocking copy: when
#   the copy returns, the published values are complete in device memory and
#   valid on every stream. That is one 64-byte copy once per process and
#   device, cheaper than creating and synchronizing a private stream for the
#   same barrier; the warm path is unchanged.
_AWQ_SHIFTS_CACHE = {}
_AWQ_SHIFTS_LOCK = threading.Lock()


def _is_current_stream_capturing(device: torch.device) -> bool:
    """Whether a CUDA/ROCm graph capture is recording on this stream."""

    # ROCm also reports its device as ``cuda`` and exposes the same API.
    if device.type != "cuda":
        return False
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except Exception:  # noqa: BLE001 - backend without capture support
        return False


def _awq_shift_values(bits: int) -> list[int]:
    """Host-side extraction offsets in AWQ reverse lane order."""
    return [lane * bits for lane in AWQ_REVERSE_ORDER]


def _awq_shifts(device: torch.device, bits: int) -> torch.Tensor:
    """Return the cached four-bit extraction offsets for ``device``."""

    key = (device.type, device.index, bits)
    cached = _AWQ_SHIFTS_CACHE.get(key)
    if cached is not None:
        return cached
    if dynamo_is_compiling():
        # A traced graph cannot enter the Python lock. The value is a pure
        # function of device/bits, so derive it without publishing (a state
        # write); the eager warmup caches the same tensor for later calls.
        return _derive_awq_shifts(device, bits)
    capturing = _is_current_stream_capturing(device)
    with _AWQ_SHIFTS_LOCK:
        cached = _AWQ_SHIFTS_CACHE.get(key)
        if cached is None:
            if capturing:
                # Recorded, not run: return it uncached and let the graph own it.
                cached = _derive_awq_shifts(device, bits)
            elif device.type == "cuda":
                # A blocking copy from pinned host memory has completed when it
                # returns, so the published table is valid on every stream.
                host = torch.tensor(_awq_shift_values(bits), dtype=torch.int64).pin_memory()
                cached = host.to(device=device, non_blocking=False)
            else:
                # CPU and other backends run this arithmetic synchronously.
                cached = _derive_awq_shifts(device, bits)
            if not capturing:
                _AWQ_SHIFTS_CACHE[key] = cached
        return cached


def dequantize_gemm(qweight, qzeros, scales, bits, group_size):
    """Decode with the inference backend's per-device shift table."""
    shifts = _awq_shifts(qweight.device, bits) if bits == 4 else None
    return _decode_awq(qweight, qzeros, scales, bits, group_size, shifts=shifts, tile_bytes=_AWQ_DEQUANT_TILE_BYTES)
