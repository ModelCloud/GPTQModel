# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

import math
import threading
from functools import lru_cache

import torch

from .....utils.host import to_cpu
from .....utils.p2p import safe_move_to
from ....ext import exllamav3_ext as ext
from ....q4nx import Q4NX_MULTIPLIER, decode_q4nx_states, unpack_q4nx_states
from ....r4nx import (
    R4NX_MULTIPLIER,
    decode_r4nx_states,
    encode_r4nx_states,
    unpack_r4nx_states,
)
from ....trellis import HALF_RATE_MASK, trellis_rate, validate_trellis_k
from ....util.hadamard import get_hadamard_dt
from ....util.memory import free_mem
from ....util.progress import ProgressBar
from ....util.tensor import save_tensor_image


# Constant
had_k, had_n = 128, 128

# EXL3 applies a 128-wide signed Hadamard transform to the weight and to the
# captured Hessian, and the runtime reconstructs in 128-wide output blocks.
# Logical output columns are zero-padded up to that block; input channels are
# not padded because the runtime has no activation-padding boundary.
EXL3_FEATURE_BLOCK = had_k

EXL3_HESSIAN_NUMERICAL_CONTRACT = "signed-block-hadamard-congruence-fp64-v1"
EXL3_HESSIAN_SYMMETRY_CONTRACT = "mean-with-transpose-fp64"
# Symmetrization tile edge. The fp64 working copy is C^2 either way; tiling
# bounds the *temporary* pair to this many elements instead of another C^2.
EXL3_HESSIAN_SYMMETRY_TILE = 1024
codebook_scale = 1.24371088


def exl3_stored_output_features(out_features: int) -> int:
    """Return the 128-aligned stored output width for a logical projection."""

    if (
        isinstance(out_features, bool)
        or not isinstance(out_features, int)
        or out_features <= 0
    ):
        raise ValueError("EXL3 projection out_features must be a positive integer")
    return math.ceil(out_features / EXL3_FEATURE_BLOCK) * EXL3_FEATURE_BLOCK


def validate_exl3_quantization_geometry(
    in_features: int,
    out_features: int,
    *,
    label: str = "EXL3 projection",
) -> int:
    """Validate EXL3's fixed 128-channel geometry and return the stored width.

    EXL3's Hadamard congruence and packed kernels operate on 128-wide input and
    output blocks. Output columns can be zero-padded in storage because the
    runtime crops them back to the logical width; input channels cannot,
    because the runtime reconstructs exactly ``in_features`` rows and has no
    boundary for padding the activation. Reject an unaligned input here, before
    capture, instead of failing an assertion after a full calibration pass.
    """

    if (
        isinstance(in_features, bool)
        or not isinstance(in_features, int)
        or in_features <= 0
    ):
        raise ValueError(f"{label} in_features must be a positive integer")
    if in_features % EXL3_FEATURE_BLOCK:
        raise ValueError(
            f"{label} has in_features={in_features}, which is not a multiple of "
            f"{EXL3_FEATURE_BLOCK}; EXL3 requires 128-aligned input features "
            "(pad the model width or exclude the projection)."
        )
    return exl3_stored_output_features(out_features)

codebook_mcg_mult = 0xCBAC1FED
codebook_mul1_mult = 0x83DCD12D

@lru_cache
def tensor_core_perm(device):
    perm_a = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm_a[t * 8 + 0] = r0 * 16 + c0
        perm_a[t * 8 + 1] = r1 * 16 + c0
        perm_a[t * 8 + 2] = r2 * 16 + c0
        perm_a[t * 8 + 3] = r3 * 16 + c0
        perm_a[t * 8 + 4] = r0 * 16 + c1
        perm_a[t * 8 + 5] = r1 * 16 + c1
        perm_a[t * 8 + 6] = r2 * 16 + c1
        perm_a[t * 8 + 7] = r3 * 16 + c1
    return torch.tensor(perm_a, dtype = torch.int, device = device)


@lru_cache
def tensor_core_perm_i(device):
    return torch.argsort(tensor_core_perm(device))


def tile_core_permute(rows: torch.Tensor, tiles_n: int) -> torch.Tensor:
    """Move a (16, tiles_n * 16) row block into the tensor core tile layout.

    ``tensor_core_perm`` reorders each 16x16 tile so that the source element
    ``r = 8*n + 2*a + m``, ``c = 8*q + b`` lands at ``p = 32*b + 8*a + 4*q + 2*n + m``.
    That mapping is a pure dimension permutation of the block, so it is expressed
    as a view plus a transpose rather than an index gather. The copy kernel this
    produces is coalesced and vectorized, where the gather reads one scattered
    element per thread. Both forms move the same values and are bit-identical.
    """

    return rows.reshape(2, 4, 2, tiles_n, 2, 8).permute(3, 5, 1, 4, 0, 2).reshape(tiles_n, 256)


def tile_core_permute_i(tiles: torch.Tensor, tiles_n: int, size_n: int) -> torch.Tensor:
    """Undo :func:`tile_core_permute`, back to a (16, size_n) row block."""

    return tiles.reshape(tiles_n, 8, 4, 2, 2, 2).permute(4, 2, 5, 0, 3, 1).reshape(16, size_n)


_DEFAULT_TILE_BATCH = 256
_Q4NX_WIDE_TILE_BATCH = 512
_Q4NX_NARROW_TILE_BATCH = 1024
# R4NX's launch-local history is 64 steps of int32 per beam slot: 32 KiB per
# tile with 128 slots, 8 KiB with the scale search's 32 and at most 4 KiB at
# 3.5/4.0 bpw. Bound a launch at 16 MiB or 8 MiB.
_R4NX_WIDE_TILE_BATCH = 512
_R4NX_NARROW_TILE_BATCH = 1024


def _tile_batch_size(limit: int = _DEFAULT_TILE_BATCH) -> int:
    """Tile slots per quantization launch.

    Legacy Viterbi histories use up to 2 GiB of per-stream scratch at 256
    slots. Q4NX's launch-local history is much smaller. An explicit
    ``KernelConfig.exl3_tile_batch`` can lower either codebook's limit.
    """

    from .....utils.kernel import get_kernel_config

    batch = get_kernel_config().exl3_tile_batch
    return limit if batch is None else max(1, min(limit, batch))


def _allocate_temp_buffers(device, K: int, batch: int):
    """Allocate one stream's worth of writable tile scratch.

    Both buffers are pure scratch that ``quantize_tiles_kernel`` fills before it
    reads anything back. Each launch covers every trellis position of every
    ``edges`` state of every tile slot it is given, so no element can be
    observed before it is written; zero-filling only costs a 537 MB memset per
    stream (measured 43.1 ms against 0.3 ms for the uninitialized allocation).
    """

    max_batch_size = batch
    temp_costs = torch.empty((max_batch_size, 2, 65536 >> K), dtype = torch.half, device = device)
    temp_edges = torch.empty((max_batch_size, 256, 65536 >> K), dtype = torch.short, device = device)
    return temp_costs, temp_edges


_workspace_registry_lock = threading.Lock()
_workspace_buffers = {}


def clear_tile_workspace() -> None:
    """Drop the process-wide per-stream tile scratch.

    ``_workspace_buffers`` keeps one scratch pair per device/K/stream so tile
    launches on the same stream can reuse it. Nothing else owns those tensors,
    so without this call a completed run leaves them allocated for the life of
    the process (512 MiB per device at K=4, 2 GiB at K=2). Call it once the
    run's quantization streams have drained.
    """

    with _workspace_registry_lock:
        _workspace_buffers.clear()


def _stream_temp_buffers(device, K: int, stream, batch: int):
    """Return the writable tile scratch owned by *stream*.

    A launch indexes the scratch by tile slot, so launches that may run at the
    same time must never share it. Every caller runs on the device's shared
    quantization stream (``get_quant_stream``), so the launch that fills the
    scratch and the one that reads it back are ordered by the stream itself, and
    two modules can never alias the buffers even though they run on different
    host threads. Keying by stream rather than by thread also keeps a single
    scratch pair alive per device, which is what bounds the allocator cache.
    """

    key = (torch.device(device), K, stream, batch)
    with _workspace_registry_lock:
        buffers = _workspace_buffers.get(key)
        if buffers is None:
            buffers = _allocate_temp_buffers(key[0], K, batch)
            _workspace_buffers[key] = buffers
        return buffers


def _r4nx_native_encoder(tiles):
    """Return the native R4NX tile encoder for *tiles*, or ``None``.

    ``None`` means the torch reference must encode: the tiles are not on a
    CUDA/ROCm device, or the ExLlamaV3 extension (or this op, in a stale
    prebuilt build) is unavailable.
    """

    if not tiles.is_cuda:
        return None
    from ....ext import _runtime_op

    try:
        return _runtime_op("quantize_tiles_r4nx")
    except (AttributeError, ImportError, RuntimeError):
        return None


def _quantize_tiles_with_workspace(
    tiles, output, indices, K, mcg, mul1, *, q4nx=False, r4nx=False, scale_search=False
):
    """Quantize every tile, splitting the launch to fit the scratch buffer.

    Tiles are independent (each carries its own trellis and writes all 256 of
    its entries), so processing them in batches is exactly equivalent to one
    launch over the whole set.
    """

    validate_trellis_k(K, mcg, mul1, q4nx=q4nx, r4nx=r4nx)
    if r4nx:
        # The scale search only ranks candidates, so it narrows the beam to 32
        # prefixes at 2.5/3.0 bpw; the final encoding always uses the default
        # (128, and exhaustive at 3.5/4.0 bpw where the state space is small).
        step_bits = int(4 * K)
        encoder = _r4nx_native_encoder(tiles)
        if encoder is not None:
            # The native kernel (CUDA and ROCm) is the same Viterbi as the
            # torch reference and writes the 256-wide index rows itself.
            limit = _R4NX_NARROW_TILE_BATCH if scale_search or K >= 3.5 else _R4NX_WIDE_TILE_BATCH
            batch = _tile_batch_size(limit)
            for start in range(0, tiles.shape[0], batch):
                stop = start + batch
                encoder(tiles[start:stop], output[start:stop], indices[start:stop], step_bits, scale_search)
            return
        # Hosts without the extension (or CPU tiles) keep the portable torch
        # Viterbi, which is the oracle the kernel is tested against.
        beam = 32 if scale_search else None
        values, suffixes = encode_r4nx_states(tiles, step_bits, beam=beam)
        output.copy_(values)
        # The tile index buffer is 256 wide for the native encoders, which
        # store the 64 step fields in its first quarter and zero the rest.
        indices.zero_()
        indices.reshape(-1, 4, 64)[:, 0, :].copy_(suffixes.to(torch.int16))
        return
    if q4nx:
        if not tiles.is_cuda or torch.version.hip is not None:
            raise ValueError("EXL3 q4nx quantization requires NVIDIA CUDA.")
        # Each tile stores 64 steps of int32 history. Bound the launch at
        # 16 MiB with 128 states or 4 MiB with 16 states (search and W3.5).
        limit = _Q4NX_NARROW_TILE_BATCH if scale_search or K == 3.5 else _Q4NX_WIDE_TILE_BATCH
        batch = _tile_batch_size(limit)
        step_bits = int(4 * K)
        for start in range(0, tiles.shape[0], batch):
            stop = start + batch
            ext.quantize_tiles_q4nx(tiles[start:stop], output[start:stop], indices[start:stop], step_bits, scale_search)
        return

    batch = _tile_batch_size()
    depth = int(K)
    stream = torch.cuda.current_stream(tiles.device)
    if K != depth:
        # Match the upstream cap for the larger fractional Viterbi histories.
        # The native fractional op schedules tiles in waves of this size.
        temp_costs, temp_edges = _stream_temp_buffers(tiles.device, depth, stream, min(batch, 128))
        ext.quantize_tiles_frac(tiles, output, indices, temp_costs, temp_edges, depth, HALF_RATE_MASK)
        return
    temp_costs, temp_edges = _stream_temp_buffers(tiles.device, depth, stream, batch)
    rows = tiles.shape[0]
    if rows <= batch:
        ext.quantize_tiles(tiles, output, indices, temp_costs, temp_edges, depth, mcg, mul1)
        return
    for start in range(0, rows, batch):
        stop = min(start + batch, rows)
        ext.quantize_tiles(tiles[start:stop], output[start:stop], indices[start:stop],
                           temp_costs, temp_edges, depth, mcg, mul1)


def quantize_tiles(tiles, quant_args: dict):
    tiles = tiles.contiguous()
    assert tiles.shape[1] == 256
    assert tiles.dtype == torch.float

    K = quant_args["K"]
    mcg = "mcg" in quant_args
    mul1 = "mul1" in quant_args
    # ``quantize_tiles_kernel`` writes every one of the 256 entries of each
    # output tile (the final backward pass walks all 256 positions with
    # ``write = true``), so zero-filling the buffers first only costs a
    # separate memset launch per tile set -- one per 16-row block, i.e. up to
    # a few hundred extra launches per weight matrix.
    quantized_tiles = torch.empty_like(tiles)
    quantized_idx = torch.empty_like(tiles, dtype = torch.short)
    _quantize_tiles_with_workspace(
        tiles, quantized_tiles, quantized_idx, K, mcg, mul1,
        q4nx="q4nx" in quant_args,
        r4nx="r4nx" in quant_args,
        scale_search=quant_args.get("q4nx_scale_search", False) or quant_args.get("r4nx_scale_search", False),
    )
    return quantized_tiles, quantized_idx


_quant_streams = {}
_quant_streams_lock = threading.Lock()


def get_quant_stream(device):
    """Return the process-wide quantization stream for *device*.

    The EXL3 body runs on this stream instead of the caller's stream so its
    chain of tile launches is ordered against the caller without leaving a wait
    event on a device-shared stream that would convoy other workers.

    One stream per device, not per worker thread. The caching allocator pools
    every block it hands out per stream, and a block freed on worker A's stream
    is never handed to an allocation on worker B's stream. The tile scratch is
    keyed by stream as well, so a stream per worker multiplied both the scratch
    (512 MiB at K=4) and the stranded allocator cache by the worker count while
    the device lock serialized those kernels anyway (issue #4586).

    Sharing the stream is safe: the device orders work enqueued to one stream
    from several host threads, and every launch that reads the stream's tile
    scratch runs on that stream, so two callers cannot observe each other's
    scratch.
    """

    device = torch.device(device)
    stream = _quant_streams.get(device)
    if stream is not None:
        return stream
    with _quant_streams_lock:
        stream = _quant_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device = device)
            _quant_streams[device] = stream
        return stream


_pinned_tls = threading.local()


def get_pinned(num_tiles: int):
    """Return this thread's pinned host staging buffers for multi-GPU tile splits.

    Projection workers run concurrently (including under ``PYTHON_GIL=0``). A
    process-global buffer let one worker reallocate or overwrite another
    worker's in-flight DMA staging, so each thread owns its own buffers.
    """
    pinned_tiles = getattr(_pinned_tls, "tiles", None)
    pinned_q_tiles = getattr(_pinned_tls, "q_tiles", None)
    pinned_q_idx = getattr(_pinned_tls, "q_idx", None)
    if pinned_tiles is None or pinned_tiles.shape[0] < num_tiles:
        pinned_tiles = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.float, pin_memory = True)
        pinned_q_tiles = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.float, pin_memory = True)
        pinned_q_idx = torch.empty((num_tiles, 256), device = "cpu", dtype = torch.int16, pin_memory = True)
        _pinned_tls.tiles = pinned_tiles
        _pinned_tls.q_tiles = pinned_q_tiles
        _pinned_tls.q_idx = pinned_q_idx
    return pinned_tiles[:num_tiles, :], pinned_q_tiles[:num_tiles, :], pinned_q_idx[:num_tiles, :]


def quantize_tiles_multigpu(tiles, quant_args: dict):
    devices = quant_args["devices"]
    if len(devices) == 1:
        return quantize_tiles(tiles, quant_args)

    # Get pinned buffers
    pin_tiles, pin_q_tiles, pin_q_idx = get_pinned(tiles.shape[0])

    # Copy input tiles to pinned memory. Input is always on the first device in the split
    copy_input_event = torch.cuda.Event(blocking = False)
    main_stream = get_quant_stream(devices[0])
    with torch.cuda.stream(main_stream):
        tiles = tiles.contiguous()
        pin_tiles.copy_(tiles, non_blocking = True)
        copy_input_event.record(main_stream)

    # Create split slices for input tiles, output tiles and output indices
    ratios = quant_args.get("device_ratios")
    if ratios:
        s = sum(ratios)
        split_sizes = [tiles.shape[0] * r / s for r in ratios]
        split_sizes = [round(s / 16) * 16 for s in split_sizes]
        split_sizes[-1] += tiles.shape[0] - sum(split_sizes)
    else:
        split_sizes = [tiles.shape[0] // len(devices)] * len(devices)
        split_sizes[-1] += tiles.shape[0] - sum(split_sizes)

    # Account for negative splits (edge case if too many GPUs and/or tensor too small)
    for i in range(len(split_sizes) - 2, -1, -1):
        if split_sizes[i + 1] < 0:
            split_sizes[i] += split_sizes[i + 1]
            split_sizes[i + 1] = 0

    pin_split_tiles = torch.split(pin_tiles, split_sizes)
    pin_split_q_tiles = torch.split(pin_q_tiles, split_sizes)
    pin_split_q_idx = torch.split(pin_q_idx, split_sizes)

    slice_done_events = []
    for i, device in enumerate(devices):

        stream = get_quant_stream(device)
        with torch.cuda.device(device), torch.cuda.stream(stream):

            # Wait for input in host memory
            if i > 0:
                stream.wait_event(copy_input_event)

            if split_sizes[i] > 0:

                # Asynchronously copy the slice from the pinned buffer to device memory
                dev_tiles = pin_split_tiles[i].to(device, non_blocking = True)

                # Preallocate output tensors on the device.
                dev_q_tiles = torch.empty_like(dev_tiles, device = device)
                dev_q_idx = torch.empty_like(dev_tiles, dtype = torch.short, device = device)

                # Work buffers
                K = quant_args["K"]
                mcg = "mcg" in quant_args
                mul1 = "mul1" in quant_args
                _quantize_tiles_with_workspace(
                    dev_tiles, dev_q_tiles, dev_q_idx, K, mcg, mul1,
                    q4nx="q4nx" in quant_args,
                    r4nx="r4nx" in quant_args,
                    scale_search=(
                        quant_args.get("q4nx_scale_search", False)
                        or quant_args.get("r4nx_scale_search", False)
                    ),
                )

                # Async copy back to pinned memory
                pin_split_q_tiles[i].copy_(dev_q_tiles, non_blocking = True)
                pin_split_q_idx[i].copy_(dev_q_idx, non_blocking = True)

            # Finished slice
            evt = torch.cuda.Event(blocking = False)
            slice_done_events.append(evt)
            evt.record(stream)

    # Copy pinned buffers to original device
    with torch.cuda.stream(main_stream):
        for evt in slice_done_events:
            main_stream.wait_event(evt)
        q_tiles = torch.empty_like(tiles, device = devices[0])
        q_idx = torch.empty_like(tiles, dtype = torch.short, device = devices[0])
        q_tiles.copy_(pin_q_tiles, non_blocking = True)
        q_idx.copy_(pin_q_idx, non_blocking = True)

    return q_tiles, q_idx


def quantize_tiles_multigpu_sync(tiles, quant_args: dict):
    devices = quant_args["devices"]
    if len(devices) == 1:
        return quantize_tiles(tiles, quant_args)

    tiles = tiles.contiguous()

    split_sizes = [tiles.shape[0] // len(devices)] * len(devices)
    split_sizes[-1] += tiles.shape[0] - sum(split_sizes)
    split_tiles = torch.split(tiles, split_sizes)
    tiles_per_device = [chunk.to(device) for chunk, device in zip(split_tiles, devices)]
    torch.cuda.synchronize()

    q_tiles_per_device = []
    q_idx_per_device = []
    for dev_tiles, device in zip(tiles_per_device, devices):
        with torch.cuda.stream(get_quant_stream(device)):
            dev_q_tiles, dev_q_idx = quantize_tiles(dev_tiles, quant_args)
            q_tiles_per_device.append(dev_q_tiles)
            q_idx_per_device.append(dev_q_idx)

    for device in devices:
        torch.cuda.synchronize(device)

    q_tiles_per_device = [x.to(devices[0]) for x in q_tiles_per_device]
    q_idx_per_device = [x.to(devices[0]) for x in q_idx_per_device]
    quantized_tiles = torch.cat(q_tiles_per_device, dim = 0)
    quantized_idx = torch.cat(q_idx_per_device, dim = 0)
    return quantized_tiles, quantized_idx


def preapply_had_l(x: torch.Tensor, had_dim):
    k, n = x.shape
    x_dtype = x.dtype
    x = x.to(torch.float)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    x = (had @ x.view(-1, had_dim, n)).view(k, n)
    x = x.to(x_dtype)
    return x


def preapply_had_r(x: torch.Tensor, had_dim):
    k, n = x.shape
    x_dtype = x.dtype
    x = x.to(torch.float)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    x = (x.view(k, -1, had_dim) @ had).view(k, n)
    x = x.to(x_dtype)
    return x


def blockwise_preapply_had_l_(x: torch.Tensor, had_dim):
    k, n = x.shape
    assert k % had_dim == 0
    assert x.dtype in (torch.float32, torch.float64)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    num_blocks = k // had_dim
    for i in range(num_blocks):
        start = i * had_dim
        end = start + had_dim
        block = x[start:end, :]  # shape (had_dim, n)
        block_transformed = had @ block.view(had_dim, n)
        x[start:end, :] = block_transformed


def blockwise_preapply_had_r_(x: torch.Tensor, had_dim):
    k, n = x.shape
    assert n % had_dim == 0
    assert x.dtype in (torch.float32, torch.float64)
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1 / math.sqrt(had_dim))
    num_blocks = n // had_dim
    for i in range(num_blocks):
        start = i * had_dim
        end = start + had_dim
        block = x[:, start:end]  # shape (k, had_dim)
        block_transformed = block @ had
        x[:, start:end] = block_transformed


def block_ldl(H: torch.Tensor, b: int, verbose: bool):

    n, _ = H.shape
    assert (n % b == 0)
    m = n // b

    # Cholesky factorization: H = L @ L.T
    # Try on GPU first
    try:
        retry_cpu = False
        L = torch.linalg.cholesky(H)
        # H is not needed after this, move to CPU. Then overwrite H's GPU storage with L, since we can't otherwise
        # free up that VRAM as the tensor is referenced by the parent frame
        H_cpu = to_cpu(H)
        H.copy_(L)  # VRAM copy, tiny overhead
        L = H
        H = H_cpu

    # Fall back on CPU factorization
    except Exception as e:
        # Reuse GPTQ's allocation classifier so cuSOLVER/hipSOLVER
        # ``*SOLVER_STATUS_ALLOC_FAILED`` errors (a failed workspace/handle
        # allocation, not an "out of memory" phrase) also retry on CPU instead
        # of aborting the run (issue #4400).
        from .....quantization.gptq import _is_memory_allocation_failure

        if _is_memory_allocation_failure(e):
            retry_cpu = True
        else:
            raise e
    if retry_cpu:
        print(f" !! Out of memory on {str(H.device)}, trying CPU fallback")
        free_mem()
        H_cpu = to_cpu(H)
        L_cpu = torch.linalg.cholesky(H_cpu)
        # This is ugly, but overwrite H in VRAM to avoid allocating a new tensor, then replace reference with CPU copy
        H.copy_(L_cpu)
        del L_cpu
        L = H
        H = H_cpu

    # Get blocks along diagonal of L: DL.shape = (m, b, b)
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1 = 0, dim2 = 2).permute(2, 0, 1)

    # Compute D as D[i] = DL[i] @ DL[i].T for each diagonal block i (don't actually end up needing this)
    # D = DL @ DL.transpose(1, 2)

    # Invert each diagonal block
    try:
        DL = torch.linalg.inv(DL)
    except Exception as e:
        from .....quantization.gptq import _is_memory_allocation_failure

        if not _is_memory_allocation_failure(e):
            raise
        # The diagonal blocks are tiny; a solver handle allocation failure
        # here should not abort the run either.
        DL = torch.linalg.inv(to_cpu(DL)).to(device=DL.device)

    # Multiply each block's column with its inverse
    L = L.view(n, m, b)
    for i in range(m):
        L[:, i, :] = L[:, i, :] @ DL[i, :, :]  # TODO: Could maybe be L[m * b:, i, :]?
    L = L.reshape(n, n).contiguous()

    # Insert block identity matrices along the diagonal.
    # TODO: Figure out if this is necessary. Diagonal blocks should already be identities after previous step
    L_block = L.view(m, b, m, b).permute(0, 2, 1,3)
    dr = torch.arange(m)
    L_block[dr, dr] = torch.stack([torch.eye(b, device = L.device, dtype = H.dtype)] * m)

    return L, H  # , D.to(DL.device)


def ldlq(
    weight: torch.Tensor,
    L: torch.Tensor,
    quant_args: dict,
    pb: ProgressBar | None = None
):
    """
    :param weight:
        Input weights, shape (k, n). If device is "cpu", result is collected on CPU as well, saving a bunch of
        VRAM but adding a little PCIe overhead and many sync points

    :param L:
        LDL decomposition of regularized H

    :param quant_args:
        dict:
         - K: bitrate
         - buf_size_k: buffer size for LDLQ, along k

    :param pb:
        Optional ProgressPar to update, k // 16 steps

    :return:
        tuple:
         - quantized weight, shape (k, n)
         - indices (unpacked), shape (k // 16, n // 16, 256), uint16_t
    """

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    # Hand the caller's stream ordering over to the device's quant stream
    # instead of draining the whole device: other modules are ordered against
    # this stream, and a device sync would convoy them.
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream:
        # ``weight`` and ``L`` were allocated on the caller's stream; keep their
        # blocks out of that stream's free pool until this stream's work drains.
        if weight.is_cuda and weight.device == torch.device(devices[0]):
            weight.record_stream(main_stream)
        if L.is_cuda and L.device == torch.device(devices[0]):
            L.record_stream(main_stream)
    with torch.cuda.stream(main_stream):

        devices = quant_args["devices"]
        device = L.device
        assert device == torch.device(devices[0])

        buffer_device = weight.device
        size_k, size_n = weight.shape  # Row-major
        assert size_k % 16 == 0
        assert size_n % 128 == 0
        tiles_k = size_k // 16
        tiles_n = size_n // 16

        buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
        assert buf_size_k % 16 == 0
        assert size_n % buf_size_k == 0

        p_row = 0

        # Work buffers. ``prod_cache`` is accumulated into with ``beta = 1.0``
        # from a zero starting point, so it has to be zero-filled. ``weight_q``
        # and ``encoded`` are write-only scratch: the span loop covers every row
        # exactly once and the inner loop covers every row block of the span, so
        # every element is written before the only reads (``b_weight_q[bj:]``,
        # which looks at rows already quantized in this span) or before the
        # values leave the function.
        prod_cache = torch.zeros((size_k, size_n), dtype = torch.float, device = device)
        weight_q = torch.empty((size_k, size_n), dtype = torch.float, device = buffer_device)
        encoded = torch.empty((tiles_k, tiles_n, 256), dtype = torch.short, device = buffer_device)

        for j in range(size_k, 0, -buf_size_k):
            i = j - buf_size_k

            # Current span is rows i:j
            b_weight = weight[i:j].to(device)
            b_weight_q = weight_q[i:j] if device == buffer_device else \
                torch.empty_like(weight_q[i:j], device = device)
            b_encoded = encoded[i // 16 : j // 16] if device == buffer_device else \
                torch.empty_like(encoded[i // 16 : j // 16], device = device)
            b_prod_cache = prod_cache[i:j]
            b_L = L[i:j]

            # Iterate over rows of blocks in current span
            for bj in range(buf_size_k, 0, -16):
                bi = bj - 16

                # Error so far for the current span
                bb_err = b_weight[bj:] - b_weight_q[bj:]

                # Corresponding slice of LDL decomposition of H
                bb_L = b_L[bj:, i + bi:i + bj]

                # Input tiles for quantization
                compensation_term = b_prod_cache[bi:bj]
                compensation_term.addmm_(bb_L.T, bb_err,  alpha = 1.0, beta = 1.0)
                rows = b_weight[bi:bj] + compensation_term

                # Pre-permute to tensor core layout
                tiles = tile_core_permute(rows, tiles_n)

                # Quantize
                quant_w, quant_i = quantize_tiles_multigpu(tiles, quant_args)

                # Undo permutation on reconstructed tiles, but keep indices in tensor core layout
                quant_w = tile_core_permute_i(quant_w, tiles_n, size_n)

                # Store result
                b_weight_q[bi:bj] = quant_w
                b_encoded[bi // 16 : bj // 16] = quant_i.unsqueeze(0)

                # Update progress
                if pb:
                    p_row += 1
                    pb.update(p_row)

            # Collect output
            if device != buffer_device:
                weight_q[i:j] = safe_move_to(b_weight_q, buffer_device)
                encoded[i // 16 : j // 16] = safe_move_to(b_encoded, buffer_device)

            # Cache error term for the rest of the matrix
            b_err = b_weight - b_weight_q
            prod_cache.addmm_(b_L.T, b_err, alpha = 1.0, beta = 1.0)

    outer_stream.wait_stream(main_stream)
    return weight_q, encoded


def fallback_quant(
    weight: torch.Tensor,
    q_device: torch.Tensor,
    quant_args: dict,
    pb: ProgressBar | None = None
):
    """
    Perform the same quantization as ldlq() but without an LDL decomposition

    :param weight:
        Input weights, shape (k, n). If device is "cpu", result is collected on CPU as well, saving a bunch of
        VRAM but adding a little PCIe overhead and many sync points

    :param q_device:
        Target device

    :param quant_args:
        dict:
         - K: bitrate
         - buf_size_k: buffer size for faux-LDLQ, along k

    :param pb:
        Optional ProgressPar to update, k // 16 steps

    :return:
        tuple:
         - quantized weight, shape (k, n)
         - indices (unpacked), shape (k // 16, n // 16, 256), uint16_t
    """

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream and weight.is_cuda and weight.device == torch.device(devices[0]):
        weight.record_stream(main_stream)
    with torch.cuda.stream(main_stream):

        devices = quant_args["devices"]
        device = weight.device
        assert device == torch.device(devices[0])

        buffer_device = weight.device
        size_k, size_n = weight.shape  # Row-major
        assert size_k % 16 == 0
        assert size_n % 128 == 0
        tiles_k = size_k // 16
        tiles_n = size_n // 16

        buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
        assert buf_size_k % 16 == 0
        assert size_n % buf_size_k == 0

        p_row = 0

        # Work buffers
        weight_q = torch.zeros((size_k, size_n), dtype = torch.float, device = buffer_device)
        encoded = torch.zeros((tiles_k, tiles_n, 256), dtype = torch.short, device = buffer_device)

        for j in range(size_k, 0, -buf_size_k):
            i = j - buf_size_k

            # Current span is rows i:j
            b_weight = weight[i:j].to(device)
            b_weight_q = weight_q[i:j] if device == buffer_device else \
                torch.zeros_like(weight_q[i:j], device = device)
            b_encoded = encoded[i // 16 : j // 16] if device == buffer_device else \
                torch.zeros_like(encoded[i // 16 : j // 16], device = device)

            # Iterate over rows of blocks in current span
            for bj in range(buf_size_k, 0, -16):
                bi = bj - 16

                # Input tiles for quantization
                rows = b_weight[bi:bj]

                # Pre-permute to tensor core layout
                tiles = tile_core_permute(rows, tiles_n)

                # Quantize
                quant_w, quant_i = quantize_tiles_multigpu(tiles, quant_args)

                # Undo permutation on reconstructed tiles, but keep indices in tensor core layout
                quant_w = tile_core_permute_i(quant_w, tiles_n, size_n)

                # Store result
                b_weight_q[bi:bj] = quant_w
                b_encoded[bi // 16 : bj // 16] = quant_i.unsqueeze(0)

                # Update progress
                if pb:
                    p_row += 1
                    pb.update(p_row)

            # Collect output
            if device != buffer_device:
                weight_q[i:j] = safe_move_to(b_weight_q, buffer_device)
                encoded[i // 16 : j // 16] = safe_move_to(b_encoded, buffer_device)

    outer_stream.wait_stream(main_stream)
    return weight_q, encoded


finalize_capture_H_mutex = threading.Lock()


@torch.no_grad()
def restore_hessian_symmetry_(
    H: torch.Tensor,
    quant_args: dict,
    tile: int = EXL3_HESSIAN_SYMMETRY_TILE,
) -> None:
    """Restore symmetry lost to independent finite-precision Hadamard GEMMs.

    The average ``(H + H.T) * 0.5`` is applied tile by tile so the fp64 working
    copy never gains more than one tile pair of temporaries. Elementwise add
    and subtract are commutative and exact per element, so both the resulting
    ``H`` and ``correction_max_abs`` are bitwise identical to the untiled form.
    """

    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("EXL3 Hessian symmetry restoration requires a square matrix")
    if H.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            "EXL3 Hessian symmetry restoration requires FP32 or FP64 input"
        )
    if isinstance(tile, bool) or not isinstance(tile, int) or tile <= 0:
        raise ValueError("EXL3 Hessian symmetry tile must be a positive integer")

    size = H.shape[0]
    correction = H.new_zeros(())
    for row in range(0, size, tile):
        row_end = min(row + tile, size)
        for col in range(row, size, tile):
            col_end = min(col + tile, size)
            block = H[row:row_end, col:col_end]
            transpose_block = H[col:col_end, row:row_end]
            mean = (block + transpose_block.transpose(0, 1)) * 0.5
            correction = torch.maximum(correction, (block - mean).abs().max())
            if row != col:
                correction = torch.maximum(
                    correction,
                    (transpose_block - mean.transpose(0, 1)).abs().max(),
                )
            block.copy_(mean)
            if row != col:
                transpose_block.copy_(mean.transpose(0, 1))
    correction_max_abs = float(correction.item())
    quant_args["hessian_symmetry_restoration"] = (
        "mean-with-transpose-fp64"
        if H.dtype == torch.float64
        else "mean-with-transpose-fp32"
    )
    quant_args["hessian_symmetry_correction_max_abs"] = correction_max_abs


@torch.no_grad()
def regularize_and_transform_hessian_(
    H: torch.Tensor,
    *,
    su: torch.Tensor,
    diag_mean: torch.Tensor,
    quant_args: dict,
) -> None:
    """Apply EXL3's regularized signed-Hadamard congruence in FP64.

    The diagonal regularizer makes the captured covariance positive-definite
    before the congruence. Applying the independent left/right block-Hadamard
    GEMMs in FP32 can consume that positive margin for highly correlated expert
    activations, even after the represented matrix is made exactly symmetric.
    FP64 preserves the intended mathematical operation without increasing
    ``sigma_reg`` or introducing data-dependent damping.
    """

    if (
        H.ndim != 2
        or H.shape[0] != H.shape[1]
        or H.dtype != torch.float32
        or not isinstance(su, torch.Tensor)
        or su.shape != (H.shape[0], 1)
        or su.device != H.device
        or not isinstance(diag_mean, torch.Tensor)
        or diag_mean.numel() != 1
        or diag_mean.device != H.device
    ):
        raise ValueError("EXL3 FP64 Hessian congruence received invalid input")

    sigma_reg = quant_args.get("sigma_reg", 0.025)
    if (
        isinstance(sigma_reg, bool)
        or not isinstance(sigma_reg, (int, float))
        or not math.isfinite(float(sigma_reg))
        or float(sigma_reg) < 0.0
    ):
        raise ValueError(
            "EXL3 Hessian regularization sigma must be finite and non-negative"
        )

    regularization = float(sigma_reg) * float(diag_mean.item())
    transformed = H.to(dtype=torch.float64)
    # ``diagonal()`` is a view, so this avoids the index tensors and the
    # gather/scatter pair that advanced indexing performs.
    transformed.diagonal().add_(regularization)
    su_fp64 = su.to(dtype=torch.float64)
    transformed *= su_fp64.transpose(0, 1)
    blockwise_preapply_had_r_(transformed, had_k)
    transformed *= su_fp64
    blockwise_preapply_had_l_(transformed, had_k)
    restore_hessian_symmetry_(transformed, quant_args)
    if quant_args["hessian_symmetry_restoration"] != EXL3_HESSIAN_SYMMETRY_CONTRACT:
        raise RuntimeError("EXL3 FP64 Hessian symmetry contract was not recorded")
    H.copy_(transformed)

    quant_args["hessian_numerical_contract"] = EXL3_HESSIAN_NUMERICAL_CONTRACT
    quant_args["hessian_transform_compute_dtype"] = "torch.float64"
    quant_args["hessian_storage_dtype"] = "torch.float32"
    quant_args["hessian_regularization_placement"] = "before-fp64-congruence"
    quant_args["hessian_regularization_diagonal_addend"] = regularization


def _random_signs(size, *, device, seed=None, stream=0):
    """Generate independent task-local signs without changing global RNG state.

    The calibrated CUDA quantizer retains its established projection-local
    generator sequence; this helper provides the independent streams used by
    the upstream backends.
    """
    generator = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("EXL3 quantizer seed must be an integer")
        generator = torch.Generator(device=device).manual_seed(seed + stream)
    return (torch.randn(size, device=device, generator=generator).sign() + 1e-5).sign().float()


def finalize_capture_H(
    H_data: dict,
    quant_args: dict,
    verbose: bool,
    generator: torch.Generator | None = None,
):
    with finalize_capture_H_mutex:

        # Unswap H
        if "H_swap_device" in H_data:
            H_data["H"] = H_data["H"].to(H_data["H_swap_device"])
            del H_data["H_swap_device"]

        H = H_data["H"]
        if H_data["finalized"]:
            return H_data["q_fallback"], H, H_data["L"], H_data["su"], H_data["diag"]

        # Mean of samples summed up during forward pass
        # Switch to uncalibrated fallback if no input activations or diagonal is too small (few activations)
        count = H_data["count"]
        if count == 0:
            q_fallback = True
            diag_mean = torch.diag(H).mean()
        else:
            H /= count
            diag_mean = torch.diag(H).mean()
            q_fallback = diag_mean.item() < 1e-20

        # Preserve the original-channel diagonal used by the weight
        # regularizer. The same sigma term is applied to the Hessian in FP64
        # immediately before the signed-Hadamard congruence below.
        regularization = quant_args.get("sigma_reg", 0.025) * diag_mean
        diag = H.diagonal().clone() + regularization

        if verbose:
            print(f"     - H min/max: {H.min().item():.6f}   {H.max().item():.6f}")
            print(f"     - H mean/std: {H.mean().item():.6f}   {H.std().item():.6f}")
            print(f"     - H diag min/max: {diag.min():.6f}   {diag.max():.6f} ")

        # Random sign flips for input channel, fixed for the first linear layer to quantize with this H
        k = H.shape[0]
        su = (
            (torch.randn(k, device=H.device, generator=generator).sign() + 1e-5)
            .sign()
            .to(torch.float)
            .unsqueeze(1)
        )
        H_data["su"] = su

        # Input signed-Hadamard congruence. FP64 preserves the positive margin
        # supplied by sigma_reg for cold/highly-correlated experts; exact
        # symmetry is restored before the result is stored back in FP32.
        regularize_and_transform_hessian_(
            H,
            su=su,
            diag_mean=diag_mean,
            quant_args=quant_args,
        )

        # Get block LDL decomposition of H, zero diagonal
        if q_fallback:
            L = None
        else:
            L, H = block_ldl(H, 16, verbose)
            L.diagonal().zero_()

        H_data["L"] = L

        # H is no longer needed except to compute proxy error so move to CPU
        H = to_cpu(H)
        H_data["H"] = H

        H_data["finalized"] = True
        H_data["diag"] = diag
        H_data["q_fallback"] = q_fallback
        return q_fallback, H, L, su, diag


def pack_trellis(encoded: torch.Tensor, quant_args: dict) -> torch.Tensor:
    K = quant_args["K"]
    q4nx = "q4nx" in quant_args
    r4nx = "r4nx" in quant_args
    validate_trellis_k(K, "mcg" in quant_args, "mul1" in quant_args, q4nx=q4nx, r4nx=r4nx)
    shape = encoded.shape
    assert len(shape) == 3 and shape[2] == 256
    assert encoded.dtype == torch.int16
    packed_shape = (shape[0], shape[1], int(16 * K))
    # ``pack_trellis_kernel`` writes the whole tile: thread ``t < packed_size / 2``
    # stores one ``uint32`` each, which covers all ``packed_size`` entries, so the
    # zero fill only costs a memset of the packed tensor.
    packed = torch.empty(packed_shape, dtype = torch.int16, device = encoded.device)
    encoded = encoded.contiguous()
    if r4nx:
        kv = int(4 * K)
        ext.pack_trellis_r4nx(
            packed.reshape(-1, 4 * kv),
            encoded.reshape(-1, 4, 64)[:, 0, :].contiguous(),
            kv,
        )
    elif q4nx:
        ext.pack_trellis_q4nx(packed, encoded, int(4 * K))
    elif K == int(K):
        ext.pack_trellis(packed, encoded, int(K))
    else:
        ext.pack_trellis_frac(packed, encoded, int(K), HALF_RATE_MASK)
    return packed


def reconstruct_q4nx_inner(packed: torch.Tensor) -> torch.Tensor:
    """Materialize the normalized, rotated weights for EXL3 replay."""
    tiles_k, tiles_n, _ = packed.shape
    values = decode_q4nx_states(unpack_q4nx_states(packed))
    tiles = values[..., tensor_core_perm_i(packed.device)]
    return tiles.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(tiles_k * 16, tiles_n * 16)


def reconstruct_r4nx_inner(packed: torch.Tensor) -> torch.Tensor:
    """Materialize the R4NX decode with the same tile layout as Q4NX."""
    tiles_k, tiles_n, _ = packed.shape
    # decode_r4nx_states keeps the four levels as a trailing dimension; flatten
    # them so the 256-entry tile permutation indexes one weight per tile slot,
    # exactly like decode_q4nx_states (which already flattens).
    values = decode_r4nx_states(unpack_r4nx_states(packed)).flatten(-2)
    tiles = values[..., tensor_core_perm_i(packed.device)]
    return tiles.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(tiles_k * 16, tiles_n * 16)


def reconstruct_exl3_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct the exact runtime EXL3 weight represented by packed tensors."""

    required = {"trellis", "suh", "svh"}
    if not required.issubset(tensors):
        raise ValueError("EXL3 reconstruction is missing trellis/suh/svh tensors")
    trellis = tensors["trellis"]
    suh = tensors["suh"]
    svh = tensors["svh"]
    if (
        trellis.ndim != 3
        or trellis.dtype != torch.int16
        or suh.ndim != 1
        or svh.ndim != 1
        or suh.numel() != trellis.shape[0] * 16
        or svh.numel() != trellis.shape[1] * 16
    ):
        raise ValueError("EXL3 reconstruction received inconsistent tensor geometry")
    q4nx = "q4nx" in tensors
    r4nx = "r4nx" in tensors
    K = trellis_rate(
        trellis.shape[-1], "mcg" in tensors, "mul1" in tensors, q4nx=q4nx, r4nx=r4nx
    )

    target = torch.device(device)
    packed = trellis.to(device=target, non_blocking=True).contiguous()
    if r4nx:
        reconstructed = reconstruct_r4nx_inner(packed)
    elif q4nx:
        reconstructed = reconstruct_q4nx_inner(packed)
    else:
        reconstructed = torch.empty((suh.numel(), svh.numel()), dtype=torch.float16, device=target)
        ext.reconstruct(reconstructed, packed, K, "mcg" in tensors, "mul1" in tensors)
    reconstructed = preapply_had_l(reconstructed, had_k)
    reconstructed *= suh.to(device=target, dtype=reconstructed.dtype).unsqueeze(1)
    reconstructed = preapply_had_r(reconstructed, had_n)
    reconstructed *= svh.to(device=target, dtype=reconstructed.dtype).unsqueeze(0)
    return reconstructed.to(dtype=dtype)


def pack_signs(signs: torch.Tensor, quant_args: dict) -> torch.Tensor:
    signs = signs.half().flatten().contiguous()
    assert signs.shape[0] % 16 == 0
    packed = torch.zeros(signs.shape[0] // 16, dtype = torch.int16, device = signs.device)
    ext.pack_signs(packed, signs)
    return packed


def _sample_gss_tiles(weight_r: torch.Tensor, width: int = 3) -> torch.Tensor:
    """Gather the wrapped-diagonal 16x16 tile sample used by the global scale search.

    This mirrors the original per-tile ``clone().view(256)[perm]`` loop exactly
    (bit-identical ordering and values) but builds the tile set with a handful of
    vectorized gathers instead of a Python double loop launching one small kernel
    per tile. On large projection shapes this removes hundreds of tiny launches
    per layer, which dominates the global-scale search on otherwise fast devices.
    """
    rows = weight_r.shape[0]
    cols = weight_r.shape[1]
    tiles_k = rows // 16
    tiles_n = cols // 16
    count = max(tiles_k, tiles_n)

    index = torch.arange(count, device = weight_r.device)
    k_base = (index % tiles_k) * 16
    w_offsets = torch.arange(width, device = weight_r.device).unsqueeze(0) + index.unsqueeze(1)
    n_base = (w_offsets % tiles_n) * 16

    row_offsets = torch.arange(16, device = weight_r.device)
    col_offsets = torch.arange(16, device = weight_r.device)
    flat = (
        (k_base[:, None, None, None] + row_offsets[None, None, :, None]) * cols
        + (n_base[:, :, None, None] + col_offsets[None, None, None, :])
    )
    flat = flat.reshape(count, width, 256)
    flat = flat[..., tensor_core_perm(weight_r.device)]
    return weight_r.reshape(-1)[flat].reshape(count * width, 256)


def g_scale_gss(
    weight_r: torch.Tensor,
    verbose: bool,
    quant_args: dict,
    width: int = 3,
    pb: ProgressBar = None
):
    # Select a sample of tiles along a wrapped diagonal (sampling from every row and column of tiles, hopefully
    # representative) and search for the global scale within given range that minimizes the direct quantization
    # error
    tiles = _sample_gss_tiles(weight_r, width)
    if "q4nx" in quant_args:
        # Scale search only ranks candidates. Use a narrower beam and leave the
        # caller's final-encoding settings intact.
        quant_args = {**quant_args, "q4nx_scale_search": True}
    if "r4nx" in quant_args:
        quant_args = {**quant_args, "r4nx_scale_search": True}

    devices = quant_args["devices"]
    main_stream = get_quant_stream(devices[0])
    outer_stream = torch.cuda.current_stream(devices[0])
    main_stream.wait_stream(outer_stream)
    if main_stream != outer_stream and tiles.is_cuda and tiles.device == torch.device(devices[0]):
        tiles.record_stream(main_stream)
    # TODO: Figure out why Torch always initializes cuda:0 when exiting this CM, even when it's not used
    with torch.cuda.stream(main_stream):

        def test_scale(scale: float):
            quant_w, quant_i = quantize_tiles_multigpu(tiles * scale, quant_args)
            mse = ((quant_w / scale - tiles) ** 2).mean()
            return mse

        # Assume quantization error is a unimodal function of scale, golden section search to find minimum
        phi = (1 + math.sqrt(5)) / 2
        resphi = 2 - phi

        a, b = 0.1, 1.9
        tol = 0.01
        delta1 = abs(b - a)

        x1 = a + resphi * (b - a)
        x2 = b - resphi * (b - a)
        f1 = test_scale(x1)
        f2 = test_scale(x2)
        while abs(b - a) > tol:
            # if verbose:
                # print(f"     - gss: a = {a:.6f}, b = {b:.6f}")
            if f1 < f2:
                b = x2
                x2 = x1
                f2 = f1
                x1 = a + resphi * (b - a)
                f1 = test_scale(x1)
            else:
                a = x1
                x1 = x2
                f1 = f2
                x2 = b - resphi * (b - a)
                f2 = test_scale(x2)
            delta2 = abs(b - a)
            if pb:
                pb.update(100 - 100 * int(delta2 / delta1))

        best_scale = (a + b) / 2
        if verbose:
            print(f"     - gss: min = {best_scale:.6f}, mse: {(f1 + f2) / 2:.6f}")

    outer_stream.wait_stream(main_stream)
    return best_scale, (f1 + f2) / 2


def block_rms(x: torch.Tensor, dim: int, keepdim: bool = False, blocksize: int = 32):
    # Compute blockwise x.square().mean(dim, keepdim).sqrt()
    n = x.size(dim)
    sq = None
    for block in torch.split(x, blocksize, dim = dim):
        block_sq = block.square().sum(dim = dim, keepdim = keepdim)
        if sq is None:
            sq = block_sq
        else:
            sq += block_sq
    mean_sq = sq / n
    return mean_sq.sqrt()


def block_rms_n(x: torch.Tensor, dim: int = 0, blocksize: int = 32):
    # Compute blockwise x.square().mean().sqrt()
    n = 0
    sq = None
    for block in torch.split(x, blocksize, dim = dim):
        block_sq = block.square().sum()
        n += block.numel()
        if sq is None:
            sq = block_sq
        else:
            sq += block_sq
    mean_sq = sq / n
    return mean_sq.sqrt()


def block_nmse(x: torch.Tensor, y: torch.Tensor, dim: int = 0, blocksize: int = 32):
    # Compute blockwise (x - y).square().mean().item() / y.square().mean().item()
    sq = None
    diff_sq = None
    for block_x, block_y in zip(torch.split(x, blocksize, dim = dim), torch.split(y, blocksize, dim = dim)):
        block_sq = block_y.square().sum()
        block_diff_sq = (block_x - block_y).square().sum()
        if sq is None:
            sq = block_sq
            diff_sq = block_diff_sq
        else:
            sq += block_sq
            diff_sq += block_diff_sq
    return diff_sq.item() / (sq.item() + 1e-20)


def reconstruction_error_metrics(
    error: torch.Tensor,
    reference: torch.Tensor,
    *,
    tile_rows: int = 16,
    tile_cols: int = 16,
    worst_tiles: int = 16,
):
    """Return bounded, JSON-compatible reconstruction diagnostics.

    EXL3 optimizes the regularized/Hadamard search-space matrix, so these
    values deliberately describe that domain.  Keeping the domain explicit is
    important: downstream source-space and activation-output errors are
    separate measurements and must not be compared as if they were the same
    loss.
    """

    if error.shape != reference.shape:
        raise ValueError("EXL3 error and reference tensors must have identical shapes")
    if error.ndim != 2:
        raise ValueError("EXL3 reconstruction diagnostics require rank-2 tensors")

    rows, columns = error.shape
    if rows % tile_rows or columns % tile_cols:
        raise ValueError(
            "EXL3 reconstruction diagnostics require dimensions divisible by "
            f"{tile_rows}x{tile_cols}, got {rows}x{columns}"
        )

    error_sq = error.square()
    reference_sq = reference.square()
    element_count = error.numel()
    error_sum_sq = error_sq.sum().item()
    reference_sum_sq = reference_sq.sum().item()
    mse = error_sum_sq / max(element_count, 1)
    nmse = error_sum_sq / max(reference_sum_sq, 1e-20)

    tile_sse = (
        error_sq.reshape(rows // tile_rows, tile_rows, columns // tile_cols, tile_cols)
        .sum(dim=(1, 3))
        .flatten()
    )
    quantile_levels = torch.tensor(
        [0.5, 0.9, 0.99, 0.999],
        dtype=torch.float,
        device=tile_sse.device,
    )
    quantiles = torch.quantile(tile_sse.float(), quantile_levels).tolist()
    worst_count = min(max(int(worst_tiles), 0), tile_sse.numel())
    if worst_count:
        worst_values, worst_indices = torch.topk(tile_sse, worst_count)
        worst_values = worst_values.tolist()
        worst_indices = worst_indices.tolist()
    else:
        worst_values = []
        worst_indices = []
    tile_columns = columns // tile_cols

    return {
        "domain": "regularized_exl3_search_space",
        "shape": [rows, columns],
        "element_count": element_count,
        "error_sum_sq": error_sum_sq,
        "reference_sum_sq": reference_sum_sq,
        "mse": mse,
        "nmse": nmse,
        "relative_frobenius": math.sqrt(max(nmse, 0.0)),
        "mean_abs_error": error.abs().mean().item(),
        "max_abs_error": error.abs().max().item(),
        "reference_finite": bool(torch.isfinite(reference).all().item()),
        "error_finite": bool(torch.isfinite(error).all().item()),
        "tile_shape": [tile_rows, tile_cols],
        "tile_count": tile_sse.numel(),
        "tile_sse_sum": tile_sse.sum().item(),
        "tile_sse_max": tile_sse.max().item(),
        "tile_sse_percentiles": {
            "p50": quantiles[0],
            "p90": quantiles[1],
            "p99": quantiles[2],
            "p99_9": quantiles[3],
        },
        "worst_tiles": [
            {
                "row": index // tile_columns,
                "column": index % tile_columns,
                "sse": value,
            }
            for index, value in zip(worst_indices, worst_values)
        ],
    }


def block_trace(A: torch.Tensor, B: torch.Tensor, block_size: int = 1024):
    # Compute trace(A @ B) by streaming 1024-column blocks of B.
    #
    # The partials used to be read back one at a time and accumulated in a
    # Python float, synchronizing the device after every block. Widening each
    # float32 partial to float64 and accumulating on the device performs the
    # exact same ordered IEEE-754 double additions, so the result is unchanged
    # while only one device-to-host read is needed by the caller.
    total = None
    for j_start in range(0, B.shape[1], block_size):
        j_end = min(j_start + block_size, B.shape[1])
        B_block = B[:, j_start:j_end]
        A_j_block = A[j_start:j_end, :]
        partial = torch.einsum("ik,ij,jk->", A, B_block, A_j_block).double()
        total = partial if total is None else total + partial
    if total is None:
        return torch.zeros((), dtype=torch.float64, device=A.device)
    return total


def regularize(
    weight: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    quant_args: dict,
    verbose: bool,
    H_diag: torch.Tensor | None,
    pb: ProgressBar | None,
    skip_g_scale: bool = False,
    q_fallback: bool = False
):
    force_out_scales = quant_args["apply_out_scales"]

    # From experiments, it seems the deciding factor in when scaling output channels is beneficial is when
    # the input to the linear layer is very irregular. After some testing, set the cutoff at 15% of the RMS sum
    # on 2% of the channels
    # TODO: More science
    if not q_fallback and H_diag is not None:
        diag = H_diag.sqrt()
        diag, _ = torch.sort(diag, descending = True)
        cutoff = diag.shape[0] // 50
        skew_factor = diag[:cutoff].sum() / diag.sum()
        if verbose:
            print(f"     - input state skew: {skew_factor.item():.6f}")

        if force_out_scales is None:
            apply_out_scales = skew_factor.item() < 0.15
        else:
            apply_out_scales = force_out_scales

    else:
        apply_out_scales = True if force_out_scales is None else force_out_scales

    if q_fallback:
        apply_out_scales = force_out_scales

    # Apply output scales
    out_channel_scales = block_rms(weight, dim = 0, keepdim = True)
    mean = out_channel_scales.mean().item()
    if mean > 1e-30:
        out_channel_scales /= mean
        quant_args["zeros"] = False
    else:
        quant_args["zeros"] = True
        if force_out_scales is not None:
            apply_out_scales = True
    zero_out_scales = out_channel_scales.abs() < 1e-30

    if apply_out_scales:
        out_channel_scales[zero_out_scales] = 0.1
        sv = (sv * out_channel_scales + 1e-10).float()
        if verbose:
            out_channel_std = out_channel_scales.std().item()
            out_channel_mean = out_channel_scales.mean().item()
            print(f"     - out ch scales std/mean: {out_channel_std:.6f}   {out_channel_mean:.6f}")

    # Output sign flips (and scales)
    weight /= sv

    # Force zero output channels to zero
    sv[zero_out_scales] = 0.0

    # Output hadamard transform
    blockwise_preapply_had_r_(weight, had_n)

    # Input sign flips and scales
    in_channel_scales = block_rms(weight, dim = 1, keepdim = True)
    in_channel_scales[in_channel_scales.abs() < 1e-30] = 0.1
    su = (su * in_channel_scales / (-codebook_scale) + 1e-10).float()  # mustn't be inplace
    weight /= su
    blockwise_preapply_had_l_(weight, had_k)

    # Determine best scale for matrix by test quantizing a sample of tiles along a wrapped diagonal
    if not skip_g_scale:
        g_scale, mse_scale = g_scale_gss(weight, False, quant_args, pb = pb)
    else:
        g_scale = 1.0
        mse_scale = None
    weight *= g_scale
    su /= g_scale

    # ext.test_distribution(weight_os, dist_r, dist_ref, -3.8, 3.8)
    # js_os = jsd(dist_r, dist_ref)

    if verbose:
        print(f"     - su/sv std: {su.std().item():.6f}   {sv.std().item():.6f}")
        print(f"     - global scale: {g_scale:.6f}")
        if mse_scale is not None:
            print(f"     - sample mse: {mse_scale.item():.6f}")
        print(f"     - apply_out_scales: {str(apply_out_scales)}")

    return (
        apply_out_scales,
        weight,
        g_scale,
        None if mse_scale is None else mse_scale.item(),
        su,
        sv,
    )


def quantize_exl3(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    return_weight_q: bool,
    progress_str: str | None = None,
    verbose: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str = None
):
    """Quantize one weight matrix against a captured Hessian.

    The whole body runs on this device's quantization stream
    (``get_quant_stream``) instead of the ambient (device-shared) stream.
    ``ldlq``, ``fallback_quant`` and ``g_scale_gss`` each bracket their work
    with ``stream.wait_stream(current)`` / ``current.wait_stream(stream)``
    pairs, and when ``current`` is the shared default stream those brackets
    chain every worker's tile launches behind every other worker's through the
    wait events they leave on it. That serialized the tile chains (one launch
    in flight at a time, measured 1.19x overlap across four workers) even though
    the kernel is latency-bound and a single 56-block launch fills under a
    quarter of the device. Hoisting the bracket to this boundary keeps the same
    ordering guarantees against the caller, while the nested pairs become waits
    on their own stream, i.e. no-ops.

    :param weight:
        Input tensor, row major shape (in_features, out_features)

    :param H_data:
        Dictionary of hessian tensor and related data, as collected by Linear wrapper class. May be reused between
        linear layers with the same input (e.g. Q, K and V projections)

    :param quant_args:
        dict:
         - K: bitrate
         - seed: integer seed for random sign flips etc.
         - sigma_reg: regularization factor

    :param return_weight_q:
        Return quantized weight

    :param progress_str:
        Show progress bar during quantization

    :param verbose:
        Dump extra stats

    :param swap_to_device:
        If input tensor is on CPU, move to this device before quantization

    :param save_reg:
        Save regularized tensor as image to the provided path

    :return:
        tuple:
          - quantized weight
          - proxy error: trace(err @ H @ err.T) / (W @ H @ W.T)
          - quantized and packed tensors
    """

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("EXL3 quantization requires a 2-D weight tensor")
    validate_trellis_k(
        quant_args["K"],
        "mcg" in quant_args,
        "mul1" in quant_args,
        q4nx="q4nx" in quant_args,
        r4nx="r4nx" in quant_args,
    )
    validate_exl3_quantization_geometry(
        int(weight.shape[0]),
        int(weight.shape[1]),
        label="EXL3 weight",
    )

    device = torch.device(quant_args["devices"][0])
    quant_stream = get_quant_stream(device)
    outer_stream = torch.cuda.current_stream(device)
    quant_stream.wait_stream(outer_stream)
    if quant_stream != outer_stream:
        # The weight and the captured Hessian come from the caller's stream.
        # ``finalize_capture_H`` reuses H's storage for ``L`` and the body frees
        # both while quant-stream kernels may still read them.
        if weight.is_cuda and weight.device == device:
            weight.record_stream(quant_stream)
        h_tensor = H_data.get("H")
        if isinstance(h_tensor, torch.Tensor) and h_tensor.is_cuda and h_tensor.device == device:
            h_tensor.record_stream(quant_stream)
    with torch.cuda.stream(quant_stream):
        try:
            return _quantize_exl3_body(
                weight,
                H_data,
                quant_args,
                return_weight_q,
                progress_str=progress_str,
                verbose=verbose,
                swap_to_device=swap_to_device,
                save_reg=save_reg,
            )
        finally:
            outer_stream.wait_stream(quant_stream)


def _quantize_exl3_body(
    weight: torch.Tensor,
    H_data: dict,
    quant_args: dict,
    return_weight_q: bool,
    progress_str: str | None = None,
    verbose: bool = False,
    swap_to_device: torch.device | None = None,
    save_reg: str | None = None
):
    """Runs the EXL3 quantization body; see :func:`quantize_exl3`."""

    progress_text = None if not progress_str else progress_str.replace("<step>", "Preparing")
    with (ProgressBar(progress_text, 100) as pb):

        assert weight.dtype == torch.float
        tiles_k = weight.shape[0] // 16

        devices = quant_args["devices"]
        if weight.device != torch.device(devices[0]):
            weight = weight.to(devices[0])

        device = weight.device if swap_to_device is None else swap_to_device
        k, n = weight.shape

        # Never mutate the process-global CUDA generators from free-threaded
        # projection workers. Concurrent ``torch.manual_seed`` calls reseed all
        # devices while kernels are active on peer workers, making the sign
        # transforms nondeterministic and, under sustained dual-GPU execution,
        # corrupting the scale-search result. A projection-local generator keeps
        # the established seed/sequence while isolating devices and threads.
        generator = None
        if "seed" in quant_args:
            seed = quant_args["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("EXL3 quantizer seed must be an integer")
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        # Get H, LDL decomp. and input/output sign flips
        q_fallback, H, L, su, H_diag = finalize_capture_H(
            H_data,
            quant_args,
            verbose,
            generator=generator,
        )
        if H.is_cuda:
            H = H.to(device)
        if L is not None and L.is_cuda:
            L = L.to(device)
        if su.is_cuda:
            su = su.to(device)
        if H_diag.is_cuda:
            H_diag = H_diag.to(device)
        sv = (
            (torch.randn(n, device=device, generator=generator).sign() + 1e-5)
            .sign()
            .to(torch.float)
            .unsqueeze(0)
        )

        # ``finalize_capture_H`` returns the very tensor it cached in ``H_data``, so the
        # working copy below aliases the caller's stored reference. Replacing the cached
        # entry (rather than only rebinding the local) is what lets ``del L`` further
        # down release the device buffer. A single-use dict never reads the cache again,
        # so drop the reference instead of duplicating ``L`` onto the host; reusable
        # dicts keep a host copy so they stay cheap to re-quantize.
        if H_data["L"] is not None:
            H_data["L"] = None if H_data.get("single_use") else to_cpu(H_data["L"])
        if L is not None:
            L = L.to(device)

        if swap_to_device is not None:
            weight = weight.to(swap_to_device)
        if verbose:
            weight_copy = to_cpu(weight)
        weight_r = weight
        del weight

        if verbose:
            rms = block_rms_n(weight_r, dim = 0)
            print(f"     - input tensor rms: {rms:.6f}")

        # Regularization
        apply_out_scales, weight_r, g_scale, scale_search_mse, su, sv = regularize(
            weight_r,
            su,
            sv,
            quant_args,
            verbose,
            H_diag,
            pb,
            q_fallback = q_fallback
        )

        if save_reg:
            save_tensor_image(weight_r, save_reg)

        if verbose:
            rms = weight_r.square().mean().sqrt()
            print(f"     - regularized rms:  {rms:.6f}")

        progress_text = None if not progress_str else progress_str.replace("<step>", "Quantizing")
        pb.update(0)
        pb.new_task(progress_text, tiles_k)

        # Select device for work buffers (CPU is slower for small tensors but saves a lot of VRAM on big ones)
        # TODO: Use pynvml or mem_get_info to predict whether CPU buffer is needed
        if weight_r.numel() > 5e8:
            weight_r = to_cpu(weight_r)

        # Quantize
        if not q_fallback:
            weight_q, encoded_q = ldlq(weight_r, L, quant_args, pb)  #zxc
            if L.is_cuda:
                L.record_stream(torch.cuda.current_stream(L.device))
            del L
        else:
            weight_q, encoded_q = fallback_quant(weight_r, device, quant_args, pb)  # zxc

        pb.update(tiles_k)

        # Metrics. Keep every component needed to compare K values; a lone
        # proxy number is insufficient because the fallback and Hessian paths
        # do not have the same meaning.
        E = weight_r - weight_q  # may run on CPU
        error_metrics = reconstruction_error_metrics(E, weight_r)
        hessian_num = None
        hessian_den = None
        hessian_ratio = None
        hessian_status = "not_applicable_fallback" if q_fallback else "ok"
        if not q_fallback:
            W = weight_r
            Hd = None
            try:
                Hd = H.to(device)
                E_device = E.to(device)
                num = block_trace(E_device, Hd)
                E_device = None
                W_device = W.to(device)
                den = block_trace(W_device, Hd)
                W_device = None
                hessian_num = num.item()
                hessian_den = den.item()
                hessian_ratio = hessian_num / max(hessian_den, 1e-8)
                proxy_err = hessian_ratio
            except torch.OutOfMemoryError:
                hessian_status = "out_of_memory"
                proxy_err = -1.0
            finally:
                Hd = None
                W = None
        else:
            proxy_err = error_metrics["mse"]

        quant_args["error_metrics"] = {
            "schema": "gptqmodel.exl3-trellis-error",
            "schema_version": 1,
            "quantizer_path": "fallback" if q_fallback else "hessian_ldlq",
            "reported_metric_kind": (
                "unweighted_reconstruction_mse"
                if q_fallback
                else "hessian_weighted_relative_error"
            ),
            "reported_metric_value": (
                error_metrics["mse"] if q_fallback else hessian_ratio
            ),
            "hessian_domain": "regularized_exl3_search_space",
            "hessian_sample_count": int(H_data["count"]),
            "hessian_regularization_sigma": float(quant_args.get("sigma_reg", 0.025)),
            "hessian_numerical_contract": quant_args.get(
                "hessian_numerical_contract"
            ),
            "hessian_transform_compute_dtype": quant_args.get(
                "hessian_transform_compute_dtype"
            ),
            "hessian_storage_dtype": quant_args.get("hessian_storage_dtype"),
            "hessian_regularization_placement": quant_args.get(
                "hessian_regularization_placement"
            ),
            "hessian_regularization_diagonal_addend": quant_args.get(
                "hessian_regularization_diagonal_addend"
            ),
            "hessian_symmetry_restoration": quant_args.get(
                "hessian_symmetry_restoration"
            ),
            "hessian_symmetry_correction_max_abs": quant_args.get(
                "hessian_symmetry_correction_max_abs"
            ),
            "hessian_weighted_error_numerator": hessian_num,
            "hessian_weighted_reference_denominator": hessian_den,
            "hessian_weighted_relative_error": hessian_ratio,
            "hessian_metric_status": hessian_status,
            "selected_global_scale": g_scale,
            "scale_search_mse": scale_search_mse,
            "apply_out_scales": bool(apply_out_scales),
            "reconstruction": error_metrics,
        }
        weight_r = None
        E = None

        # free_mem()

        if return_weight_q or verbose:
            weight_q = weight_q.to(device)
            weight_q = preapply_had_l(weight_q, had_k)
            weight_q *= su
            weight_q = preapply_had_r(weight_q, had_n)
            weight_q *= sv

            if verbose:
                weight = weight_copy.to(device)
                nmse = block_nmse(weight_q, weight)
                print(f"     - quant nmse: {nmse:.6f}")

        # Compile packed tensor
        suh = su.flatten().contiguous().to(dtype = torch.half, copy = True)
        svh = sv.flatten().contiguous().to(dtype = torch.half, copy = True)
        trellis = pack_trellis(encoded_q.to(device), quant_args)

        out_tensors = {
            # "scale": weight_scale.to(dtype = torch.float, copy = True),
            # "su": pack_signs(su, quant_args),
            "suh": suh,
            # "sv": pack_signs(sv, quant_args),
            "svh": svh,
            "trellis": trellis,
        }

        # Safetensors doesn't know what to do with a torch.uint32 tensor. Anyway, since the multipliers are now
        # locked, the values in these tensors are never read, but they need to be present in the model files to
        # indicate which codebook to use during inference, per individual tensor.
        if quant_args.get("mcg"):
            out_tensors.update({
                "mcg": torch.tensor(codebook_mcg_mult, dtype = torch.uint32).view(torch.int)
            })
        if quant_args.get("mul1"):
            out_tensors.update({
                "mul1": torch.tensor(codebook_mul1_mult, dtype = torch.uint32).view(torch.int)
            })
        if "q4nx" in quant_args:
            out_tensors["q4nx"] = torch.tensor(Q4NX_MULTIPLIER - (1 << 32), dtype=torch.int32, device="cpu")
        if "r4nx" in quant_args:
            out_tensors["r4nx"] = torch.tensor(R4NX_MULTIPLIER - (1 << 32), dtype=torch.int32, device="cpu")

        quant_args.update({
            "apply_out_scales": apply_out_scales,
            "g_scale": g_scale,
            "q_fallback": q_fallback,
        })

    return weight_q, proxy_err, out_tensors
