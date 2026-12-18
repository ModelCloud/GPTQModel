# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels for SealKV trellis encoding, replay and packed single-query attention."""

import operator
import threading
from contextlib import nullcontext

import torch


try:
    import triton.language as tl
    from triton import knobs as _triton_knobs
    from triton.language.extra.cuda import libdevice

    from .triton_jit import jit
except ImportError:
    tl = None
    _triton_knobs = None


_CAPABILITY_MAJOR = {}


def _capability_major(device):
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    major = _CAPABILITY_MAJOR.get(index)
    if major is None:
        major = torch.cuda.get_device_capability(index)[0]
        _CAPABILITY_MAJOR[index] = major
    return major


def supported(tensor):
    return (
        tl is not None
        and torch.version.cuda is not None
        and tensor.is_cuda
        and tensor.ndim > 0
        and 8 <= tensor.shape[-1] <= 256
        and tensor.shape[-1].bit_count() == 1
        and _capability_major(tensor.device) >= 8
    )


if tl is not None:

    @jit
    def _normalize_residual_rows(RESIDUAL, RHO, NORMALIZED, SCALE, D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, D)
        residual = tl.load(RESIDUAL + row * D + columns)
        rho = tl.load(RHO + row)
        if tl.abs(rho) <= 3.4028234663852886e38:
            # Match Torch's existing FP32 arithmetic on ordinary rows.
            safe_rho = tl.where(rho == 0.0, 1.0, rho)
            normalized = tl.div_rn(2.0 * residual, safe_rho)
            scale = rho * 0.5
        else:
            # The representable standard deviation may outlive an
            # overflowing FP32 variance. Center and square in bounded units.
            peak = tl.max(tl.abs(residual), 0)
            safe_peak = tl.where(peak == 0.0, 1.0, peak)
            bounded = tl.div_rn(residual, safe_peak)
            centered = bounded - tl.sum(bounded, 0) * (1.0 / D)
            bounded_rho = tl.sqrt_rn(tl.sum(centered * centered, 0) * (1.0 / D))
            safe_bounded_rho = tl.where(bounded_rho == 0.0, 1.0, bounded_rho)
            normalized = tl.div_rn(2.0 * bounded, safe_bounded_rho)
            scale = (bounded_rho * 0.5) * peak
        tl.store(NORMALIZED + row * D + columns, normalized)
        tl.store(SCALE + row, scale)

    @jit
    def _trellis_predecessors(errors, BRANCHES: tl.constexpr, STATES: tl.constexpr):
        # Each predecessor feeds BRANCHES consecutive transitions.
        groups = tl.reshape(errors, (BRANCHES, STATES // BRANCHES))
        return tl.reshape(
            tl.broadcast_to(groups[:, :, None], (BRANCHES, STATES // BRANCHES, BRANCHES)),
            (BRANCHES, STATES),
        )

    @jit
    def _encode_row(X, BOOK, BACK, OUT, row, out_row, D: tl.constexpr, B: tl.constexpr):
        states: tl.constexpr = 1 << (10 - B)
        branches: tl.constexpr = 1 << B
        choice_bits: tl.constexpr = 2 if B == 2 else 4
        choices_per_byte: tl.constexpr = 8 // choice_bits
        trace_states: tl.constexpr = states // choices_per_byte
        index = tl.arange(0, 1024)
        state_ids = tl.arange(0, states)
        book = tl.reshape(tl.load(BOOK + index), (branches, states))
        errors = tl.full((states,), 0, tl.float32)
        for i in tl.static_range(10 // B + 1):
            x = tl.load(X + row * D + 10 // B - i)
            delta = book - x
            costs = _trellis_predecessors(errors, branches, states) + delta * delta
            errors = tl.min(costs, 0)
        boundary = tl.argmin(errors, 0)
        errors = tl.where(state_ids == boundary, 0.0, float("inf"))
        for i in range(D):
            coord = D - 1 - i
            delta = book - tl.load(X + row * D + coord)
            transitions = _trellis_predecessors(errors, branches, states) + delta * delta
            errors, choice = tl.min(transitions, 0, return_indices=True)
            shifts = tl.arange(0, choices_per_byte) * choice_bits
            packed = tl.sum(tl.reshape(choice, (trace_states, choices_per_byte)) << shifts[None, :], 1)
            tl.store(BACK + (row * D + coord) * trace_states + tl.arange(0, trace_states), packed.to(tl.uint8))
        tl.debug_barrier()
        state = boundary
        for group in range(D // 8):
            word = tl.full((), 0, tl.uint32)
            for lane in tl.static_range(8):
                word |= (state.to(tl.uint32) & (branches - 1)) << (lane * B)
                trace = BACK + (row * D + group * 8 + lane) * trace_states
                packed = tl.load(trace + state // choices_per_byte).to(tl.int32)
                choice = (packed >> ((state % choices_per_byte) * choice_bits)) & (branches - 1)
                state = (choice.to(tl.int32) * states + state) >> B
            # Eight symbols form one aligned word at two or four bits.
            output_group = out_row * (D // 8) + group
            if B == 2:
                tl.store(OUT.to(tl.pointer_type(tl.uint16)) + output_group, word.to(tl.uint16))
            elif B == 4:
                tl.store(OUT.to(tl.pointer_type(tl.uint32)) + output_group, word)
            else:
                for byte in tl.static_range(B):
                    tl.store(OUT + output_group * B + byte, (word >> (8 * byte)).to(tl.uint8))

    @jit
    def _encode_kernel(X, BOOK, BACK, OUT, D: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0)
        _encode_row(X, BOOK, BACK, OUT, row, row, D, B)

    @jit
    def _replay_values(
        CODES, MEAN, SCALE, STEP, BOOK, SIGNS, row, col, active,
        D: tl.constexpr, B: tl.constexpr, TOKENS: tl.constexpr, LOG_D: tl.constexpr,
    ):
        nbytes: tl.constexpr = D * B // 8
        if len(row.shape):
            rows = row[:, None]
            columns = col[None, :]
            valid = active[:, None]
        else:
            rows = row
            columns = col
            valid = active
        byte = columns * B // 8
        shift = columns * B % 8
        base = CODES + rows.to(tl.int64) * nbytes
        window = tl.load(base + byte, valid, 0).to(tl.int32)
        window |= tl.load(base + (byte + 1) % nbytes, valid, 0).to(tl.int32) << 8
        if B == 3:
            # A 10-bit window needs a third byte only at a 7-bit offset.
            extra = tl.load(base + (byte + 2) % nbytes, valid & (shift == 7), 0)
            window |= extra.to(tl.int32) << 16
        code = (window >> shift) & 1023
        head = rows // TOKENS
        packed_mean = tl.load(MEAN + head * (D // 2) + columns // 2, valid, 0).to(tl.int32)
        level = ((packed_mean >> ((columns % 2) * 4)) & 15) - 8
        value = tl.load(BOOK + code) * tl.load(SCALE + rows, valid, 0).to(tl.float32)
        value += level * tl.load(STEP + head, valid, 0).to(tl.float32)
        value *= tl.load(SIGNS + columns)
        return _hadamard_vector(value, col, LOG_D) * (D**-0.5)

    @jit
    def _replay_output_row(row, out_tokens, token_offset, TOKENS: tl.constexpr, HEADS_PER_BLOCK: tl.constexpr):
        if HEADS_PER_BLOCK:
            # Packed storage is block-major. Write directly into the final
            # head-major token sequence used by dense attention.
            head = row // TOKENS
            output_head = (head % HEADS_PER_BLOCK).to(tl.int64)
            block = head // HEADS_PER_BLOCK
            return output_head * out_tokens + token_offset + block * TOKENS + row % TOKENS
        return row.to(tl.int64)

    @jit
    def _replay_kernel(
        CODES, MEAN, SCALE, STEP, BOOK, SIGNS, OUT,
        D: tl.constexpr, B: tl.constexpr, TOKENS: tl.constexpr, LOG_D: tl.constexpr,
        HEADS_PER_BLOCK: tl.constexpr, out_tokens, token_offset,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, D)
        value = _replay_values(CODES, MEAN, SCALE, STEP, BOOK, SIGNS, row, col, True, D, B, TOKENS, LOG_D)
        output_row = _replay_output_row(row, out_tokens, token_offset, TOKENS, HEADS_PER_BLOCK)
        tl.store(OUT + output_row * D + col, value)

    @jit
    def _replay_tile_kernel(
        CODES, MEAN, SCALE, STEP, BOOK, SIGNS, OUT,
        D: tl.constexpr, B: tl.constexpr, TOKENS: tl.constexpr, LOG_D: tl.constexpr,
        HEADS_PER_BLOCK: tl.constexpr, out_tokens, token_offset, nrows, ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, D)
        active = row < nrows
        value = _replay_values(CODES, MEAN, SCALE, STEP, BOOK, SIGNS, row, col, active, D, B, TOKENS, LOG_D)
        output_row = _replay_output_row(row, out_tokens, token_offset, TOKENS, HEADS_PER_BLOCK)
        tl.store(OUT + (output_row * D)[:, None] + col[None, :], value, active[:, None])


    @jit
    def _select_replay_fields(select, left, right):
        return (
            tl.where(select, left[0], right[0]),
            tl.where(select, left[1], right[1]),
            tl.where(select, left[2], right[2]),
            tl.where(select, left[3], right[3]),
        )


    @jit
    def _replay_pair_kernel(
        K, V, BOOK, SIGNS, OUT_K, OUT_V, D: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr,
        TOKENS: tl.constexpr, LOG_D: tl.constexpr, HEADS_PER_BLOCK: tl.constexpr,
        GROUP_TOKENS: tl.constexpr, out_tokens, token_offset, nrows, ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        active = row < nrows
        col = tl.arange(0, D)
        key = tl.program_id(1) == 0
        group = tl.program_id(2)
        fields = _select_replay_fields(key, K[0], V[0])
        for i in tl.static_range(1, len(K)):
            candidate = _select_replay_fields(key, K[i], V[i])
            fields = _select_replay_fields(group == i, candidate, fields)
        codes, mean, scale, step = fields
        if KB == VB or key:
            value = _replay_values(codes, mean, scale, step, BOOK, SIGNS, row, col, active, D, KB, TOKENS, LOG_D)
        else:
            value = _replay_values(codes, mean, scale, step, BOOK, SIGNS, row, col, active, D, VB, TOKENS, LOG_D)
        out = tl.where(key, OUT_K, OUT_V)
        output_row = _replay_output_row(row, out_tokens, token_offset + group * GROUP_TOKENS, TOKENS, HEADS_PER_BLOCK)
        tl.store(out + (output_row * D)[:, None] + col[None, :], value, active[:, None])


def _check_book(book, device):
    if book.device != device or book.dtype != torch.float32 or book.shape != (1024,) or not book.is_contiguous():
        raise ValueError("SealKV CUDA requires a contiguous 1024-entry FP32 codebook on the input device")


def normalize_residual(residual, rho):
    """Return FP32 trellis operands and finite BF16 scales for CUDA rows."""
    width = residual.shape[-1]
    normalized = residual.new_empty(residual.shape)
    scale = rho.new_empty(rho.shape, dtype=torch.bfloat16)
    with torch.cuda.device(residual.device):
        _normalize_residual_rows[(rho.numel(),)](
            residual.contiguous(), rho.contiguous(), normalized, scale, width,
            enable_fp_fusion=False,
        )
    return normalized, scale


def encode(rows, bits, book):
    if bits not in (2, 3, 4) or rows.dtype != torch.float32 or not supported(rows):
        raise ValueError("SealKV CUDA encode requires FP32 rows with supported geometry and 2, 3 or 4 bits")
    _check_book(book, rows.device)
    width = rows.shape[-1]
    flat = rows.contiguous().view(-1, width)
    payload = rows.new_empty((len(flat), width * bits // 8), dtype=torch.uint8)
    if not rows.numel():
        return payload.reshape(*rows.shape[:-1], width * bits // 8)
    # Batch more rows when the trellis is smaller and keep scratch within 16 MiB.
    states = 1 << (10 - bits)
    trace_states = states // (4 if bits == 2 else 2)
    max_rows = 4096 if bits == 4 else 2048
    batch = min(len(flat), max_rows, (16 << 20) // (width * trace_states))
    back = rows.new_empty((batch, width, trace_states), dtype=torch.uint8)
    # The 2-bit trellis has 256 predecessor states. Two warps give those
    # states more registers, while the smaller trellises fit in one warp.
    warps = 2 if bits == 2 else 1
    with torch.cuda.device(rows.device):
        for start in range(0, len(flat), batch):
            count = min(batch, len(flat) - start)
            _encode_kernel[(count,)](
                flat[start:], book, back, payload[start:], width, bits,
                num_warps=warps, enable_fp_fusion=False,
            )
    return payload.view(*rows.shape[:-1], -1)


_ENCODE_SCRATCH = threading.local()
_NULL_CONTEXT = nullcontext()
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_IS_CAPTURING = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)
if _IS_CAPTURING is None:
    _IS_CAPTURING = torch.cuda.is_current_stream_capturing
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)
if _GET_DEVICE is None:
    _GET_DEVICE = torch.cuda.current_device


def _device_context(device):
    return torch.cuda.device(device) if _GET_DEVICE() != device else _NULL_CONTEXT


def _check_encode_out(tensor, numel):
    if tensor.numel() != numel or not tensor.is_contiguous():
        raise ValueError(
            f"SealKV CUDA center-encode output must be contiguous with {numel} elements"
        )
    return tensor



def _cached_pointers(cache, slot, tensors):
    if cache is not None:
        entry = cache[slot]
        if entry is not None and all(map(operator.is_, entry[0], tensors)):
            return entry[1]
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    if cache is not None:
        cache[slot] = (tensors, pointers)
    return pointers


def _new_encode_scratch(like, width, trace_a, trace_b, capacity, paired):
    if paired:
        return (
            capacity,
            like.new_empty((capacity, width)),
            like.new_empty((capacity, width)),
            like.new_empty((capacity, width, trace_a), dtype=torch.uint8),
            like.new_empty((capacity, width, trace_b), dtype=torch.uint8),
        )
    return (
        capacity,
        like.new_empty((capacity, width)),
        like.new_empty((capacity, width, trace_a), dtype=torch.uint8),
    )


def _encode_scratch(like, stream, width, trace_a, trace_b, rows, paired):
    # Captured graphs own their allocations; do not share them through the cache.
    if _IS_CAPTURING():
        return _new_encode_scratch(like, width, trace_a, trace_b, rows, paired)
    key = (like.device.index, stream, width, trace_a, trace_b, paired)
    cache = getattr(_ENCODE_SCRATCH, "entries", None)
    if cache is None:
        cache = _ENCODE_SCRATCH.entries = {}
    entry = cache.get(key)
    if entry is not None and entry[0] >= rows:
        return entry
    capacity = rows if entry is None else max(rows, entry[0] * 2)
    entry = _new_encode_scratch(like, width, trace_a, trace_b, capacity, paired)
    if len(cache) >= 8:
        cache.clear()
    cache[key] = entry
    return entry


def center_encode(
    rotated, mean, bits, book, *, out=None, fit_scale=False, arena=None, slot=0, name="k",
    internal_aligned=False, pointer_cache=None,
):
    """Center, normalize and trellis-encode 16-token blocks in one launch per batch.

    ``out`` optionally supplies the four `(payload, packed_mean, step, scale)`
    destination tensors in their final shapes. A steady decode passes arena
    slices so the sealed block never needs a second copy. ``fit_scale``
    replaces the variance-derived row scale with a least-squares fit to the
    encoded codebook row; the packed payload is unchanged.
    """
    if bits not in (2, 3, 4) or rotated.dtype != torch.float32 or not supported(rotated):
        raise ValueError("SealKV CUDA center-encode requires FP32 rows with supported geometry")
    _check_book(book, rotated.device)
    width, tokens = rotated.shape[-1], rotated.shape[-2]
    if tokens != 16 or mean.shape[-2:] != (1, width):
        raise ValueError("SealKV CUDA center-encode requires 16-token blocks")
    rows = rotated.numel() // width
    mean_rows = mean.numel() // width
    if rows != mean_rows * tokens:
        raise ValueError("SealKV CUDA center-encode requires one mean per block")
    rotated = rotated.contiguous()
    mean = mean.contiguous()
    payload_bytes = width * bits // 8
    arena_mode = arena is not None
    row_base = head_base = 0
    targets = None
    if arena_mode:
        if out is not None:
            raise ValueError("SealKV CUDA center-encode accepts one output target")
        if name not in ("k", "v"):
            raise ValueError("SealKV CUDA arena field name must be 'k' or 'v'")
        capacity = arena[name + "_codes"].shape[0]
        if slot < 0 or slot >= capacity:
            raise ValueError("SealKV CUDA arena slot is out of range")
        row_base = slot * rows
        head_base = slot * mean_rows
        payload = arena[name + "_codes"]
        packed_mean = arena[name + "_mean"]
        step = arena[name + "_step"]
        scale = arena[name + "_scale"]
    elif out is None:
        payload = rotated.new_empty((rows, payload_bytes), dtype=torch.uint8)
        packed_mean = mean.new_empty((mean_rows, width // 2), dtype=torch.uint8)
        step = mean.new_empty((mean_rows, 1), dtype=torch.bfloat16)
        scale = rotated.new_empty((rows, 1), dtype=torch.bfloat16)
    else:
        targets = tuple(out)
        payload = _check_encode_out(targets[0], rows * payload_bytes)
        packed_mean = _check_encode_out(targets[1], mean_rows * (width // 2))
        step = _check_encode_out(targets[2], mean_rows)
        scale = _check_encode_out(targets[3], rows)
    if not rotated.numel():
        if arena_mode:
            return None
        if targets is not None:
            return targets
        return (
            payload.reshape(*rotated.shape[:-1], payload_bytes),
            packed_mean.reshape(*mean.shape[:-1], width // 2),
            step.reshape(*mean.shape[:-1], 1),
            scale.reshape(*rotated.shape[:-1], 1),
        )
    states = 1 << (10 - bits)
    trace_states = states // (4 if bits == 2 else 2)
    max_rows = 4096 if bits == 4 else 2048
    batch = min(rows, max_rows, (16 << 20) // (width * trace_states))
    batch -= batch % tokens
    warps = 2 if bits == 2 else 1
    device = rotated.device.index
    stream = _current_stream(device)
    with _device_context(device):
        _, normalized, back = _encode_scratch(
            rotated, stream, width, trace_states, 0, batch, False,
        )
        if rows <= batch:
            # A single-chunk seal owns the whole tensors; pass them directly
            # instead of materializing short row views.
            offset_output = arena_mode
            args = (
                rotated, mean, normalized, packed_mean, step, scale,
                book, back, payload, row_base, head_base, offset_output,
                width, tokens, bits,
            )
            if pointer_cache is not None:
                stable = _cached_pointers(
                    pointer_cache, 2 if name == "k" else 3,
                    (normalized, packed_mean, step, scale, book, back, payload),
                )
                direct_args = (
                    rotated.data_ptr(), mean.data_ptr(), *stable,
                    row_base, head_base, offset_output, width, tokens, bits,
                )
            else:
                direct_args = None
            _launch(
                _center_encode_block,
                (rows,),
                args,
                (
                    "center_encode",
                    _ENCODE_SIGNATURE if internal_aligned else _tensor_signature(args[:9]),
                    width, tokens, bits, offset_output,
                ),
                stream,
                device,
                direct_args=direct_args,
                num_warps=warps,
                enable_fp_fusion=False,
            )
            if fit_scale:
                if pointer_cache is not None:
                    fit_ptrs = _cached_pointers(
                        pointer_cache, 1, (normalized, payload, book, scale),
                    )
                    fit_args = (*fit_ptrs, row_base, width, bits, offset_output)
                else:
                    fit_args = None
                _launch(
                    _fit_scale_block,
                    (rows,),
                    (normalized, payload, book, scale, row_base, width, bits, offset_output),
                    (
                        "fit_scale",
                        _FIT_SCALE_SIGNATURE
                        if internal_aligned
                        else _tensor_signature((normalized, payload, book, scale)),
                        width, bits, offset_output,
                    ),
                    stream,
                    device,
                    direct_args=fit_args,
                )
        else:
            flat = rotated.view(-1, width)
            flat_mean = mean.view(-1, width)
            if targets is not None:
                payload = payload.view(rows, payload_bytes)
                packed_mean = packed_mean.view(mean_rows, width // 2)
                step = step.view(mean_rows, 1)
                scale = scale.view(rows, 1)
            for start in range(0, rows, batch):
                count = min(batch, rows - start)
                last_head = (start + count) // tokens
                offset_output = arena_mode
                if arena_mode:
                    out_mean = packed_mean
                    out_step = step
                    out_scale = scale
                    out_payload = payload
                    chunk_row_base = row_base + start
                    chunk_head_base = head_base + start // tokens
                else:
                    out_mean = packed_mean[start // tokens:last_head]
                    out_step = step[start // tokens:last_head]
                    out_scale = scale[start:]
                    out_payload = payload[start:]
                    chunk_row_base = 0
                    chunk_head_base = 0
                args = (
                    flat[start:], flat_mean[start // tokens:last_head], normalized,
                    out_mean, out_step, out_scale, book, back, out_payload,
                    chunk_row_base, chunk_head_base, offset_output, width, tokens, bits,
                )
                _launch(
                    _center_encode_block,
                    (count,),
                    args,
                    (
                        "center_encode",
                        _ENCODE_SIGNATURE if internal_aligned else _tensor_signature(args[:9]),
                        width, tokens, bits, offset_output,
                    ),
                    stream,
                    device,
                    num_warps=warps,
                    enable_fp_fusion=False,
                )
                if fit_scale:
                    if arena_mode:
                        fit_payload = payload
                        fit_scale_tensor = scale
                        fit_row_base = row_base + start
                    else:
                        fit_payload = payload[start:]
                        fit_scale_tensor = scale[start:]
                        fit_row_base = 0
                    _launch(
                        _fit_scale_block,
                        (count,),
                        (
                            normalized, fit_payload, book, fit_scale_tensor,
                            fit_row_base, width, bits, offset_output,
                        ),
                        (
                            "fit_scale",
                            _FIT_SCALE_SIGNATURE
                            if internal_aligned
                            else _tensor_signature((normalized, fit_payload, book, fit_scale_tensor)),
                            width,
                            bits,
                            offset_output,
                        ),
                        stream,
                        device,
                    )
    if targets is not None:
        return targets
    if arena_mode:
        return None
    return (
        payload.view(*rotated.shape[:-1], -1),
        packed_mean.view(*mean.shape[:-1], width // 2),
        step.view(*mean.shape[:-1], 1),
        scale.view(*rotated.shape[:-1], 1),
    )


def center_encode_pair(
    rotated_k, rotated_v, mean_k, mean_v, key_bits, value_bits, book, *,
    out=None, fit_scale=False, arena=None, slot=0, internal_aligned=False,
    pointer_cache=None,
):
    """Center and encode key and value blocks in one paired launch.

    Both operands must use the same width. The row reductions are ordered by
    the warp count, and the per-name encoder picks that count from the width
    (two warps for the 256-state two-bit trellis, one otherwise). A single
    launch can only use one count, so pairing unequal widths would change the
    reduction order and no longer reproduce the per-name payload exactly.
    """
    if (
        key_bits not in (2, 3, 4) or value_bits not in (2, 3, 4)
        or rotated_k.dtype != torch.float32 or not supported(rotated_k)
    ):
        raise ValueError("SealKV CUDA paired center-encode requires FP32 rows with supported geometry")
    if key_bits != value_bits:
        raise ValueError("SealKV CUDA paired center-encode requires equal key and value widths")
    if rotated_v.shape != rotated_k.shape or rotated_v.dtype != rotated_k.dtype or rotated_v.device != rotated_k.device:
        raise ValueError("SealKV CUDA paired center-encode requires matching key and value rows")
    if mean_v.shape != mean_k.shape or mean_v.dtype != mean_k.dtype or mean_v.device != mean_k.device:
        raise ValueError("SealKV CUDA paired center-encode requires matching key and value means")
    _check_book(book, rotated_k.device)
    width, tokens = rotated_k.shape[-1], rotated_k.shape[-2]
    if tokens != 16 or mean_k.shape[-2:] != (1, width):
        raise ValueError("SealKV CUDA paired center-encode requires 16-token blocks")
    rows = rotated_k.numel() // width
    mean_rows = mean_k.numel() // width
    if rows != mean_rows * tokens:
        raise ValueError("SealKV CUDA paired center-encode requires one mean per block")
    rotated_k = rotated_k.contiguous()
    rotated_v = rotated_v.contiguous()
    mean_k = mean_k.contiguous()
    mean_v = mean_v.contiguous()
    bytes_k, bytes_v = width * key_bits // 8, width * value_bits // 8
    arena_mode = arena is not None
    row_base = head_base = 0
    targets = None
    if arena_mode:
        if out is not None:
            raise ValueError("SealKV CUDA paired center-encode accepts one output target")
        capacity = arena["k_codes"].shape[0]
        if slot < 0 or slot >= capacity:
            raise ValueError("SealKV CUDA arena slot is out of range")
        row_base = slot * rows
        head_base = slot * mean_rows
        payload_k = arena["k_codes"]
        packed_mean_k = arena["k_mean"]
        step_k = arena["k_step"]
        scale_k = arena["k_scale"]
        payload_v = arena["v_codes"]
        packed_mean_v = arena["v_mean"]
        step_v = arena["v_step"]
        scale_v = arena["v_scale"]
    elif out is None:
        payload_k = rotated_k.new_empty((rows, bytes_k), dtype=torch.uint8)
        payload_v = rotated_v.new_empty((rows, bytes_v), dtype=torch.uint8)
        packed_mean_k = mean_k.new_empty((mean_rows, width // 2), dtype=torch.uint8)
        packed_mean_v = mean_v.new_empty((mean_rows, width // 2), dtype=torch.uint8)
        step_k = mean_k.new_empty((mean_rows, 1), dtype=torch.bfloat16)
        step_v = mean_v.new_empty((mean_rows, 1), dtype=torch.bfloat16)
        scale_k = rotated_k.new_empty((rows, 1), dtype=torch.bfloat16)
        scale_v = rotated_v.new_empty((rows, 1), dtype=torch.bfloat16)
    else:
        targets = (tuple(out[0]), tuple(out[1]))
        payload_k = _check_encode_out(targets[0][0], rows * bytes_k)
        packed_mean_k = _check_encode_out(targets[0][1], mean_rows * (width // 2))
        step_k = _check_encode_out(targets[0][2], mean_rows)
        scale_k = _check_encode_out(targets[0][3], rows)
        payload_v = _check_encode_out(targets[1][0], rows * bytes_v)
        packed_mean_v = _check_encode_out(targets[1][1], mean_rows * (width // 2))
        step_v = _check_encode_out(targets[1][2], mean_rows)
        scale_v = _check_encode_out(targets[1][3], rows)
    if not rotated_k.numel():
        if arena_mode:
            return None
        if targets is not None:
            return targets
        return (
            (
                payload_k.reshape(*rotated_k.shape[:-1], bytes_k),
                packed_mean_k.reshape(*mean_k.shape[:-1], width // 2),
                step_k.reshape(*mean_k.shape[:-1], 1),
                scale_k.reshape(*rotated_k.shape[:-1], 1),
            ),
            (
                payload_v.reshape(*rotated_v.shape[:-1], bytes_v),
                packed_mean_v.reshape(*mean_v.shape[:-1], width // 2),
                step_v.reshape(*mean_v.shape[:-1], 1),
                scale_v.reshape(*rotated_v.shape[:-1], 1),
            ),
        )
    trace_k = (1 << (10 - key_bits)) // (4 if key_bits == 2 else 2)
    trace_v = (1 << (10 - value_bits)) // (4 if value_bits == 2 else 2)
    # Both trellis backtraces must fit the existing combined 16 MiB budget.
    batch = min(
        rows,
        4096 if key_bits == 4 and value_bits == 4 else 2048,
        (16 << 20) // (width * (trace_k + trace_v)),
    )
    batch -= batch % tokens
    if arena_mode and rows > batch:
        raise ValueError("SealKV CUDA arena output requires a single encode chunk")
    # Match the per-name schedule: the 256-state two-bit trellis needs a second
    # warp, and the warp count fixes the reduction order the payload depends on.
    warps = 2 if key_bits == 2 else 1
    device = rotated_k.device.index
    stream = _current_stream(device)
    with _device_context(device):
        _, normalized_k, normalized_v, back_k, back_v = _encode_scratch(
            rotated_k, stream, width, trace_k, trace_v, batch, True,
        )
        if rows <= batch:
            # The common single-chunk seal already holds whole tensors.
            # Passing them directly skips a dozen two-microsecond slices.
            offset_output = arena_mode
            args = (
                rotated_k, rotated_v, mean_k, mean_v, normalized_k, normalized_v,
                packed_mean_k, packed_mean_v, step_k, step_v,
                scale_k, scale_v, book, back_k, back_v,
                payload_k, payload_v, row_base, head_base, offset_output,
                width, tokens, key_bits, value_bits,
            )
            if pointer_cache is not None:
                stable = _cached_pointers(
                    pointer_cache, 0,
                    (
                        normalized_k, normalized_v,
                        packed_mean_k, packed_mean_v, step_k, step_v,
                        scale_k, scale_v, book, back_k, back_v,
                        payload_k, payload_v,
                    ),
                )
                direct_args = (
                    rotated_k.data_ptr(), rotated_v.data_ptr(),
                    mean_k.data_ptr(), mean_v.data_ptr(),
                    *stable,
                    row_base, head_base, offset_output,
                    width, tokens, key_bits, value_bits,
                )
            else:
                direct_args = None
            _launch(
                _center_encode_pair_block,
                (rows, 2),
                args,
                (
                    "center_encode_pair",
                    _ENCODE_PAIR_SIGNATURE if internal_aligned else _tensor_signature(args[:17]),
                    width, tokens, key_bits, value_bits, offset_output,
                ),
                stream,
                device,
                direct_args=direct_args,
                num_warps=warps,
                enable_fp_fusion=False,
            )
            if fit_scale:
                if pointer_cache is not None:
                    fit_ptrs = _cached_pointers(
                        pointer_cache, 1, (normalized_v, payload_v, book, scale_v),
                    )
                    fit_args = (*fit_ptrs, row_base, width, value_bits, offset_output)
                else:
                    fit_args = None
                _launch(
                    _fit_scale_block,
                    (rows,),
                    (normalized_v, payload_v, book, scale_v, row_base, width, value_bits, offset_output),
                    (
                        "fit_scale",
                        _FIT_SCALE_SIGNATURE
                        if internal_aligned
                        else _tensor_signature((normalized_v, payload_v, book, scale_v)),
                        width, value_bits, offset_output,
                    ),
                    stream,
                    device,
                    direct_args=fit_args,
                )
        else:
            flat_k = rotated_k.view(-1, width)
            flat_v = rotated_v.view(-1, width)
            flat_mean_k = mean_k.view(-1, width)
            flat_mean_v = mean_v.view(-1, width)
            if targets is not None:
                payload_k = payload_k.view(rows, bytes_k)
                packed_mean_k = packed_mean_k.view(mean_rows, width // 2)
                step_k = step_k.view(mean_rows, 1)
                scale_k = scale_k.view(rows, 1)
                payload_v = payload_v.view(rows, bytes_v)
                packed_mean_v = packed_mean_v.view(mean_rows, width // 2)
                step_v = step_v.view(mean_rows, 1)
                scale_v = scale_v.view(rows, 1)
            for start in range(0, rows, batch):
                count = min(batch, rows - start)
                last_head = (start + count) // tokens
                args = (
                    flat_k[start:], flat_v[start:], flat_mean_k[start // tokens:last_head],
                    flat_mean_v[start // tokens:last_head], normalized_k, normalized_v,
                    packed_mean_k[start // tokens:last_head], packed_mean_v[start // tokens:last_head],
                    step_k[start // tokens:last_head], step_v[start // tokens:last_head],
                    scale_k[start:], scale_v[start:], book, back_k, back_v,
                    payload_k[start:], payload_v[start:], 0, 0, False, width, tokens, key_bits, value_bits,
                )
                _launch(
                    _center_encode_pair_block,
                    (count, 2),
                    args,
                    (
                        "center_encode_pair",
                        _ENCODE_PAIR_SIGNATURE if internal_aligned else _tensor_signature(args[:17]),
                        width, tokens, key_bits, value_bits, False,
                    ),
                    stream,
                    device,
                    num_warps=warps,
                    enable_fp_fusion=False,
                )
                if fit_scale:
                    _launch(
                        _fit_scale_block,
                        (count,),
                        (normalized_v, payload_v[start:], book, scale_v[start:], 0, width, value_bits, False),
                        (
                            "fit_scale",
                            _FIT_SCALE_SIGNATURE
                            if internal_aligned
                            else _tensor_signature((normalized_v, payload_v[start:], book, scale_v[start:])),
                            width,
                            value_bits,
                            False,
                        ),
                        stream,
                        device,
                    )
    if targets is not None:
        return targets
    if arena_mode:
        return None
    return (
        (
            payload_k.view(*rotated_k.shape[:-1], -1),
            packed_mean_k.view(*mean_k.shape[:-1], width // 2),
            step_k.view(*mean_k.shape[:-1], 1),
            scale_k.view(*rotated_k.shape[:-1], 1),
        ),
        (
            payload_v.view(*rotated_v.shape[:-1], -1),
            packed_mean_v.view(*mean_v.shape[:-1], width // 2),
            step_v.view(*mean_v.shape[:-1], 1),
            scale_v.view(*rotated_v.shape[:-1], 1),
        ),
    )


def _replay_fields(chunk, name, bits, width, device, grouped):
    codes, mean, scale, step = (chunk[name + suffix] for suffix in ("_codes", "_mean", "_scale", "_step"))
    if (
        bits not in (2, 3, 4)
        or codes.ndim != (5 if grouped else 4)
        or codes.shape[-1] != width * bits // 8
        or codes.dtype != torch.uint8
        or codes.device != device
        or not codes.is_contiguous()
    ):
        raise ValueError("Invalid SealKV CUDA packed row layout")
    prefix = codes.shape[:-2]
    for field, tensor, shape, dtype in (
        ("_mean", mean, (*prefix, 1, width // 2), torch.uint8),
        ("_scale", scale, (*prefix, codes.shape[-2], 1), torch.bfloat16),
        ("_step", step, (*prefix, 1, 1), torch.bfloat16),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"Invalid SealKV CUDA {field} layout")
    return codes, mean, scale, step


def _check_replay_tables(book, signs, dtype):
    width = signs.numel()
    if (
        signs.shape != (width,) or signs.dtype != torch.float32 or not signs.is_contiguous()
        or not supported(signs) or dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("Invalid SealKV CUDA replay tables or dtype")
    _check_book(book, signs.device)
    return width


def _check_replay_destination(out, codes, width, dtype, token_offset):
    batch, heads, tokens = codes.shape[-4:-1]
    if (
        out.ndim != 4 or out.shape[:2] != (batch, heads) or out.shape[-1] != width
        or out.device != codes.device or out.dtype != dtype or not out.is_contiguous()
        or token_offset < 0 or token_offset + codes.shape[0] * tokens > out.shape[-2]
    ):
        raise ValueError("Invalid SealKV CUDA grouped replay destination")


def replay_pairs(groups, key_bits, value_bits, book, signs, dtype, *, out, token_offset=0):
    """Replay equally sized packed groups into separate dense key and value tensors."""
    width = _check_replay_tables(book, signs, dtype)
    keys = tuple(_replay_fields(group, "k", key_bits, width, signs.device, True) for group in groups)
    values = tuple(_replay_fields(group, "v", value_bits, width, signs.device, True) for group in groups)
    out_key, out_value = out
    codes = keys[0][0]
    shape = codes.shape[:-1]
    if out_key.shape != out_value.shape or any(fields[0].shape[:-1] != shape for fields in (*keys, *values)):
        raise ValueError("Mismatched SealKV CUDA key and value replay shapes")
    group_tokens = shape[0] * shape[-1]
    _check_replay_destination(out_key, codes, width, dtype, token_offset)
    last_offset = token_offset + (len(groups) - 1) * group_tokens
    _check_replay_destination(out_value, codes, width, dtype, last_offset)
    if not codes.numel():
        return out
    batch, heads, tokens = shape[-3:]
    nrows = codes.numel() // codes.shape[-1]
    rows = min(16, 1024 // width)
    warps = 2 if width >= 128 else 4
    with torch.cuda.device(signs.device):
        _replay_pair_kernel[((nrows + rows - 1) // rows, 2, len(groups))](
            keys, values, book, signs, out_key, out_value, width, key_bits, value_bits, tokens,
            width.bit_length() - 1, batch * heads, group_tokens, out_key.shape[-2], token_offset, nrows, rows,
            num_warps=warps, enable_fp_fusion=False,
        )
    return out


def replay(chunk, name, bits, book, signs, dtype, *, out=None, token_offset=0, tiled=False):
    width = _check_replay_tables(book, signs, dtype)
    grouped = out is not None
    codes, mean, scale, step = _replay_fields(chunk, name, bits, width, signs.device, grouped)
    batch, heads, tokens = codes.shape[-4:-1]
    if grouped:
        _check_replay_destination(out, codes, width, dtype, token_offset)
    else:
        out = codes.new_empty((*codes.shape[:-1], width), dtype=dtype)
    if not codes.numel():
        return out
    nrows = codes.numel() // codes.shape[-1]
    args = (
        codes, mean, scale, step, book, signs, out, width, bits, tokens, width.bit_length() - 1,
        batch * heads if grouped else 0, out.shape[-2], token_offset,
    )
    with torch.cuda.device(codes.device):
        if tiled:
            # Amortize CTA overhead across adjacent token rows.
            rows = min(16, 1024 // width)
            warps = 2 if width >= 128 else 4
            _replay_tile_kernel[((nrows + rows - 1) // rows,)](
                *args, nrows, rows, num_warps=warps, enable_fp_fusion=False,
            )
        else:
            _replay_kernel[(nrows,)](*args, enable_fp_fusion=False)
    return out


if tl is not None:

    @jit
    def _maximum_propagating_nan(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @jit
    def _center_block(
        X, MEAN, RESIDUAL, NORMALIZED, PACKED_MEAN, STEP, SCALE, RHO,
        D: tl.constexpr, T: tl.constexpr,
    ):
        head = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, D)
        mean = tl.load(MEAN + head * D + col)
        maximum = tl.reduce(tl.abs(mean), 0, _maximum_propagating_nan)
        step = (maximum * (1.0 / 7.0)).to(tl.bfloat16)
        step = tl.where(
            (maximum > 0.0) & (step.to(tl.float32) == 0.0),
            9.183549615799121e-41,
            step.to(tl.float32),
        ).to(tl.bfloat16)
        step_float = step.to(tl.float32)
        denominator = tl.where(step_float == 0.0, 1.0, step_float)
        level = tl.where(
            step_float == 0.0,
            0.0,
            tl.clamp(
                libdevice.nearbyint(tl.div_rn(mean, denominator)),
                -8.0, 7.0, propagate_nan=tl.PropagateNan.ALL,
            ),
        )
        # Torch casts a NaN level to INT64_MIN, whose low nibble is zero.
        codes = tl.where(libdevice.isnan(level), 0.0, level).to(tl.int32) + 8
        lo, hi = tl.split(tl.reshape(codes, (D // 2, 2)))
        tl.store(PACKED_MEAN + head * (D // 2) + tl.arange(0, D // 2), lo | (hi << 4))
        tl.store(STEP + head, step)
        offset = (head * T + tl.arange(0, T))[:, None] * D + col[None, :]
        residual = tl.load(X + offset) - (level * step_float)[None, :]
        tl.store(RESIDUAL + offset, residual)
        centered = residual - tl.sum(residual, 1)[:, None] * (1.0 / D)
        variance = tl.sum(centered * centered, 1) * (1.0 / D)
        rho = tl.sqrt_rn(variance)
        tl.store(RHO + head * T + tl.arange(0, T), rho)
        safe_rho = tl.where(rho == 0.0, 1.0, rho)
        regular = tl.div_rn(2.0 * residual, safe_rho[:, None])
        regular_scale = rho * 0.5
        peak = tl.max(tl.abs(residual), 1)
        safe_peak = tl.where(peak == 0.0, 1.0, peak)
        bounded = tl.div_rn(residual, safe_peak[:, None])
        centered_bounded = bounded - tl.sum(bounded, 1)[:, None] * (1.0 / D)
        bounded_rho = tl.sqrt_rn(tl.sum(centered_bounded * centered_bounded, 1) * (1.0 / D))
        safe_bounded_rho = tl.where(bounded_rho == 0.0, 1.0, bounded_rho)
        bounded_normalized = tl.div_rn(2.0 * bounded, safe_bounded_rho[:, None])
        bounded_scale = (bounded_rho * 0.5) * peak
        overflow = tl.abs(rho) > 3.4028234663852886e38
        normalized = tl.where(overflow[:, None], bounded_normalized, regular)
        scale = tl.where(overflow, bounded_scale, regular_scale)
        tl.store(NORMALIZED + offset, normalized)
        tl.store(SCALE + head * T + tl.arange(0, T), scale)

    @jit(do_not_specialize=["ROW_BASE"])
    def _fit_scale_block(
        NORMALIZED, CODES, BOOK, SCALE, ROW_BASE,
        D: tl.constexpr, B: tl.constexpr, OFFSET_SCALE: tl.constexpr,
    ):
        # Least-squares value scale for one 16-token block row:
        # s = scale * (n . c) / (c . c) with r = scale * n and c = book[code].
        row = tl.program_id(0)
        out_row = row + ROW_BASE if OFFSET_SCALE else row
        col = tl.arange(0, D)
        nbytes: tl.constexpr = D * B // 8
        byte = col * B // 8
        shift = col * B % 8
        base = CODES + out_row.to(tl.int64) * nbytes
        window = tl.load(base + byte).to(tl.int32)
        window |= tl.load(base + (byte + 1) % nbytes).to(tl.int32) << 8
        if B == 3:
            extra = tl.load(base + (byte + 2) % nbytes, shift == 7, 0)
            window |= extra.to(tl.int32) << 16
        code = (window >> shift) & 1023
        value = tl.load(BOOK + code)
        normalized = tl.load(NORMALIZED + row.to(tl.int64) * D + col)
        numerator = tl.sum(normalized * value, 0)
        denominator = tl.sum(value * value, 0)
        scale = tl.load(SCALE + out_row)
        fitted = tl.where(denominator > 0, scale * numerator / tl.maximum(denominator, 1e-30), scale)
        tl.store(SCALE + out_row, tl.maximum(fitted, 0.0))

    @jit(do_not_specialize=["OUT_ROW_BASE", "OUT_HEAD_BASE"])
    def _center_encode_block(
        X, MEAN, NORMALIZED, PACKED_MEAN, STEP, SCALE, BOOK, BACK, OUT,
        OUT_ROW_BASE, OUT_HEAD_BASE, OFFSET_OUTPUT: tl.constexpr,
        D: tl.constexpr, T: tl.constexpr, B: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = row // T
        out_row = row + OUT_ROW_BASE if OFFSET_OUTPUT else row
        out_head = head + OUT_HEAD_BASE if OFFSET_OUTPUT else head
        col = tl.arange(0, D)
        mean = tl.load(MEAN + head * D + col)
        maximum = tl.reduce(tl.abs(mean), 0, _maximum_propagating_nan)
        step = (maximum * (1.0 / 7.0)).to(tl.bfloat16)
        step = tl.where(
            (maximum > 0.0) & (step.to(tl.float32) == 0.0),
            9.183549615799121e-41,
            step.to(tl.float32),
        ).to(tl.bfloat16)
        step_float = step.to(tl.float32)
        denominator = tl.where(step_float == 0.0, 1.0, step_float)
        level = tl.where(
            step_float == 0.0,
            0.0,
            tl.clamp(
                libdevice.nearbyint(tl.div_rn(mean, denominator)),
                -8.0, 7.0, propagate_nan=tl.PropagateNan.ALL,
            ),
        )
        codes = tl.where(libdevice.isnan(level), 0.0, level).to(tl.int32) + 8
        if row % T == 0:
            lo, hi = tl.split(tl.reshape(codes, (D // 2, 2)))
            tl.store(PACKED_MEAN + out_head * (D // 2) + tl.arange(0, D // 2), lo | (hi << 4))
            tl.store(STEP + out_head, step)
        offset = row.to(tl.int64) * D + col
        residual = tl.load(X + offset) - level * step_float
        centered = residual - tl.sum(residual, 0) * (1.0 / D)
        variance = tl.sum(centered * centered, 0) * (1.0 / D)
        rho = tl.sqrt_rn(variance)
        safe_rho = tl.where(rho == 0.0, 1.0, rho)
        regular = tl.div_rn(2.0 * residual, safe_rho)
        regular_scale = rho * 0.5
        peak = tl.max(tl.abs(residual), 0)
        safe_peak = tl.where(peak == 0.0, 1.0, peak)
        bounded = tl.div_rn(residual, safe_peak)
        centered_bounded = bounded - tl.sum(bounded, 0) * (1.0 / D)
        bounded_rho = tl.sqrt_rn(tl.sum(centered_bounded * centered_bounded, 0) * (1.0 / D))
        safe_bounded_rho = tl.where(bounded_rho == 0.0, 1.0, bounded_rho)
        bounded_normalized = tl.div_rn(2.0 * bounded, safe_bounded_rho)
        bounded_scale = (bounded_rho * 0.5) * peak
        overflow = tl.abs(rho) > 3.4028234663852886e38
        normalized = tl.where(overflow, bounded_normalized, regular)
        scale = tl.where(overflow, bounded_scale, regular_scale)
        tl.store(NORMALIZED + offset, normalized)
        tl.store(SCALE + out_row, scale)
        tl.debug_barrier()
        _encode_row(NORMALIZED, BOOK, BACK, OUT, row, out_row, D, B)

    @jit(do_not_specialize=["OUT_ROW_BASE", "OUT_HEAD_BASE"])
    def _center_encode_pair_block(
        XK, XV, MEANK, MEANV, NORMALIZEDK, NORMALIZEDV,
        PACKED_MEANK, PACKED_MEANV, STEPK, STEPV, SCALEK, SCALEV,
        BOOK, BACKK, BACKV, OUTK, OUTV, OUT_ROW_BASE, OUT_HEAD_BASE,
        OFFSET_OUTPUT: tl.constexpr,
        D: tl.constexpr, T: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    ):
        row = tl.program_id(0)
        which = tl.program_id(1)
        head = row // T
        out_row = row + OUT_ROW_BASE if OFFSET_OUTPUT else row
        out_head = head + OUT_HEAD_BASE if OFFSET_OUTPUT else head
        col = tl.arange(0, D)
        if which == 0:
            mean = tl.load(MEANK + head * D + col)
        else:
            mean = tl.load(MEANV + head * D + col)
        maximum = tl.reduce(tl.abs(mean), 0, _maximum_propagating_nan)
        step = (maximum * (1.0 / 7.0)).to(tl.bfloat16)
        step = tl.where(
            (maximum > 0.0) & (step.to(tl.float32) == 0.0),
            9.183549615799121e-41,
            step.to(tl.float32),
        ).to(tl.bfloat16)
        step_float = step.to(tl.float32)
        denominator = tl.where(step_float == 0.0, 1.0, step_float)
        level = tl.where(
            step_float == 0.0,
            0.0,
            tl.clamp(
                libdevice.nearbyint(tl.div_rn(mean, denominator)),
                -8.0, 7.0, propagate_nan=tl.PropagateNan.ALL,
            ),
        )
        codes = tl.where(libdevice.isnan(level), 0.0, level).to(tl.int32) + 8
        if row % T == 0:
            lo, hi = tl.split(tl.reshape(codes, (D // 2, 2)))
            packed = lo | (hi << 4)
            if which == 0:
                tl.store(PACKED_MEANK + out_head * (D // 2) + tl.arange(0, D // 2), packed)
                tl.store(STEPK + out_head, step)
            else:
                tl.store(PACKED_MEANV + out_head * (D // 2) + tl.arange(0, D // 2), packed)
                tl.store(STEPV + out_head, step)
        offset = row.to(tl.int64) * D + col
        if which == 0:
            residual = tl.load(XK + offset) - level * step_float
        else:
            residual = tl.load(XV + offset) - level * step_float
        centered = residual - tl.sum(residual, 0) * (1.0 / D)
        variance = tl.sum(centered * centered, 0) * (1.0 / D)
        rho = tl.sqrt_rn(variance)
        safe_rho = tl.where(rho == 0.0, 1.0, rho)
        regular = tl.div_rn(2.0 * residual, safe_rho)
        regular_scale = rho * 0.5
        peak = tl.max(tl.abs(residual), 0)
        safe_peak = tl.where(peak == 0.0, 1.0, peak)
        bounded = tl.div_rn(residual, safe_peak)
        centered_bounded = bounded - tl.sum(bounded, 0) * (1.0 / D)
        bounded_rho = tl.sqrt_rn(tl.sum(centered_bounded * centered_bounded, 0) * (1.0 / D))
        safe_bounded_rho = tl.where(bounded_rho == 0.0, 1.0, bounded_rho)
        bounded_normalized = tl.div_rn(2.0 * bounded, safe_bounded_rho)
        bounded_scale = (bounded_rho * 0.5) * peak
        overflow = tl.abs(rho) > 3.4028234663852886e38
        normalized = tl.where(overflow, bounded_normalized, regular)
        scale = tl.where(overflow, bounded_scale, regular_scale)
        if which == 0:
            tl.store(NORMALIZEDK + offset, normalized)
            tl.store(SCALEK + out_row, scale)
            tl.debug_barrier()
            _encode_row(NORMALIZEDK, BOOK, BACKK, OUTK, row, out_row, D, BK)
        else:
            tl.store(NORMALIZEDV + offset, normalized)
            tl.store(SCALEV + out_row, scale)
            tl.debug_barrier()
            _encode_row(NORMALIZEDV, BOOK, BACKV, OUTV, row, out_row, D, BV)

    @jit
    def _hadamard_vector(x, col, LOG_D: tl.constexpr):
        for stage in tl.static_range(LOG_D):
            stride = 1 << stage
            if len(x.shape) == 2:
                partner = tl.gather(x, tl.broadcast_to((col ^ stride)[None, :], x.shape), 1)
            else:
                partner = tl.gather(x, col ^ stride, 0)
            x = tl.where((col & stride) == 0, x + partner, partner - x)
        return x

    @jit
    def _rotate_vector(values, signs, col, LOG_D: tl.constexpr, INVERSE: tl.constexpr):
        values = values.to(tl.float32)
        if INVERSE:
            values *= signs
        values = _hadamard_vector(values, col, LOG_D) * ((1 << LOG_D) ** -0.5)
        if not INVERSE:
            values *= signs
        return values

    @jit
    def _rotate_rows(
        X, SIGNS, OUT, D: tl.constexpr, LOG_D: tl.constexpr, INVERSE: tl.constexpr,
        strides=(), HEADS: tl.constexpr = 0, TOKENS: tl.constexpr = 0,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, D)
        offset = row.to(tl.int64) * D + col
        if HEADS:
            batch = row.to(tl.int64) // (HEADS * TOKENS)
            head = row // TOKENS % HEADS
            token = row % TOKENS
            source = batch * strides[0] + head * strides[1] + token * strides[2] + col * strides[3]
        else:
            source = offset
        values = tl.load(X + source)
        signs = tl.load(SIGNS + col)
        values = _rotate_vector(values, signs, col, LOG_D, INVERSE)
        tl.store(OUT + offset, values)

    @jit
    def _rotate_pair_rows(
        XK, XV, SIGNS, OK, OV, D: tl.constexpr, LOG_D: tl.constexpr,
        strides=(), HEADS: tl.constexpr = 0, TOKENS: tl.constexpr = 0,
    ):
        row = tl.program_id(0)
        which = tl.program_id(1)
        col = tl.arange(0, D)
        offset = row.to(tl.int64) * D + col
        if HEADS:
            batch = row.to(tl.int64) // (HEADS * TOKENS)
            head = row // TOKENS % HEADS
            token = row % TOKENS
            source = batch * strides[0] + head * strides[1] + token * strides[2] + col * strides[3]
        else:
            source = offset
        signs = tl.load(SIGNS + col)
        if which == 0:
            values = _rotate_vector(tl.load(XK + source), signs, col, LOG_D, False)
            tl.store(OK + offset, values)
        else:
            values = _rotate_vector(tl.load(XV + source), signs, col, LOG_D, False)
            tl.store(OV + offset, values)

    @jit
    def _unseal_tile(
        CODES, MEANS, SCALES, STEPS, BOOK, record, token, col, valid,
        B: tl.constexpr, D: tl.constexpr, DIRECT_WORDS: tl.constexpr,
        STREAM: tl.constexpr, PIN_BOOK: tl.constexpr, STRIP: tl.constexpr,
    ):
        nbytes: tl.constexpr = B * D // 8
        if D >= 32 and (B == 2 or (B == 4 and STRIP <= 2)):
            # 32-bit words hold a whole number of 2/4-bit codes. Load each
            # word once and expand it in registers instead of gathering per
            # column. Short strips favor a second word load; longer two-bit
            # strips reuse the loaded words with a small gather.
            words: tl.constexpr = B * D // 32
            codes_per_word: tl.constexpr = 32 // B
            base = CODES.to(tl.pointer_type(tl.uint32)) + ((record * 16 + token) * words)[:, None]
            w = tl.arange(0, words)
            if STREAM:
                payload = tl.load(base + w[None, :], valid[:, None], 0, eviction_policy="evict_first")
            else:
                payload = tl.load(base + w[None, :], valid[:, None], 0)
            if B == 2 and STRIP > 2:
                following = tl.gather(
                    payload,
                    tl.broadcast_to(((w + 1) % words)[None, :], (token.shape[0], words)),
                    1,
                )
            else:
                if STREAM:
                    following = tl.load(
                        base + ((w + 1) % words)[None, :], valid[:, None], 0, eviction_policy="evict_first",
                    )
                else:
                    following = tl.load(base + ((w + 1) % words)[None, :], valid[:, None], 0)
            lo = tl.reshape(
                tl.broadcast_to(payload[:, :, None], (token.shape[0], words, codes_per_word)),
                (token.shape[0], D),
            )
            hi = tl.reshape(
                tl.broadcast_to(following[:, :, None], (token.shape[0], words, codes_per_word)),
                (token.shape[0], D),
            )
            shift = (col * B % 32)[None, :]
            window = tl.inline_asm_elementwise(
                "shf.r.wrap.b32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",
                args=[lo, hi, tl.broadcast_to(shift, lo.shape)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            code = window & 1023
        elif D >= 128 and B == 3 and DIRECT_WORDS:
            # A 3-bit row is D*3/32 words: D/32 groups of three words, each
            # holding 32 ten-bit windows. Expand the groups in registers
            # instead of gathering D columns from the loaded words.
            words: tl.constexpr = 3 * D // 32
            groups: tl.constexpr = D // 32
            base = CODES.to(tl.pointer_type(tl.uint32)) + ((record * 16 + token) * words)[:, None]
            g = tl.arange(0, groups)
            if STRIP <= 8:
                k = tl.arange(0, 4)
                index = g[:, None] * 3 + k[None, :]
                index = tl.where(index < words, index, 0)
                payload = tl.load(base[:, :, None] + index[None, :, :], valid[:, None, None], 0)
                pair0, pair1 = tl.split(tl.reshape(payload, (token.shape[0], groups, 2, 2)))
                w0, w2 = tl.split(pair0)
                w1, nw = tl.split(pair1)
            else:
                g_next = tl.where(g < groups - 1, g + 1, 0)
                w0 = tl.load(base + (g * 3)[None, :], valid[:, None], 0)
                w1 = tl.load(base + (g * 3 + 1)[None, :], valid[:, None], 0)
                w2 = tl.load(base + (g * 3 + 2)[None, :], valid[:, None], 0)
                nw = tl.load(base + (g_next * 3)[None, :], valid[:, None], 0)
            j = tl.arange(0, 32)
            widx = (j * 3 // 32)[None, None, :]
            shift = (j * 3 % 32)[None, None, :]
            w0 = tl.broadcast_to(w0[:, :, None], (token.shape[0], groups, 32))
            w1 = tl.broadcast_to(w1[:, :, None], (token.shape[0], groups, 32))
            w2 = tl.broadcast_to(w2[:, :, None], (token.shape[0], groups, 32))
            nw = tl.broadcast_to(nw[:, :, None], (token.shape[0], groups, 32))
            lo = tl.where(widx == 0, w0, tl.where(widx == 1, w1, w2))
            hi = tl.where(widx == 0, w1, tl.where(widx == 1, w2, nw))
            window = tl.inline_asm_elementwise(
                "shf.r.wrap.b32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",
                args=[lo, hi, tl.broadcast_to(shift, lo.shape)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            code = tl.reshape(window & 1023, (token.shape[0], D))
        elif D == 128 or (D >= 32 and B != 3):
            words: tl.constexpr = B * D // 32
            base = CODES.to(tl.pointer_type(tl.uint32)) + ((record * 16 + token) * words)[:, None]
            index = (col * B // 32)[None, :]
            next_word = tl.where(index + 1 < words, index + 1, 0) if B == 3 else (index + 1) % words
            shift = (col * B % 32)[None, :]
            if DIRECT_WORDS and D == 128:
                # Aligned word loads let adjacent channels share transactions.
                if STREAM:
                    lo = tl.load(base + index, valid[:, None], 0, eviction_policy="evict_first")
                    hi = tl.load(base + next_word, valid[:, None] & (shift > 22), 0, eviction_policy="evict_first")
                else:
                    lo = tl.load(base + index, valid[:, None], 0)
                    hi = tl.load(base + next_word, valid[:, None] & (shift > 22), 0)
            else:
                # A 128-wide 3-bit row has 12 words. Mask the four extra
                # lanes needed to make its gather tile a power of two.
                lanes: tl.constexpr = 16 if B == 3 else words
                w = tl.arange(0, lanes)
                if STREAM:
                    payload = tl.load(base + w[None, :], valid[:, None] & (w[None, :] < words), 0, eviction_policy="evict_first")
                else:
                    payload = tl.load(base + w[None, :], valid[:, None] & (w[None, :] < words), 0)
                lo = tl.gather(payload, tl.broadcast_to(index, (token.shape[0], D)), 1)
                hi = tl.gather(payload, tl.broadcast_to(next_word, (token.shape[0], D)), 1)
            if D == 128:
                # One funnel shift handles both in-word and wrapped windows.
                window = tl.inline_asm_elementwise(
                    "shf.r.wrap.b32 $0, $1, $2, $3;",
                    constraints="=r,r,r,r",
                    args=[lo, hi, tl.broadcast_to(shift, lo.shape)],
                    dtype=tl.uint32,
                    is_pure=True,
                    pack=1,
                )
            else:
                window = (lo >> shift) | tl.where(shift > 22, hi << ((32 - shift) % 32), 0)
            code = window & 1023
        else:
            byte = col * B // 8
            shift = (col * B % 8)[None, :]
            codes = CODES + ((record * 16 + token) * nbytes)[:, None]
            lo = tl.load(codes + byte[None, :], valid[:, None], 0).to(tl.int32)
            hi = tl.load(codes + ((byte + 1) % nbytes)[None, :], valid[:, None], 0).to(tl.int32)
            word = lo | (hi << 8)
            if B == 3:
                extra = tl.load(codes + ((byte + 2) % nbytes)[None, :], valid[:, None] & (shift == 7), 0)
                word |= extra.to(tl.int32) << 16
            code = (word >> shift) & 1023
        mean = tl.load(MEANS + (record * (D // 2))[:, None] + (col // 2)[None, :], valid[:, None], 0)
        level = ((mean.to(tl.int32) >> ((col % 2) * 4)[None, :]) & 15) - 8
        scale = tl.load(SCALES + record * 16 + token, valid, 0).to(tl.float32)
        step = tl.load(STEPS + record, valid, 0).to(tl.float32)
        if PIN_BOOK:
            decoded = tl.load(BOOK + code, eviction_policy="evict_last").to(tl.float32)
        else:
            decoded = tl.load(BOOK + code).to(tl.float32)
        return decoded * scale[:, None] + level * step[:, None]

    @jit
    def _round_tf32(x):
        # Triton's single-term TF32 dot otherwise truncates FP32 operands.
        return tl.inline_asm_elementwise(
            "cvt.rna.tf32.f32 $0, $1;",
            constraints="=r,f",
            args=[x],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.float32, bitcast=True)

    @jit
    def _attention_tile(
        SK,
        SV,
        TK,
        TV,
        KC,
        KM,
        KS,
        KT,
        VC,
        VM,
        VS,
        VT,
        BOOK,
        MASK,
        q,
        qrow,
        kvrow,
        split,
        sub,
        lane,
        col,
        blocks,
        tail,
        tail_stride,
        BH: tl.constexpr,
        QH: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        KB: tl.constexpr,
        VB: tl.constexpr,
        SM_B,
        SM_H,
        SM_T,
        MASK_KIND: tl.constexpr,
        SCALE: tl.constexpr,
        T: tl.constexpr,
        G: tl.constexpr,
        STRIP: tl.constexpr,
        QTYPE: tl.constexpr,
        WIDE_DOT: tl.constexpr,
        APPEND,
    ):
        if G > 1:
            g = tl.arange(0, G)
        if split < 128 // T:
            pos = split * T + lane
            valid = pos < 128
            offset = ((kvrow.to(tl.int64) * 128 + pos) * D)[:, None] + col[None, :]
            k = tl.load(SK + offset).to(tl.float32)
            v = tl.load(SV + offset).to(tl.float32)
        elif split < 384 // T:
            t = (split - 128 // T) * T + lane
            valid = t < tail
            pos = 128 + blocks * 16 + t
            offset = (kvrow.to(tl.int64) * tail_stride + t * D)[:, None] + col[None, :]
            if len(APPEND):
                if len(APPEND) == 2:
                    new_k, new_v = APPEND
                    out_k = TK
                    out_v = TV
                    IN_PLACE = True
                    SHIFT = 0
                    OUT_STRIDE = tail_stride
                elif len(APPEND) == 7:
                    new_k, new_v, out_k, out_v, IN_PLACE, SHIFT, OUT_STRIDE = APPEND
                else:
                    new_k, new_v, out_k, out_v, IN_PLACE, SHIFT, OUT_STRIDE, kb, kh, kd, vb, vh, vd = APPEND
                old = t < tail - 1
                added = (t == tail - 1)[:, None]
                k = tl.load(TK + offset + SHIFT * D, old[:, None], 0)
                v = tl.load(TV + offset + SHIFT * D, old[:, None], 0)
                if (split - 128 // T) == (tail - 1) // T:
                    if len(APPEND) != 13:
                        key = tl.load(new_k + kvrow.to(tl.int64) * D + col)
                        value = tl.load(new_v + kvrow.to(tl.int64) * D + col)
                    else:
                        batch = (kvrow // (QH // GROUP)).to(tl.int64)
                        head = (kvrow % (QH // GROUP)).to(tl.int64)
                        key = tl.load(new_k + batch * kb + head * kh + col * kd)
                        value = tl.load(new_v + batch * vb + head * vh + col * vd)
                    k = tl.where(added, key[None, :], k)
                    v = tl.where(added, value[None, :], v)
                    if IN_PLACE:
                        dest = kvrow.to(tl.int64) * OUT_STRIDE + (tail - 1) * D + col
                        tl.store(out_k + dest, key)
                        tl.store(out_v + dest, value)
                if not IN_PLACE:
                    dest = (kvrow.to(tl.int64) * OUT_STRIDE + t * D)[:, None] + col[None, :]
                    tl.store(out_k + dest, k, valid[:, None])
                    tl.store(out_v + dest, v, valid[:, None])
            else:
                k = tl.load(TK + offset, valid[:, None], 0)
                v = tl.load(TV + offset, valid[:, None], 0)
            k = k.to(tl.float32)
            v = v.to(tl.float32)
        else:
            t = ((split - 384 // T) * STRIP + sub) * T + lane
            pos = 128 + t
            valid = t < blocks * 16
            record = (t // 16).to(tl.int64) * BH + kvrow
            # Two-bit values gather their 2-bit words; the mixed 4/2 tile
            # pays for fewer aligned word transactions than direct loads.
            # A 4/2 key tile gathers as well, while the balanced 2/2 tile
            # prefers direct loads at long context because each split has
            # half as many packed tiles to decode.
            # Keep the shared codebook hot in cache, and mark the 2/2 code
            # stream as single-use. Both hints were measured across all nine
            # presets; other widths regress when the stream hint is applied.
            stream = KB == 2 and VB == 2
            pin_book = KB == 2 or VB == 2
            k = _unseal_tile(
                KC, KM, KS, KT, BOOK, record, t % 16, col, valid, KB, D,
                # Three-bit keys expand faster than gathering their windows,
                # except at 64 dimensions and with four-bit values at wider
                # heads, where the key expansion spills.
                KB == 4 or (
                    KB == 3 and D >= 128 and (D == 128 or VB != 4)
                ),
                stream, pin_book, STRIP,
            )
            # Three-bit value expansion wins at every strip for K3V3 and wide
            # heads, through strip 8 for K2V3 at 128 dimensions, and on short
            # strips for K4V3.
            v = _unseal_tile(
                VC, VM, VS, VT, BOOK, record, t % 16, col, valid, VB, D,
                VB == 4 or (
                    VB == 3
                    and D >= 128
                    and (
                        D >= 256
                        or KB == 3
                        or STRIP <= 2
                        or (KB == 2 and STRIP <= 8)
                    )
                ),
                stream, pin_book, STRIP,
            )
        if WIDE_DOT:
            score = tl.dot(q, tl.trans(_round_tf32(k)), input_precision="tf32") * SCALE
        elif G > 1:
            score = tl.dot(q.to(QTYPE), tl.trans(k.to(QTYPE))) * SCALE
        else:
            score = tl.sum(k * q[None, :], 1) * SCALE
        if MASK_KIND:
            head_offset = (qrow // QH).to(tl.int64) * SM_B + (qrow % QH).to(tl.int64) * SM_H
            if G > 1:
                mask = tl.load(
                    MASK + head_offset[:, None] + pos.to(tl.int64)[None, :] * SM_T,
                    (g[:, None] < GROUP) & valid[None, :],
                    0,
                )
            else:
                mask = tl.load(MASK + head_offset + pos.to(tl.int64) * SM_T, valid, 0)
            if MASK_KIND == 1:
                valid = valid & mask
            else:
                score += mask.to(tl.float32)
        score = tl.where(valid, score, -float("inf"))
        if G > 1:
            m = tl.max(score, 1)
            p = tl.exp(score - tl.where(m == -float("inf"), 0.0, m)[:, None])
            total = tl.sum(p, 1)
            if WIDE_DOT:
                accum = tl.dot(_round_tf32(p), _round_tf32(v), input_precision="tf32")
            else:
                accum = tl.dot(p.to(QTYPE), v.to(QTYPE))
        else:
            m = tl.max(score, 0)
            p = tl.exp(score - tl.where(m == -float("inf"), 0.0, m))
            total = tl.sum(p, 0)
            accum = tl.sum(p[:, None] * v, 0)
        return m, total, accum

    @jit
    def _attention_split_body(
        Q,
        QR,
        SK,
        SV,
        TK,
        TV,
        KC,
        KM,
        KS,
        KT,
        VC,
        VM,
        VS,
        VT,
        BOOK,
        SIGNS,
        MASK,
        PART,
        LSE,
        blocks,
        tail,
        tail_stride,
        BH: tl.constexpr,
        QH: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        LOG_D: tl.constexpr,
        KB: tl.constexpr,
        VB: tl.constexpr,
        SM_B,
        SM_H,
        SM_T,
        MASK_KIND: tl.constexpr,
        SCALE: tl.constexpr,
        T: tl.constexpr,
        G: tl.constexpr,
        QUERY_ROTATED: tl.constexpr,
        ROTATED_OUTPUT: tl.constexpr,
        WIDE_DOT: tl.constexpr,
        STRIP: tl.constexpr,
        APPEND,
    ):
        split = tl.program_id(0)
        if G > 1:
            kvrow = tl.program_id(1)
            g = tl.arange(0, G)
            qrow = kvrow * GROUP + g
        else:
            qrow = tl.program_id(1)
            kvrow = qrow // GROUP
        col = tl.arange(0, D)
        lane = tl.arange(0, T)
        if G > 1:
            offsets = qrow.to(tl.int64)[:, None] * D + col[None, :]
            active = g[:, None] < GROUP
        else:
            offsets = qrow.to(tl.int64) * D + col
            active = True
        if QUERY_ROTATED and split >= 384 // T:
            q = tl.load(QR + offsets, active, 0).to(tl.float32)
        else:
            q = tl.load(Q + offsets, active, 0).to(tl.float32)
        if not QUERY_ROTATED and split >= 384 // T:
            q = _hadamard_vector(q, col, LOG_D) * (D**-0.5) * tl.load(SIGNS + col)
        if WIDE_DOT:
            q = _round_tf32(q)
        m, total, accum = _attention_tile(
            SK,
            SV,
            TK,
            TV,
            KC,
            KM,
            KS,
            KT,
            VC,
            VM,
            VS,
            VT,
            BOOK,
            MASK,
            q,
            qrow,
            kvrow,
            split,
            0,
            lane,
            col,
            blocks,
            tail,
            tail_stride,
            BH,
            QH,
            GROUP,
            D,
            KB,
            VB,
            SM_B,
            SM_H,
            SM_T,
            MASK_KIND,
            SCALE,
            T,
            G,
            STRIP,
            Q.dtype.element_ty,
            WIDE_DOT,
            APPEND,
        )
        if STRIP > 1 and split >= 384 // T:
            for sub in range(1, STRIP):
                tile_m, tile_sum, tile_v = _attention_tile(
                    SK,
                    SV,
                    TK,
                    TV,
                    KC,
                    KM,
                    KS,
                    KT,
                    VC,
                    VM,
                    VS,
                    VT,
                    BOOK,
                    MASK,
                    q,
                    qrow,
                    kvrow,
                    split,
                    sub,
                    lane,
                    col,
                    blocks,
                    tail,
                    tail_stride,
                    BH,
                    QH,
                    GROUP,
                    D,
                    KB,
                    VB,
                    SM_B,
                    SM_H,
                    SM_T,
                    MASK_KIND,
                    SCALE,
                    T,
                    G,
                    STRIP,
                    Q.dtype.element_ty,
                    WIDE_DOT,
                    APPEND,
                )
                maximum = tl.maximum(m, tile_m)
                safe = tl.where(maximum == -float("inf"), 0.0, maximum)
                old_weight = tl.exp(m - safe)
                new_weight = tl.exp(tile_m - safe)
                total = total * old_weight + tile_sum * new_weight
                if G > 1:
                    accum = accum * old_weight[:, None] + tile_v * new_weight[:, None]
                else:
                    accum = accum * old_weight + tile_v * new_weight
                m = maximum
        if ROTATED_OUTPUT:
            if split < 384 // T:
                accum = _hadamard_vector(accum, col, LOG_D) * (D**-0.5) * tl.load(SIGNS + col)
        elif split >= 384 // T:
            accum = _hadamard_vector(accum * tl.load(SIGNS + col), col, LOG_D) * (D**-0.5)
        out_row = qrow.to(tl.int64) * tl.num_programs(0) + split
        if G > 1:
            tl.store(PART + out_row[:, None] * D + col[None, :], accum, g[:, None] < GROUP)
            tl.store(LSE + 2 * out_row, m, g < GROUP)
            tl.store(LSE + 2 * out_row + 1, total, g < GROUP)
        else:
            tl.store(PART + out_row * D + col, accum)
            tl.store(LSE + 2 * out_row, m)
            tl.store(LSE + 2 * out_row + 1, total)

    @jit(do_not_specialize=["tail_stride", "blocks"])
    def _attention_split(
        Q,
        QR,
        SK,
        SV,
        TK,
        TV,
        KC,
        KM,
        KS,
        KT,
        VC,
        VM,
        VS,
        VT,
        BOOK,
        SIGNS,
        MASK,
        PART,
        LSE,
        blocks,
        tail,
        tail_stride,
        BH: tl.constexpr,
        QH: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        LOG_D: tl.constexpr,
        KB: tl.constexpr,
        VB: tl.constexpr,
        SM_B,
        SM_H,
        SM_T,
        MASK_KIND: tl.constexpr,
        SCALE: tl.constexpr,
        T: tl.constexpr,
        G: tl.constexpr,
        QUERY_ROTATED: tl.constexpr,
        ROTATED_OUTPUT: tl.constexpr,
        WIDE_DOT: tl.constexpr,
        STRIP: tl.constexpr,
        APPEND,
    ):
        _attention_split_body(
            Q, QR, SK, SV, TK, TV, KC, KM, KS, KT, VC, VM, VS, VT, BOOK, SIGNS,
            MASK, PART, LSE, blocks, tail, tail_stride,
            BH, QH, GROUP, D, LOG_D, KB, VB, SM_B, SM_H, SM_T,
            MASK_KIND, SCALE, T, G, QUERY_ROTATED, ROTATED_OUTPUT,
            WIDE_DOT, STRIP, APPEND,
        )

    @jit(do_not_specialize=["tail_stride", "blocks"])
    def _attention_split_nomask(
        Q,
        QR,
        SK,
        SV,
        TK,
        TV,
        KC,
        KM,
        KS,
        KT,
        VC,
        VM,
        VS,
        VT,
        BOOK,
        SIGNS,
        PART,
        LSE,
        blocks,
        tail,
        tail_stride,
        BH: tl.constexpr,
        QH: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        LOG_D: tl.constexpr,
        KB: tl.constexpr,
        VB: tl.constexpr,
        SCALE: tl.constexpr,
        T: tl.constexpr,
        G: tl.constexpr,
        QUERY_ROTATED: tl.constexpr,
        ROTATED_OUTPUT: tl.constexpr,
        WIDE_DOT: tl.constexpr,
        STRIP: tl.constexpr,
        APPEND,
    ):
        _attention_split_body(
            Q, QR, SK, SV, TK, TV, KC, KM, KS, KT, VC, VM, VS, VT, BOOK, SIGNS,
            Q, PART, LSE, blocks, tail, tail_stride,
            BH, QH, GROUP, D, LOG_D, KB, VB, 0, 0, 0,
            0, SCALE, T, G, QUERY_ROTATED, ROTATED_OUTPUT,
            WIDE_DOT, STRIP, APPEND,
        )

    @jit(do_not_specialize=["splits"])
    def _attention_merge(
        PART, LSE, OUT, SIGNS, splits, D: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
        LOG_D: tl.constexpr, ROTATE: tl.constexpr,
    ):
        qrow = tl.program_id(0)
        col = tl.program_id(1) * C + tl.arange(0, C)
        s = tl.arange(0, S)
        idx = qrow.to(tl.int64) * splits + s
        lse = tl.load(LSE + 2 * idx, s < splits, -float("inf"))
        mass = tl.load(LSE + 2 * idx + 1, s < splits, 0.0)
        m = tl.max(lse, 0)
        p = tl.exp(lse - tl.where(m == -float("inf"), 0.0, m))
        total = tl.sum(p * mass, 0)
        v = tl.load(PART + idx[:, None] * D + col[None, :], s[:, None] < splits, 0)
        out = tl.sum(v * p[:, None], 0) / tl.where(total > 0.0, total, 1.0)
        if ROTATE:
            out = _hadamard_vector(out * tl.load(SIGNS + col), col, LOG_D) * (D**-0.5)
        tl.store(OUT + qrow.to(tl.int64) * D + col, out)


def center_for_sealing(rotated, mean):
    tokens, width = rotated.shape[-2:]
    residual = torch.empty_like(rotated)
    normalized = torch.empty_like(rotated)
    packed_mean = mean.new_empty((*mean.shape[:-1], width // 2), dtype=torch.uint8)
    step = mean.new_empty((*mean.shape[:-1], 1), dtype=torch.bfloat16)
    rho = rotated.new_empty((*rotated.shape[:-1], 1))
    scale = rotated.new_empty((*rotated.shape[:-1], 1), dtype=torch.bfloat16)
    with torch.cuda.device(rotated.device):
        _center_block[(mean.numel() // width,)](
            rotated, mean, residual, normalized, packed_mean, step, scale, rho,
            width, tokens, enable_fp_fusion=False,
        )
    return normalized, residual, packed_mean, step, scale, rho


def _rotation_input(rows, tokens=None):
    layout = ()
    if rows.ndim == 4 and (not rows.is_contiguous() or (tokens is not None and tokens != rows.shape[2])):
        layout = (rows.stride(), rows.shape[1], rows.shape[2] if tokens is None else tokens)
    else:
        rows = rows.contiguous()
    return rows, layout


def rotate_for_sealing(rows, signs):
    width = rows.shape[-1]
    out = rows.new_empty(rows.shape, dtype=torch.float32)
    rows, layout = _rotation_input(rows)
    strides, heads, tokens = layout if layout else ((), 0, 0)
    device = rows.device.index
    with _device_context(device):
        _launch(
            _rotate_rows,
            (rows.numel() // width,),
            (rows, signs, out, width, width.bit_length() - 1, False, strides, heads, tokens),
            (
                "rotate",
                (_tensor_sig(rows), _tensor_sig(signs), (torch.float32, True)),
                width,
                width.bit_length() - 1,
                False,
                strides,
                heads,
                tokens,
            ),
            _current_stream(device),
            device,
        )
    return out


def rotate_pair_for_sealing(rows_k, rows_v, signs):
    """Rotate equal-shaped key and value rows in one paired launch."""
    out = rotate_pair_for_sealing_stacked(rows_k, rows_v, signs)
    return out[0], out[1]


def rotate_pair_for_sealing_stacked(
    rows_k, rows_v, signs, *, tokens=None, internal_aligned=False, pointer_cache=None,
):
    """Rotate keys and values into one buffer so a single mean covers both."""
    if rows_v.shape != rows_k.shape or rows_v.dtype != rows_k.dtype or rows_v.device != rows_k.device:
        raise ValueError("SealKV CUDA paired rotation requires matching key and value rows")
    if tokens is not None and (rows_k.ndim != 4 or not 0 < tokens <= rows_k.shape[-2]):
        raise ValueError("SealKV CUDA paired rotation tokens must fit the 4D row tensor")
    width = rows_k.shape[-1]
    out_shape = rows_k.shape if tokens is None else (*rows_k.shape[:-2], tokens, width)
    out = rows_k.new_empty((2, *out_shape), dtype=torch.float32)
    rows_k, layout_k = _rotation_input(rows_k, tokens)
    rows_v, layout_v = _rotation_input(rows_v, tokens)
    if layout_k != layout_v:
        raise ValueError("SealKV CUDA paired rotation requires matching row layouts")
    strides, heads, token_count = layout_k if layout_k else ((), 0, 0)
    device = rows_k.device.index
    log_dim = width.bit_length() - 1
    signature = (
        (
            (rows_k.dtype, True),
            (rows_v.dtype, True),
            (signs.dtype, True),
            (torch.float32, True),
            (torch.float32, True),
        )
        if internal_aligned
        else (
            _tensor_sig(rows_k),
            _tensor_sig(rows_v),
            _tensor_sig(signs),
            (torch.float32, True),
            (torch.float32, True),
        )
    )
    if pointer_cache is not None:
        rk_ptr, rv_ptr, signs_ptr = _cached_pointers(
            pointer_cache, 4, (rows_k, rows_v, signs),
        )
        out_ptr = out.data_ptr()
        out1_ptr = out_ptr + out[0].numel() * 4
        direct_args = (
            rk_ptr, rv_ptr, signs_ptr, out_ptr, out1_ptr,
            width, log_dim, strides, heads, token_count,
        )
    else:
        direct_args = None
    with _device_context(device):
        _launch(
            _rotate_pair_rows,
            (out.numel() // (2 * width), 2),
            (
                rows_k, rows_v, signs, out[0], out[1],
                width, log_dim, strides, heads, token_count,
            ),
            (
                "rotate_pair",
                signature,
                width,
                log_dim,
                strides,
                heads,
                token_count,
            ),
            _current_stream(device),
            device,
            direct_args=direct_args,
        )
    return out


def uses_grouped_tiles(query, heads):
    group = query.shape[1] // heads
    return query.dtype in (torch.bfloat16, torch.float16) and 1 < group <= 16 and query.shape[-1] >= 16


def _attention_strip(batch, qheads, dim, context, blocks, dtype, output_only, key_bits, value_bits):
    # More independent CTAs hide the two wider dots at batch one.
    if output_only and dtype == torch.bfloat16:
        return 1
    if qheads >= 16 and dim == 128:
        if context < 4096:
            # Short sequences are launch-bound: two packed tiles per split
            # halve the merge work while the batch fills the grid.
            return 2 if batch > 1 else 1
        if batch <= 32 and context >= 4096:
            # Short sequences are launch-bound. Longer sequences need enough
            # CTAs to hide the wider dots, while oversized strips duplicate
            # the shared sink and tail work.
            if context < 8192:
                if batch == 1:
                    return 1
                # Two tiles per split halves the merge work once the batch
                # itself supplies the parallelism; wide batches keep four so
                # the grid still has enough CTAs.
                return 2 if batch <= 6 else 4
            if batch == 1 and context < 12288:
                return 1
            if context >= 49152:
                # K4V2 spends more of each tile decoding K, so the long-context
                # schedule gives it more independent work than balanced widths.
                if batch <= 2:
                    return 16 if (key_bits, value_bits) == (4, 2) else 8
                return 32 if batch >= 8 else 16
            if context >= 24576:
                # Wide batches already fill the GPU; give each CTA a long run
                # of packed blocks instead of adding more splits.
                if batch >= 16:
                    return 32
                if batch > 1 and (key_bits, value_bits) == (4, 2):
                    return 16
                return 16 if batch >= 8 else 8
            if context >= 12288:
                return 16 if batch >= 16 else 4
            return 4
    return 4 if blocks >= 2048 else 1


_LAUNCH_CACHE = {}
_LAUNCH_CACHE_LIMIT = 256
_KERNEL_TOKENS = {}
_KERNEL_REFS = {}


def _launch_hook_active(hook):
    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    return calls is None or bool(calls)


def _direct_launch_ready():
    if _triton_knobs is None:
        return False
    runtime = _triton_knobs.runtime
    if runtime is None:
        return False
    hook = runtime.launch_enter_hook
    if hook is not None:
        calls = getattr(hook, "calls", None)
        if calls is None or calls:
            return False
    hook = runtime.launch_exit_hook
    if hook is not None:
        calls = getattr(hook, "calls", None)
        if calls is None or calls:
            return False
    return True


def _direct_launcher(compiled):
    # Triton's ``CompiledKernel.__getitem__`` runner re-checks hooks and builds
    # launch metadata for every call. Our kernels allocate no scratch and are
    # launched without active hooks, so keep the resolved launcher pieces and
    # call the C launcher directly. Any different Triton layout falls back to
    # the normal runner.
    try:
        run = compiled.run
        if (
            run.gsan_enabled
            or run.global_scratch_size
            or run.profile_scratch_size
        ):
            return None
        return (
            run.launch,
            compiled.function,
            compiled.packed_metadata,
            run.launch_cooperative_grid,
            run.launch_pdl,
            run.arg_annotations,
            run.kernel_signature,
        )
    except Exception:
        return None


def _specialization(value):
    # Triton specializes integer arguments that equal one or are divisible by
    # sixteen. Match that classification so a cached launch always uses the
    # same compiled specialization the regular JIT path would select.
    if value == 1:
        return 1
    if value % 16 == 0:
        return 16
    return 0


def _tensor_signature(tensors):
    return tuple([(tensor.dtype, tensor.data_ptr() & 15 == 0) for tensor in tensors])


def _tensor_sig(tensor):
    return (tensor.dtype, tensor.data_ptr() & 15 == 0)


_FLOAT32_ALIGNED = (torch.float32, True)
_FIT_SCALE_SIGNATURE = (
    (torch.float32, True),
    (torch.uint8, True),
    (torch.float32, True),
    (torch.bfloat16, True),
)
_ENCODE_SIGNATURE = (
    (torch.float32, True),
    (torch.float32, True),
    (torch.float32, True),
    (torch.uint8, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
    (torch.float32, True),
    (torch.uint8, True),
    (torch.uint8, True),
)
_ENCODE_PAIR_SIGNATURE = (
    (torch.float32, True),
    (torch.float32, True),
    (torch.float32, True),
    (torch.float32, True),
    (torch.float32, True),
    (torch.float32, True),
    (torch.uint8, True),
    (torch.uint8, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
    (torch.float32, True),
    (torch.uint8, True),
    (torch.uint8, True),
    (torch.uint8, True),
    (torch.uint8, True),
)
_ARENA_SIGNATURE = (
    (torch.uint8, True),
    (torch.uint8, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
    (torch.uint8, True),
    (torch.uint8, True),
    (torch.bfloat16, True),
    (torch.bfloat16, True),
)


def _current_stream(device):
    if _RAW_STREAM is not None:
        return _RAW_STREAM(device)
    return torch.cuda.current_stream(device).cuda_stream


def _launch(kernel, grid, args, key, stream, device, *, direct_ready=None, direct_args=None, **options):
    # Short-context decode is launch-bound, and Triton's per-call argument
    # binder costs more than the launch itself. Reuse the compiled runner for
    # the same specializations; ``key`` must cover every constexpr value and
    # runtime specialization class in ``args``.
    # A compiled kernel belongs to one Triton function and one device. Hash a
    # stable integer token instead of the JIT function, whose hash recomputes
    # the cache key on every launch.
    token = getattr(kernel, "_sealkv_token", None)
    if token is None:
        token = _KERNEL_TOKENS.get(id(kernel))
        if token is None:
            token = len(_KERNEL_REFS)
            _KERNEL_REFS[token] = kernel
            try:
                kernel._sealkv_token = token
            except AttributeError:
                _KERNEL_TOKENS[id(kernel)] = token
    cache_key = (token, device, tuple(sorted(options.items())), key) if options else (token, device, key)
    entry = _LAUNCH_CACHE.get(cache_key)
    if entry is None:
        try:
            compiled = kernel.warmup(*args, grid=grid, **options)
        except Exception:
            compiled = False
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_LIMIT:
            _LAUNCH_CACHE.clear()
        entry = (compiled, {}, None if compiled is False else _direct_launcher(compiled))
        _LAUNCH_CACHE[cache_key] = entry
    compiled, runners, direct = entry
    if compiled is False:
        return kernel[grid](*args, **options)
    grid_len = len(grid)
    grid_x = grid[0]
    grid_y = grid[1] if grid_len > 1 else 1
    grid_z = grid[2] if grid_len > 2 else 1
    if direct is not None and (direct_ready if direct_ready is not None else _direct_launch_ready()):
        launch, function, metadata, cooperative, pdl, annotations, signature = direct
        launch_args = args if direct_args is None else direct_args
        return launch(
            grid_x,
            grid_y,
            grid_z,
            stream,
            function,
            cooperative,
            pdl,
            metadata,
            None,
            None,
            None,
            None,
            None,
            annotations,
            signature,
            launch_args,
        )
    shape = (grid_x, grid_y, grid_z)
    runner = runners.get(shape)
    if runner is None:
        try:
            runner = compiled[shape]
        except Exception:
            _LAUNCH_CACHE[cache_key] = (False, {}, None)
            return kernel[grid](*args, **options)
        if len(runners) >= 32:
            runners.clear()
        runners[shape] = runner
    return runner(*args, stream=stream)


def _attention_plan(query, sink, blocks, kb, vb):
    """Cache the geometry-only part of the packed attention launch."""
    batch, qheads, _, dim = query.shape
    heads = sink["k"].shape[1]
    group = qheads // heads
    context = 384 + blocks * 16
    grouped = query.dtype in (torch.bfloat16, torch.float16) and 1 < group <= 16 and dim >= 16
    head_merge = grouped and dim == 128 and qheads >= 16
    output_only = head_merge and batch == 1 and 4096 <= context <= 6144
    strip = _attention_strip(batch, qheads, dim, context, blocks, query.dtype, output_only, kb, vb)
    splits = 6 + (blocks + 4 * strip - 1) // (4 * strip)
    rotated = context >= 8192 or (batch >= 8 and grouped and qheads >= 16 and dim == 128 and context >= 4096)
    merge_rotates = head_merge and splits <= 128 and (rotated or output_only)
    wide_dot = (rotated or merge_rotates) and grouped and query.dtype == torch.bfloat16
    rotation_dtype = torch.float32 if wide_dot else query.dtype
    log_dim = dim.bit_length() - 1
    split_width = 1 << (splits - 1).bit_length()
    columns = dim if merge_rotates else min(16, dim, 65536 // split_width)
    merged_sig = _FLOAT32_ALIGNED if rotated and not merge_rotates else (query.dtype, True)
    return (
        (batch, qheads, dim, query.dtype, blocks, kb, vb, heads),
        strip,
        splits,
        grouped,
        group,
        log_dim,
        rotation_dtype,
        wide_dot,
        rotated,
        merge_rotates,
        split_width,
        columns,
        merged_sig,
    )


def _packed_attention(
    query, sink, tail, arena, blocks, book, signs, kb, vb, mask, scale, *,
    workspace=None, strip=None, append=(), internal_aligned=False,
    tail_storage=None, tail_length=None, plan=None, pointer_cache=None,
):
    batch, qheads, _, dim = query.shape
    sink_k = sink["k"]
    sink_v = sink["v"]
    if tail_storage is not None:
        tail_k = tail_storage["k"]
        tail_v = tail_storage["v"]
    else:
        tail_k = tail["k"]
        tail_v = tail["v"]
    arena_k_codes = arena["k_codes"]
    arena_k_mean = arena["k_mean"]
    arena_k_scale = arena["k_scale"]
    arena_k_step = arena["k_step"]
    arena_v_codes = arena["v_codes"]
    arena_v_mean = arena["v_mean"]
    arena_v_scale = arena["v_scale"]
    arena_v_step = arena["v_step"]
    heads = sink_k.shape[1]
    group = qheads // heads
    if (
        plan is not None
        and mask is None
        and strip is None
        and plan[0] == (batch, qheads, dim, query.dtype, blocks, kb, vb, heads)
    ):
        (
            _,
            strip,
            splits,
            grouped,
            group,
            log_dim,
            rotation_dtype,
            wide_dot,
            rotated,
            merge_rotates,
            split_width,
            columns,
            merged_sig,
        ) = plan
        mask_kind = 0
        strides = (0, 0, 0)
        stride_specs = (16, 16, 16)
    else:
        context = 384 + blocks * 16
        grouped = query.dtype in (torch.bfloat16, torch.float16) and 1 < group <= 16 and dim >= 16
        head_merge = grouped and dim == 128 and qheads >= 16
        output_only = head_merge and batch == 1 and 4096 <= context <= 6144
        if strip is None:
            strip = _attention_strip(batch, qheads, dim, context, blocks, query.dtype, output_only, kb, vb)
        splits = 6 + (blocks + 4 * strip - 1) // (4 * strip)
        mask_kind = 0 if mask is None else (1 if mask.dtype == torch.bool else 2)
        strides = (
            (0, 0, 0)
            if mask is None
            else (mask.stride(0) if mask.shape[0] > 1 else 0, mask.stride(1) if mask.shape[1] > 1 else 0, mask.stride(-1))
        )
        rotated = context >= 8192 or (batch >= 8 and grouped and qheads >= 16 and dim == 128 and context >= 4096)
        merge_rotates = head_merge and splits <= 128 and (rotated or output_only)
        wide_dot = (rotated or merge_rotates) and grouped and query.dtype == torch.bfloat16
        rotation_dtype = torch.float32 if wide_dot else query.dtype
        log_dim = dim.bit_length() - 1
        split_width = 1 << (splits - 1).bit_length()
        columns = dim if merge_rotates else min(16, dim, 65536 // split_width)
        merged_sig = _FLOAT32_ALIGNED if rotated and not merge_rotates else (query.dtype, True)
        if mask is None:
            stride_specs = (16, 16, 16)
        else:
            stride_specs = tuple(_specialization(value) for value in strides)
    device = query.device.index
    current_device = _GET_DEVICE()
    device_context = torch.cuda.device(device) if current_device != device else _NULL_CONTEXT
    with device_context:
        stream = _current_stream(device)
        # Scratch is shared only by ordered launches on the owning stream.
        # During graph capture the graph allocator owns its scratch instead.
        reusable = workspace is not None and not _IS_CAPTURING()
        entries = batch * qheads * splits
        reused = (
            reusable
            and workspace
            and workspace[0] == stream
            and workspace[1].device == query.device
            and workspace[1].numel() >= entries * dim
            and workspace[2].numel() >= entries * 2
        )
        if reused:
            partials, lse = workspace[1], workspace[2]
        else:
            partials = query.new_empty(entries * dim, dtype=torch.float32)
            lse = query.new_empty(entries * 2, dtype=torch.float32)
        q = query.contiguous()
        out = torch.empty_like(q)
        # Early rotation creates values finer than the BF16 input grid. Keep
        # them through the grouped dots and round only the output to BF16.
        if rotated:
            qr = workspace[3] if reused and len(workspace) > 3 else None
            if (
                qr is None
                or qr.shape != q.shape
                or qr.dtype != rotation_dtype
                or qr.device != q.device
            ):
                qr = torch.empty_like(q, dtype=rotation_dtype)
                if reused:
                    if len(workspace) < 4:
                        workspace.extend([None] * (4 - len(workspace)))
                    workspace[3] = qr
            if merge_rotates:
                merged = out
            else:
                merged = workspace[4] if reused and len(workspace) > 4 else None
                if (
                    merged is None
                    or merged.shape != q.shape
                    or merged.dtype != torch.float32
                    or merged.device != q.device
                ):
                    merged = torch.empty_like(q, dtype=torch.float32)
                    if reused:
                        if len(workspace) < 5:
                            workspace.extend([None] * (5 - len(workspace)))
                        workspace[4] = merged
        else:
            qr = q
            merged = out
        if reusable and not reused:
            workspace[:] = (
                stream, partials, lse,
                qr if rotated else None,
                merged if rotated and not merge_rotates else None,
            )
        direct_ready = _direct_launch_ready()
        if direct_ready:
            q_ptr = q.data_ptr()
            q_sig = (q.dtype, q_ptr & 15 == 0)
        else:
            q_ptr = None
            q_sig = _tensor_sig(q)
        qr_sig = (rotation_dtype, True) if rotated else q_sig
        if internal_aligned:
            sink_k_sig = (sink_k.dtype, True)
            sink_v_sig = (sink_v.dtype, True)
            tail_k_sig = (tail_k.dtype, True)
            tail_v_sig = (tail_v.dtype, True)
            book_sig = (book.dtype, True)
            signs_sig = (signs.dtype, True)
        else:
            sink_k_sig = _tensor_sig(sink_k)
            sink_v_sig = _tensor_sig(sink_v)
            tail_k_sig = _tensor_sig(tail_k)
            tail_v_sig = _tensor_sig(tail_v)
            book_sig = _tensor_sig(book)
            signs_sig = _tensor_sig(signs)
        stable_ptrs = None
        tail_k_ptr = tail_v_ptr = None
        if direct_ready:
            cached = pointer_cache[0] if pointer_cache is not None else None
            if (
                cached is not None
                and cached[0] is arena_k_codes
                and cached[1] is arena_k_mean
                and cached[2] is arena_k_scale
                and cached[3] is arena_k_step
                and cached[4] is arena_v_codes
                and cached[5] is arena_v_mean
                and cached[6] is arena_v_scale
                and cached[7] is arena_v_step
                and cached[8] is sink_k
                and cached[9] is sink_v
                and cached[10] is book
                and cached[11] is signs
                and cached[12] is partials
                and cached[13] is lse
            ):
                stable_ptrs = pointer_cache[1]
            if stable_ptrs is None:
                stable_ptrs = (
                    arena_k_codes.data_ptr(),
                    arena_k_mean.data_ptr(),
                    arena_k_scale.data_ptr(),
                    arena_k_step.data_ptr(),
                    arena_v_codes.data_ptr(),
                    arena_v_mean.data_ptr(),
                    arena_v_scale.data_ptr(),
                    arena_v_step.data_ptr(),
                    sink_k.data_ptr(),
                    sink_v.data_ptr(),
                    book.data_ptr(),
                    signs.data_ptr(),
                    partials.data_ptr(),
                    lse.data_ptr(),
                )
                if pointer_cache is not None:
                    pointer_cache[0] = (
                        arena_k_codes,
                        arena_k_mean,
                        arena_k_scale,
                        arena_k_step,
                        arena_v_codes,
                        arena_v_mean,
                        arena_v_scale,
                        arena_v_step,
                        sink_k,
                        sink_v,
                        book,
                        signs,
                        partials,
                        lse,
                    )
                    pointer_cache[1] = stable_ptrs
            tail_cached = pointer_cache[2] if pointer_cache is not None else None
            if tail_cached is not None and tail_cached[0] is tail_k and tail_cached[1] is tail_v:
                tail_k_ptr, tail_v_ptr = tail_cached[2], tail_cached[3]
            else:
                tail_k_ptr = tail_k.data_ptr()
                tail_v_ptr = tail_v.data_ptr()
                if pointer_cache is not None:
                    pointer_cache[2] = (tail_k, tail_v, tail_k_ptr, tail_v_ptr)
            qr_ptr = qr.data_ptr() if rotated else q_ptr
            out_ptr = out.data_ptr()
        else:
            qr_ptr = out_ptr = None
        if rotated:
            _launch(
                _rotate_rows,
                (batch * qheads,),
                (q, signs, qr, dim, log_dim, False, (), 0, 0),
                ("rotate", (q_sig, signs_sig, qr_sig), dim, log_dim, False, (), 0, 0),
                stream,
                device,
                direct_ready=direct_ready,
                direct_args=(
                    (q_ptr, stable_ptrs[11], qr_ptr, dim, log_dim, False, (), 0, 0)
                    if stable_ptrs is not None
                    else None
                ),
            )
        tail_rows = tail_length if tail_length is not None else tail_k.shape[-2]
        append_len = len(append) if append else 0
        if append_len > 2:
            tail_len = tail_rows + 1 - append[5]
        elif append_len:
            tail_len = tail_rows + 1
        else:
            tail_len = tail_rows
        tail_stride = tail_k.stride(1)
        if append_len:
            if direct_ready:
                append_k_ptr = append[0].data_ptr()
                append_v_ptr = append[1].data_ptr()
                append_k_sig = (append[0].dtype, append_k_ptr & 15 == 0)
                append_v_sig = (append[1].dtype, append_v_ptr & 15 == 0)
            else:
                append_k_ptr = append_v_ptr = None
                append_k_sig = _tensor_sig(append[0])
                append_v_sig = _tensor_sig(append[1])
            if append_len == 2:
                append_sig = (append_k_sig, append_v_sig)
                append_spec = ()
            elif internal_aligned:
                append_sig = (
                    append_k_sig,
                    append_v_sig,
                    (append[2].dtype, True),
                    (append[3].dtype, True),
                )
            else:
                append_sig = (
                    append_k_sig,
                    append_v_sig,
                    _tensor_sig(append[2]),
                    _tensor_sig(append[3]),
                )
            if append_len > 2:
                append_rest = append[4:]
                if append_len == 7:
                    a0, a1, a2 = append_rest
                    append_spec = (
                        _specialization(a0) if type(a0) is int else a0,
                        _specialization(a1) if type(a1) is int else a1,
                        _specialization(a2) if type(a2) is int else a2,
                    )
                else:
                    append_spec = tuple(
                        _specialization(value) if type(value) is int else value
                        for value in append_rest
                    )
        else:
            append_sig = ()
            append_spec = ()
        append_ptr = ()
        if stable_ptrs is not None and append_len:
            if append_len == 2:
                append_ptr = (append_k_ptr, append_v_ptr)
            else:
                out_k_ptr = tail_k_ptr if append[2] is tail_k else append[2].data_ptr()
                out_v_ptr = tail_v_ptr if append[3] is tail_v else append[3].data_ptr()
                if append_len == 7:
                    append_ptr = (
                        append_k_ptr,
                        append_v_ptr,
                        out_k_ptr,
                        out_v_ptr,
                        append[4],
                        append[5],
                        append[6],
                    )
                else:
                    append_ptr = (
                        append_k_ptr,
                        append_v_ptr,
                        out_k_ptr,
                        out_v_ptr,
                        *append[4:],
                    )
        group_arg = 16 if grouped else 1
        if mask is None:
            split_signature = (
                q_sig,
                qr_sig,
                sink_k_sig,
                sink_v_sig,
                tail_k_sig,
                tail_v_sig,
                _ARENA_SIGNATURE,
                book_sig,
                signs_sig,
                _FLOAT32_ALIGNED,
                _FLOAT32_ALIGNED,
                *append_sig,
            )
            split_args = (
                q,
                qr,
                sink_k,
                sink_v,
                tail_k,
                tail_v,
                arena_k_codes,
                arena_k_mean,
                arena_k_scale,
                arena_k_step,
                arena_v_codes,
                arena_v_mean,
                arena_v_scale,
                arena_v_step,
                book,
                signs,
                partials,
                lse,
                blocks,
                tail_len,
                tail_stride,
                batch * heads,
                qheads,
                group,
                dim,
                log_dim,
                kb,
                vb,
                scale,
                64,
                group_arg,
                rotated,
                rotated or merge_rotates,
                wide_dot,
                strip,
                append,
            )
            split_ptr_args = None
            if stable_ptrs is not None:
                split_ptr_args = (
                    q_ptr,
                    qr_ptr,
                    stable_ptrs[8],
                    stable_ptrs[9],
                    tail_k_ptr,
                    tail_v_ptr,
                    stable_ptrs[0],
                    stable_ptrs[1],
                    stable_ptrs[2],
                    stable_ptrs[3],
                    stable_ptrs[4],
                    stable_ptrs[5],
                    stable_ptrs[6],
                    stable_ptrs[7],
                    stable_ptrs[10],
                    stable_ptrs[11],
                    stable_ptrs[12],
                    stable_ptrs[13],
                    blocks,
                    tail_len,
                    tail_stride,
                    batch * heads,
                    qheads,
                    group,
                    dim,
                    log_dim,
                    kb,
                    vb,
                    scale,
                    64,
                    group_arg,
                    rotated,
                    rotated or merge_rotates,
                    wide_dot,
                    strip,
                    append_ptr,
                )
            split_kernel = _attention_split_nomask
            split_key = (
                "split",
                split_signature,
                batch * heads,
                qheads,
                group,
                dim,
                log_dim,
                kb,
                vb,
                scale,
                64,
                group_arg,
                rotated,
                rotated or merge_rotates,
                wide_dot,
                strip,
                _specialization(tail_len),
                append_spec,
            )
        else:
            mask_sig = _tensor_sig(mask)
            split_signature = (
                q_sig,
                qr_sig,
                sink_k_sig,
                sink_v_sig,
                tail_k_sig,
                tail_v_sig,
                _ARENA_SIGNATURE,
                book_sig,
                signs_sig,
                mask_sig,
                _FLOAT32_ALIGNED,
                _FLOAT32_ALIGNED,
                *append_sig,
            )
            split_args = (
                q,
                qr,
                sink_k,
                sink_v,
                tail_k,
                tail_v,
                arena_k_codes,
                arena_k_mean,
                arena_k_scale,
                arena_k_step,
                arena_v_codes,
                arena_v_mean,
                arena_v_scale,
                arena_v_step,
                book,
                signs,
                mask,
                partials,
                lse,
                blocks,
                tail_len,
                tail_stride,
                batch * heads,
                qheads,
                group,
                dim,
                log_dim,
                kb,
                vb,
                *strides,
                mask_kind,
                scale,
                64,
                group_arg,
                rotated,
                rotated or merge_rotates,
                wide_dot,
                strip,
                append,
            )
            split_ptr_args = None
            if stable_ptrs is not None:
                split_ptr_args = (
                    q_ptr,
                    qr_ptr,
                    stable_ptrs[8],
                    stable_ptrs[9],
                    tail_k_ptr,
                    tail_v_ptr,
                    stable_ptrs[0],
                    stable_ptrs[1],
                    stable_ptrs[2],
                    stable_ptrs[3],
                    stable_ptrs[4],
                    stable_ptrs[5],
                    stable_ptrs[6],
                    stable_ptrs[7],
                    stable_ptrs[10],
                    stable_ptrs[11],
                    mask.data_ptr(),
                    stable_ptrs[12],
                    stable_ptrs[13],
                    blocks,
                    tail_len,
                    tail_stride,
                    batch * heads,
                    qheads,
                    group,
                    dim,
                    log_dim,
                    kb,
                    vb,
                    *strides,
                    mask_kind,
                    scale,
                    64,
                    group_arg,
                    rotated,
                    rotated or merge_rotates,
                    wide_dot,
                    strip,
                    append_ptr,
                )
            split_kernel = _attention_split
            split_key = (
                "split",
                split_signature,
                batch * heads,
                qheads,
                group,
                dim,
                log_dim,
                kb,
                vb,
                mask_kind,
                scale,
                64,
                group_arg,
                rotated,
                rotated or merge_rotates,
                wide_dot,
                strip,
                _specialization(tail_len),
                stride_specs[0],
                stride_specs[1],
                stride_specs[2],
                append_spec,
            )
        _launch(
            split_kernel,
            (splits, batch * (heads if grouped else qheads)),
            split_args,
            split_key,
            stream,
            device,
            direct_ready=direct_ready,
            direct_args=split_ptr_args,
        )
        if stable_ptrs is not None:
            merged_ptr = out_ptr if merged is out else merged.data_ptr()
            merge_ptr_args = (
                stable_ptrs[12],
                stable_ptrs[13],
                merged_ptr,
                stable_ptrs[11],
                splits,
                dim,
                split_width,
                columns,
                log_dim,
                merge_rotates,
            )
        else:
            merged_ptr = None
            merge_ptr_args = None
        _launch(
            _attention_merge,
            (batch * qheads, dim // columns),
            (partials, lse, merged, signs, splits, dim, split_width, columns, log_dim, merge_rotates),
            (
                "merge",
                (_FLOAT32_ALIGNED, _FLOAT32_ALIGNED, merged_sig, signs_sig),
                dim,
                split_width,
                columns,
                log_dim,
                merge_rotates,
            ),
            stream,
            device,
            direct_ready=direct_ready,
            direct_args=merge_ptr_args,
        )
        if rotated and not merge_rotates:
            _launch(
                _rotate_rows,
                (batch * qheads,),
                (merged, signs, out, dim, log_dim, True, (), 0, 0),
                ("rotate", (_FLOAT32_ALIGNED, signs_sig, (query.dtype, True)), dim, log_dim, True, (), 0, 0),
                stream,
                device,
                direct_ready=direct_ready,
                direct_args=(
                    (merged_ptr, stable_ptrs[11], out_ptr, dim, log_dim, True, (), 0, 0)
                    if stable_ptrs is not None
                    else None
                ),
            )
    return out
