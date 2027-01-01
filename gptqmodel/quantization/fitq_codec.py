# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ (Fewest-Instruction Trellis Quantization) codec.

Implements the decoding rules of the FITQ format specification v1.0
(https://github.com/Morrowmake/fitq, ``FORMAT.md``, Copyright 2026 Morrowmake,
CC BY 4.0; reference decoder Apache-2.0) and a trellis encoder written for
GPT-QModel. The format's own converter is not published, so the encoder here
is GPT-QModel's: a tail-biting beam search per ring.

Everything in this module is a portable Torch reference. The native CUDA/HIP
kernels in ``gptqmodel_ext/fitq`` must reproduce :func:`decode_rings` bit for
bit and are tested against it.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from ..utils.deterministic_order import deterministic_topk
from ..utils.hadamard_numerics import (
    butterfly_inplace,
    hadamard_autograd,
    row_scales,
)


_U32 = 0xFFFFFFFF

SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
SYAV_M = 0x87878787
SPLIT_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
SPLIT_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

TILE = 16
TILE_VALUES = TILE * TILE
VALUES_PER_STEP = 4


@dataclass(frozen=True)
class FITQCode:
    """Constants of one FITQ code type (FORMAT.md §6.1-§6.3)."""

    name: str
    bits: float
    L: int
    kS: int
    centre256: int
    # Split-trellis parameters; ``f_bits == 0`` for the monolithic SyAv family.
    kS_c: int = 0
    f_bits: int = 0
    is_q2: bool = False
    sc: int = 0
    delta: int = 0
    # The unit the FITQ converter writes at its default effort (§6.7). Any
    # positive fp32 unit is legal; GPT-QModel may refit it per record.
    default_unit: float = 1.0
    # Beam width ("keep") the spec lists for the default effort.
    default_keep: int = 128

    @property
    def split(self) -> bool:
        return self.f_bits > 0

    @property
    def centre(self) -> float:
        return self.centre256 / 256.0

    @property
    def trellis_kS(self) -> int:
        """Bits the trellis (coarse) stream advances per step."""
        return self.kS_c if self.split else self.kS

    @property
    def q_max(self) -> int:
        if not self.split:
            return 255
        coarse_max = 30 if self.is_q2 else 45
        return self.sc * coarse_max + self.delta * ((1 << self.f_bits) - 1)

    def words_per_ring(self, n_values: int) -> int:
        n_steps = n_values // VALUES_PER_STEP
        return -(-(n_steps * self.kS) // 32)

    def coarse_words(self, n_values: int) -> int:
        n_steps = n_values // VALUES_PER_STEP
        return -(-(n_steps * self.trellis_kS) // 32)

    @property
    def W(self) -> int:
        return self.words_per_ring(TILE_VALUES)


def _f32(bits: int) -> float:
    # Runs at import (CODES). Avoid torch: Transformers' AWQ loader imports this
    # module under torch.device("meta"), where Tensor.item() raises.
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & _U32))[0])


CODES: Dict[str, FITQCode] = {
    "t2": FITQCode("t2", 2.0, 32, 8, 32347, default_unit=_f32(0x3C99E99B), default_keep=2048),
    "t2p5": FITQCode("t2p5", 2.5, 32, 10, 32347, default_unit=_f32(0x3CA84241), default_keep=512),
    "t3": FITQCode("t3", 3.0, 32, 12, 32347, default_unit=_f32(0x3CAB35F1), default_keep=128),
    "t3p5": FITQCode(
        "t3p5", 3.5, 24, 14, 5376, kS_c=6, f_bits=2, is_q2=True, sc=1, delta=4,
        default_unit=_f32(0x3E14F4B8), default_keep=1024,
    ),
    "t4": FITQCode(
        "t4", 4.0, 32, 16, 7296, kS_c=8, f_bits=2, sc=1, delta=4,
        default_unit=_f32(0x3DF62ACF), default_keep=1024,
    ),
    "t5": FITQCode(
        "t5", 5.0, 32, 20, 29312, kS_c=8, f_bits=3, sc=4, delta=7,
        default_unit=_f32(0x3D073D59), default_keep=1024,
    ),
    "t6": FITQCode(
        "t6", 6.0, 32, 24, 28800, kS_c=8, f_bits=4, sc=4, delta=3,
        default_unit=_f32(0x3D16A4F8), default_keep=1024,
    ),
}

CODE_BY_BITS: Dict[float, str] = {code.bits: name for name, code in CODES.items()}


def get_code(name: str) -> FITQCode:
    try:
        return CODES[name]
    except KeyError as exc:
        raise ValueError(f"FITQ: unknown code type `{name}`; expected one of {sorted(CODES)}") from exc


# ---------------------------------------------------------------------------
# Value words
# ---------------------------------------------------------------------------

def _consts(values, device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device=device)


def syav_word(state: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """§6.2 value word for ``state`` (u32 in int64) at ``phase`` (= t mod 4)."""

    k = _consts(SYAV_K, state.device)[phase]
    r1 = (state * k) & _U32
    return ((r1 & SYAV_M) * 0x11 + r1) & _U32


def split_coarse(state: torch.Tensor, phase: torch.Tensor, is_q2: bool) -> torch.Tensor:
    """§6.3 coarse SWAR value (four byte lanes) for ``state`` at ``phase``."""

    a = (state * _consts(SPLIT_K0, state.device)[phase]) & _U32
    c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
    if not is_q2:
        b = (state * _consts(SPLIT_K1, state.device)[phase]) & _U32
        c = c + (b & 0x0F0F0F0F)
    return c


def word_bytes(word: torch.Tensor) -> torch.Tensor:
    """Split u32 value words ``[..., n]`` into bytes ``[..., 4n]`` (byte 0 first)."""

    shifts = torch.arange(0, 32, 8, device=word.device, dtype=torch.int64)
    return ((word.unsqueeze(-1) >> shifts) & 0xFF).reshape(*word.shape[:-1], -1)


# ---------------------------------------------------------------------------
# Bit streams
# ---------------------------------------------------------------------------

def _as_u32(words: torch.Tensor) -> torch.Tensor:
    if words.dtype == torch.int32:
        return words.to(torch.int64) & _U32
    if words.dtype == torch.int64:
        return words & _U32
    raise TypeError(f"FITQ: stream words must be int32 or int64, got {words.dtype}")


def _windows(words: torch.Tensor, n_bits: int, n_steps: int, step_bits: int, L: int) -> torch.Tensor:
    """L-bit tail-biting windows ending before bit ``(t+1)*step_bits`` (MSB-first)."""

    device = words.device
    x = torch.arange(n_bits, device=device)
    # Keep the bit and gather intermediates in int32. The lower 32 bits of
    # every word hold the stream, so an int64 input can be narrowed without
    # changing the extracted bits; this halves the decode scratch.
    bits = words.to(torch.int32)[:, x >> 5]
    bits.bitwise_right_shift_(31 - (x & 31))
    bits.bitwise_and_(1)
    t = torch.arange(n_steps, device=device).unsqueeze(1)
    i = torch.arange(L, device=device).unsqueeze(0)
    idx = torch.remainder((t + 1) * step_bits - L + i, n_bits)  # [n_steps, L]
    rows = bits.shape[0]
    low_bits = min(16, L)
    high_bits = L - low_bits
    gathered = bits.gather(1, idx.reshape(1, -1).expand(rows, -1)).view(rows, n_steps, L)

    def weights(width: int) -> torch.Tensor:
        return torch.bitwise_left_shift(
            torch.ones(width, dtype=torch.int32, device=device),
            torch.arange(width - 1, -1, -1, dtype=torch.int32, device=device),
        )

    # Split at 16 bits so each partial sum stays inside signed int32 and the
    # high half can be shifted into place without overflowing.
    low_part = gathered[..., high_bits:]
    low_part.mul_(weights(low_bits))
    value = low_part.sum(dim=-1, dtype=torch.int32)
    if high_bits:
        high_part = gathered[..., :high_bits]
        high_part.mul_(weights(high_bits))
        high = high_part.sum(dim=-1, dtype=torch.int32)
        value = (high << low_bits) | value
    return value.to(torch.int64) & _U32


def fine_words(fine: torch.Tensor, n_steps: int, f_bits: int) -> torch.Tensor:
    """§6.3 step 2: per-step planar fine words from the fine sub-stream ``[R, W_f]``."""

    t = torch.arange(n_steps, device=fine.device)
    if f_bits == 2:
        return (fine[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
    if f_bits == 4:
        return (fine[:, t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F
    if f_bits != 3:
        raise ValueError(f"FITQ: unsupported fine width {f_bits}")
    g = t >> 3
    s = t & 7
    u0 = fine[:, 3 * g]
    u1 = fine[:, 3 * g + 1]
    u2 = fine[:, 3 * g + 2]
    options = torch.stack(
        (
            u0 & 0x07070707,
            (u0 >> 3) & 0x07070707,
            u1 & 0x07070707,
            (u1 >> 3) & 0x07070707,
            u2 & 0x07070707,
            (u2 >> 3) & 0x07070707,
            ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404),
            ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606),
        ),
        dim=-1,
    )
    return options.gather(-1, s.view(1, -1, 1).expand(options.shape[0], -1, 1)).squeeze(-1)


def check_pad_bits(code: FITQCode, words: torch.Tensor, n_values: int) -> torch.Tensor:
    """Per-ring boolean: True where every pad bit of the ring is zero (§5.6, §6.3)."""

    words = _as_u32(words)
    n_steps = n_values // VALUES_PER_STEP
    stream_bits = n_steps * code.trellis_kS
    n_words = -(-stream_bits // 32)
    pad = 32 * n_words - stream_bits
    if pad == 0:
        return torch.ones(words.shape[0], dtype=torch.bool, device=words.device)
    return (words[:, n_words - 1] & ((1 << pad) - 1)) == 0


_DECODE_RING_SCRATCH_BYTES = 256 << 20
_ENCODE_RING_SCRATCH_BYTES = 128 << 20
# Bound the row/column working plane used by the FITQ rotations to 8 MiB.
# Each butterfly is independent per row, so chunking rows preserves the exact
# elementwise arithmetic and rounding while keeping the transient plane
# bounded independently of the matrix size.
_ROTATION_CHUNK_BYTES = 8 << 20


def _decode_ring_chunk(words: torch.Tensor, code: FITQCode, n_values: int) -> torch.Tensor:
    n_steps = n_values // VALUES_PER_STEP
    phase = torch.arange(n_steps, device=words.device) & 3
    if code.split:
        w_c = code.coarse_words(n_values)
        coarse_bits = n_steps * code.kS_c
        state = _windows(words[:, :w_c], coarse_bits, n_steps, code.kS_c, code.L)
        coarse = split_coarse(state, phase.unsqueeze(0), code.is_q2)
        fine = fine_words(words[:, w_c:], n_steps, code.f_bits)
        value = (code.sc * coarse + code.delta * fine) & _U32
    else:
        state = _windows(words, n_steps * code.kS, n_steps, code.kS, code.L)
        value = syav_word(state, phase.unsqueeze(0))
    return word_bytes(value).to(torch.uint8)


def decode_rings(words: torch.Tensor, code: FITQCode | str, n_values: int = TILE_VALUES) -> torch.Tensor:
    """Decode rings ``[R, words]`` to stored values ``q`` ``[R, n_values]`` (uint8).

    ``n_values`` is 256 for a packed tile and ``32*m`` for a ``packedrow``
    tail piece. Mirrors ``decode_ring`` of FORMAT.md §6.6. Rings are decoded
    in bounded chunks so the temporary bit-window buffers stay independent of
    the full layer tile.
    """

    code = get_code(code) if isinstance(code, str) else code
    if n_values <= 0 or n_values % 32:
        raise ValueError("FITQ: a ring holds a positive multiple of 32 values")
    words = _as_u32(words)
    if words.dim() != 2 or words.shape[1] != code.words_per_ring(n_values):
        raise ValueError(
            f"FITQ: `{code.name}` ring of {n_values} values needs {code.words_per_ring(n_values)} words"
        )
    n_steps = n_values // VALUES_PER_STEP
    n_bits = n_steps * code.trellis_kS
    # ``_windows`` holds the int32 bit array and the gathered int32 windows,
    # which it weights in place, then the uint8 value words. Size each chunk
    # so those temporaries stay within a fixed scratch budget instead of
    # scaling with the whole layer tile.
    per_ring_bytes = (
        4 * (n_bits + n_steps * (code.L + 1))
        + n_values
        + 256
    )
    ring_chunk = max(1, _DECODE_RING_SCRATCH_BYTES // per_ring_bytes)
    out = torch.empty((words.shape[0], n_values), dtype=torch.uint8, device=words.device)
    for start in range(0, words.shape[0], ring_chunk):
        stop = min(start + ring_chunk, words.shape[0])
        out[start:stop].copy_(_decode_ring_chunk(words[start:stop], code, n_values))
    return out


def _ring_values_owned(
    q: torch.Tensor, code: FITQCode | str, unit: float, s_row: torch.Tensor
) -> torch.Tensor:
    """``ring_values`` for a freshly decoded ``q``; folds every step in place."""

    code = get_code(code) if isinstance(code, str) else code
    centre = torch.tensor(code.centre, dtype=torch.float32, device=q.device)
    unit_t = torch.tensor(unit, dtype=torch.float32, device=q.device)
    value = q.to(torch.float32)
    value.sub_(centre)
    value.mul_(unit_t)
    value.mul_(s_row.to(torch.float32))
    return value


def ring_values(
    q: torch.Tensor, code: FITQCode | str, unit: float, s_row: torch.Tensor
) -> torch.Tensor:
    """§6.7: ``w = fl32(fl32(fl32(q) - c) * unit) * s_row`` with fp32 rounding per step.

    ``s_row`` (fp16 or fp32 holding fp16 values) broadcasts against ``q``.
    """

    code = get_code(code) if isinstance(code, str) else code
    centre = torch.tensor(code.centre, dtype=torch.float32, device=q.device)
    unit_t = torch.tensor(unit, dtype=torch.float32, device=q.device)
    value = (q.to(torch.float32) - centre) * unit_t
    return value * s_row.to(torch.float32)


# ---------------------------------------------------------------------------
# Packed matrices (§5.1)
# ---------------------------------------------------------------------------

def tiles_to_matrix(tiles: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """``[(rows/16)*(cols/16), 256]`` row-major tiles -> ``[rows, cols]``."""

    tr, tc = rows // TILE, columns // TILE
    return tiles.reshape(tr, tc, TILE, TILE).permute(0, 2, 1, 3).reshape(rows, columns)


def matrix_to_tiles(matrix: torch.Tensor) -> torch.Tensor:
    """``[rows, cols]`` -> ``[(rows/16)*(cols/16), 256]`` in row-major tile order."""

    rows, columns = matrix.shape
    tr, tc = rows // TILE, columns // TILE
    return matrix.reshape(tr, TILE, tc, TILE).permute(0, 2, 1, 3).reshape(tr * tc, TILE_VALUES)


def decode_packed_q(streams: torch.Tensor, code: FITQCode | str, rows: int, columns: int) -> torch.Tensor:
    """Decode a ``packed`` record's ``streams`` ``[tiles, W]`` to ``q`` ``[rows, cols]``."""

    q = decode_rings(streams, code, TILE_VALUES)
    return tiles_to_matrix(q, rows, columns)


def dequantize_rotated(
    streams: torch.Tensor,
    code: FITQCode | str,
    unit: float,
    s_row: torch.Tensor,
    rows: int,
    columns: int,
) -> torch.Tensor:
    """Rotated-basis weight ``W~`` ``[rows, cols]`` (fp32) of a packed record."""

    q = decode_packed_q(streams, code, rows, columns)
    return _ring_values_owned(q, code, unit, s_row.reshape(rows, 1))


def dequantize_rotated_rows(
    streams: torch.Tensor,
    code: FITQCode | str,
    unit: float,
    s_row: torch.Tensor,
    rows: int,
    columns: int,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Decode ``W~[row_start:row_end]`` from a packed record.

    Tile rows are contiguous in the stream, so a range that starts and ends on
    a ``TILE`` boundary decodes without materializing the full matrix. The
    caller can therefore keep only a bounded FP32 scratch tile alive.
    """

    if row_start < 0 or row_end > rows or row_start >= row_end:
        raise ValueError(f"FITQ: invalid row range [{row_start}, {row_end}) for {rows} rows")
    if row_start % TILE or row_end % TILE:
        raise ValueError(f"FITQ: row range [{row_start}, {row_end}) must align to the {TILE}-row tile")
    tiles_per_row = columns // TILE
    first = (row_start // TILE) * tiles_per_row
    last = (row_end // TILE) * tiles_per_row
    return dequantize_rotated(
        streams[first:last],
        code,
        unit,
        s_row[row_start:row_end],
        row_end - row_start,
        columns,
    )


# ---------------------------------------------------------------------------
# Rotation (§7)
# ---------------------------------------------------------------------------

def largest_pow2_divisor(n: int, cap: Optional[int] = None) -> int:
    b = n & -n
    if cap is not None:
        b = min(b, cap)
    return b


def hadamard_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Apply the orthonormal Sylvester Hadamard ``H_b`` to consecutive blocks of the last dim."""

    if block == 1:
        return x
    n = x.shape[-1]
    if n % block or block & (block - 1):
        raise ValueError(f"FITQ: Hadamard block {block} must be a power of two dividing {n}")
    shape = x.shape
    y = x.reshape(-1, n // block, block)
    if torch.is_grad_enabled() and x.requires_grad:
        return hadamard_autograd(y, block, False).reshape(shape)

    # One working copy plus a half-size butterfly temp replaces the three
    # full-size intermediates of the out-of-place path.
    pre, post = row_scales(y, block)
    work = y.clone()
    work.mul_(pre.unsqueeze(-1))
    butterfly_inplace(work, block)
    work.mul_(1.0 / math.sqrt(block))
    work.mul_(post.unsqueeze(-1))
    return work.reshape(shape)


def _hadamard_blocks_owned(x: torch.Tensor, block: int) -> torch.Tensor:
    """Apply ``hadamard_blocks`` to an owned tensor in place.

    The caller must own ``x`` and must not need the pre-transform values. The
    butterfly executes the same operations and summation tree as
    ``hadamard_blocks``, so the result is bit-identical.
    """

    if block == 1:
        return x
    if not x.is_contiguous():
        x = x.contiguous()
    n = x.shape[-1]
    if n % block or block & (block - 1):
        raise ValueError(f"FITQ: Hadamard block {block} must be a power of two dividing {n}")
    shape = x.shape
    work = x.reshape(-1, n // block, block)
    pre, post = row_scales(work, block)
    work.mul_(pre.unsqueeze(-1))
    butterfly_inplace(work, block)
    work.mul_(1.0 / math.sqrt(block))
    work.mul_(post.unsqueeze(-1))
    return work.reshape(shape)


def _rotate_owned(x: torch.Tensor, signs: Optional[torch.Tensor], block: int) -> torch.Tensor:
    """In-place ``rotate`` for a tensor the caller owns."""

    if block == 1:
        return x
    x.mul_(signs)
    return _hadamard_blocks_owned(x, block)


def _unrotate_owned(y: torch.Tensor, signs: Optional[torch.Tensor], block: int) -> torch.Tensor:
    """In-place ``unrotate`` for a tensor the caller owns."""

    if block == 1:
        return y
    return _hadamard_blocks_owned(y, block).mul_(signs)


def _check_hadamard_block(columns: int, block: int) -> None:
    if block < 1 or block & (block - 1):
        raise ValueError(f"FITQ: Hadamard block {block} must be a power of two")
    if columns % block:
        raise ValueError(f"FITQ: Hadamard block {block} must divide {columns}")


def _rotate_rows_into_(
    src: torch.Tensor,
    dst: torch.Tensor,
    signs: Optional[torch.Tensor],
    block: int,
) -> torch.Tensor:
    """Apply ``rotate`` row by row from ``src`` into contiguous ``dst``."""

    rows, columns = src.shape
    _check_hadamard_block(columns, block)
    row_bytes = max(1, columns * dst.element_size())
    step = max(1, _ROTATION_CHUNK_BYTES // row_bytes)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        chunk = dst[start:stop]
        torch.mul(src[start:stop], signs, out=chunk)
        _hadamard_blocks_owned(chunk, block)
    return dst


def _unrotate_rows_into_(
    src: torch.Tensor,
    dst: torch.Tensor,
    signs: Optional[torch.Tensor],
    block: int,
) -> torch.Tensor:
    """Apply ``unrotate`` row by row from ``src`` into contiguous ``dst``."""

    rows, columns = src.shape
    _check_hadamard_block(columns, block)
    row_bytes = max(1, columns * dst.element_size())
    step = max(1, _ROTATION_CHUNK_BYTES // row_bytes)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        chunk = dst[start:stop]
        chunk.copy_(src[start:stop])
        _hadamard_blocks_owned(chunk, block)
        chunk.mul_(signs)
    return dst


def _rotate_columns_inplace_(
    matrix: torch.Tensor,
    signs: Optional[torch.Tensor],
    block: int,
) -> torch.Tensor:
    """Apply ``rotate`` to every column of a contiguous 2-D ``matrix``.

    Equivalent to ``rotate(matrix.t(), signs, block).t()`` while processing
    bounded column chunks, so the transient transpose/butterfly plane does
    not scale with the full matrix.
    """

    if block == 1:
        return matrix
    rows, columns = matrix.shape
    _check_hadamard_block(rows, block)
    row_bytes = max(1, rows * matrix.element_size())
    step = max(1, _ROTATION_CHUNK_BYTES // row_bytes)
    for start in range(0, columns, step):
        stop = min(start + step, columns)
        chunk = torch.empty((stop - start, rows), dtype=matrix.dtype, device=matrix.device)
        torch.mul(matrix[:, start:stop].t(), signs, out=chunk)
        _hadamard_blocks_owned(chunk, block)
        matrix[:, start:stop].copy_(chunk.t())
    return matrix


def _unrotate_columns_into_(
    src: torch.Tensor,
    dst: torch.Tensor,
    signs: Optional[torch.Tensor],
    block: int,
) -> torch.Tensor:
    """Apply ``unrotate`` to every column of ``src`` into contiguous ``dst``."""

    if block == 1:
        dst.copy_(src)
        return dst
    rows, columns = src.shape
    _check_hadamard_block(rows, block)
    row_bytes = max(1, rows * src.element_size())
    step = max(1, _ROTATION_CHUNK_BYTES // row_bytes)
    for start in range(0, columns, step):
        stop = min(start + step, columns)
        chunk = torch.empty((stop - start, rows), dtype=src.dtype, device=src.device)
        chunk.copy_(src[:, start:stop].t())
        _hadamard_blocks_owned(chunk, block)
        chunk.mul_(signs)
        dst[:, start:stop].copy_(chunk.t())
    return dst


def _unrotate_rows_inplace_(
    matrix: torch.Tensor,
    signs: Optional[torch.Tensor],
    block: int,
) -> torch.Tensor:
    """Apply ``unrotate`` to every row of a contiguous 2-D ``matrix``."""

    if block == 1:
        return matrix
    rows, columns = matrix.shape
    _check_hadamard_block(columns, block)
    row_bytes = max(1, columns * matrix.element_size())
    step = max(1, _ROTATION_CHUNK_BYTES // row_bytes)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        chunk = matrix[start:stop]
        _hadamard_blocks_owned(chunk, block)
        chunk.mul_(signs)
    return matrix


def rotate(x: torch.Tensor, signs: Optional[torch.Tensor], block: int) -> torch.Tensor:
    """``R(x) = had_b(sigma * x)`` along the last dim (§7.1)."""

    if block == 1:
        return x
    if (
        x.dim() == 2
        and not (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or (signs is not None and signs.requires_grad)
            )
        )
    ):
        dtype = torch.result_type(x, signs) if x.is_contiguous() else x.dtype
        work = torch.empty(x.shape, dtype=dtype, device=x.device)
        _rotate_rows_into_(x, work, signs, block)
        return work
    if x.is_contiguous():
        work = x * signs
    else:
        # Produce one contiguous owned plane instead of a broadcast product
        # followed by the contiguous copy inside the butterfly. The out=
        # multiply writes that layout in a single pass.
        work = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        torch.mul(x, signs, out=work)
    return _hadamard_blocks_owned(work, block)


def unrotate(y: torch.Tensor, signs: Optional[torch.Tensor], block: int) -> torch.Tensor:
    """``R^-1(y) = sigma * had_b(y)`` along the last dim (§7.1)."""

    if block == 1:
        return y
    if (
        y.dim() == 2
        and not (
            torch.is_grad_enabled()
            and (
                y.requires_grad
                or (signs is not None and signs.requires_grad)
            )
        )
    ):
        work = torch.empty_like(y, memory_format=torch.contiguous_format)
        _unrotate_rows_into_(y, work, signs, block)
        return work
    work = y.clone() if y.is_contiguous() else y.contiguous()
    work = _hadamard_blocks_owned(work, block)
    work.mul_(signs)
    return work


def to_rotated_basis(
    weight: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    sign_out: Optional[torch.Tensor],
    rot_out: int,
) -> torch.Tensor:
    """``W~ = V W U^T``: R_in on every row, then R_out on every column."""

    needs_grad = (
        torch.is_grad_enabled()
        and (
            weight.requires_grad
            or (sign_in is not None and sign_in.requires_grad)
            or (sign_out is not None and sign_out.requires_grad)
        )
    )
    if (
        weight.dim() != 2
        or needs_grad
        or weight.numel() == 0
        or min(weight.shape) == 1
    ):
        w = rotate(weight, sign_in, rot_in)
        return rotate(w.t(), sign_out, rot_out).t()
    if rot_in == 1 and rot_out == 1:
        return weight

    if rot_in == 1:
        dtype = weight.dtype
        out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
        out.copy_(weight)
    else:
        dtype = torch.result_type(weight, sign_in) if weight.is_contiguous() else weight.dtype
        out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
        _rotate_rows_into_(weight, out, sign_in, rot_in)
    if rot_out != 1:
        _rotate_columns_inplace_(out, sign_out, rot_out)
    return out


def from_rotated_basis(
    rotated: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    sign_out: Optional[torch.Tensor],
    rot_out: int,
) -> torch.Tensor:
    """``W = diag(s_out) had_out W~ had_in diag(s_in)`` (§7.2)."""

    needs_grad = (
        torch.is_grad_enabled()
        and (
            rotated.requires_grad
            or (sign_in is not None and sign_in.requires_grad)
            or (sign_out is not None and sign_out.requires_grad)
        )
    )
    if (
        rotated.dim() != 2
        or needs_grad
        or rotated.numel() == 0
        or min(rotated.shape) == 1
    ):
        w = unrotate(rotated.t(), sign_out, rot_out).t()
        return unrotate(w, sign_in, rot_in)

    if rot_out == 1 and rot_in == 1:
        return rotated
    out = torch.empty(rotated.shape, dtype=rotated.dtype, device=rotated.device)
    _unrotate_columns_into_(rotated, out, sign_out, rot_out)
    if rot_in != 1:
        _unrotate_rows_inplace_(out, sign_in, rot_in)
    return out


def pack_signs(signs: torch.Tensor) -> torch.Tensor:
    """±1 vector -> u32 words (bit i of word i//32 set where the sign is −1), §5.5."""

    n = signs.numel()
    neg = (signs.reshape(-1) < 0).to(torch.int64)
    padded = torch.zeros(-(-n // 32) * 32, dtype=torch.int64, device=signs.device)
    padded[:n] = neg
    weights = torch.bitwise_left_shift(
        torch.ones(32, dtype=torch.int64, device=signs.device), torch.arange(32, device=signs.device)
    )
    words = (padded.reshape(-1, 32) * weights).sum(dim=1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def unpack_signs(words: torch.Tensor, n: int) -> torch.Tensor:
    words = _as_u32(words.reshape(-1))
    i = torch.arange(n, device=words.device)
    bit = (words[i >> 5] >> (i & 31)) & 1
    return 1.0 - 2.0 * bit.to(torch.float32)


def random_signs(n: int, seed: int, device=None) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    bits = torch.randint(0, 2, (n,), generator=generator)
    return (1.0 - 2.0 * bits.to(torch.float32)).to(device=device or "cpu")


# ---------------------------------------------------------------------------
# Stream assembly (encoder side)
# ---------------------------------------------------------------------------

def assemble_stream(step_bits: torch.Tensor, kS: int) -> torch.Tensor:
    """Concatenate per-step ``kS``-bit values ``[R, n]`` MSB-first into u32 words ``[R, ceil(n*kS/32)]``."""

    rings, n_steps = step_bits.shape
    n_bits = n_steps * kS
    n_words = -(-n_bits // 32)
    device = step_bits.device
    j = torch.arange(kS, device=device)
    bits = (step_bits.unsqueeze(-1) >> (kS - 1 - j)) & 1  # [R, n, kS]
    bits = bits.reshape(rings, n_bits)
    if n_words * 32 > n_bits:
        bits = torch.cat((bits, torch.zeros(rings, n_words * 32 - n_bits, dtype=bits.dtype, device=device)), 1)
    weights = torch.bitwise_left_shift(
        torch.ones(32, dtype=torch.int64, device=device), 31 - torch.arange(32, device=device)
    )
    return (bits.reshape(rings, n_words, 32) * weights).sum(-1)


def assemble_fine(fine: torch.Tensor, f_bits: int) -> torch.Tensor:
    """Pack per-weight fine values ``[R, n_values]`` into the planar fine words (§6.3)."""

    rings, n_values = fine.shape
    n_steps = n_values // VALUES_PER_STEP
    f = fine.to(torch.int64).reshape(rings, n_steps, 4)
    lanes = torch.tensor([0, 8, 16, 24], device=fine.device, dtype=torch.int64)
    step_word = (f << lanes).sum(-1)  # fine word f_t: lane v in byte v
    if f_bits == 2:
        sw = step_word.reshape(rings, n_steps // 4, 4)
        shift = torch.tensor([0, 2, 4, 6], device=fine.device, dtype=torch.int64)
        return (sw << shift).sum(-1)
    if f_bits == 4:
        sw = step_word.reshape(rings, n_steps // 2, 2)
        shift = torch.tensor([0, 4], device=fine.device, dtype=torch.int64)
        return (sw << shift).sum(-1)
    if f_bits != 3:
        raise ValueError(f"FITQ: unsupported fine width {f_bits}")
    sw = step_word.reshape(rings, n_steps // 8, 8)
    s = [sw[..., i] for i in range(8)]
    u0 = s[0] | (s[1] << 3) | ((s[6] & 0x03030303) << 6)
    u1 = s[2] | (s[3] << 3) | ((s[6] & 0x04040404) << 4) | ((s[7] & 0x01010101) << 7)
    u2 = s[4] | (s[5] << 3) | ((s[7] & 0x06060606) << 5)
    return torch.stack((u0, u1, u2), dim=-1).reshape(rings, -1) & _U32


def to_int32_words(words: torch.Tensor) -> torch.Tensor:
    words = words & _U32
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


# ---------------------------------------------------------------------------
# Reference encoder: tail-biting beam search (Torch; used for tests and as the
# portable fallback). Targets are in the q domain: t = x / unit + centre.
# ---------------------------------------------------------------------------

def _step_candidates(code: FITQCode, states: torch.Tensor, step: int, targets: torch.Tensor):
    """Return (new_states, costs, fine) for every survivor x branch.

    states: [R, K] int64 previous L-bit windows; targets: [R, 4] for this step.
    Output shapes: [R, K, 2**kS_trellis].
    """

    kS = code.trellis_kS
    mask = (1 << code.L) - 1
    branches = torch.arange(1 << kS, device=states.device, dtype=torch.int64)
    new_states = ((states.unsqueeze(-1) << kS) | branches) & mask
    phase = torch.full((1,), step & 3, dtype=torch.int64, device=states.device)
    t = targets.unsqueeze(1).unsqueeze(1)  # [R,1,1,4]
    if code.split:
        coarse = split_coarse(new_states, phase, code.is_q2)
        c = word_bytes(coarse.unsqueeze(-1)).to(torch.float32)  # [R,K,B,4]
        fmax = (1 << code.f_bits) - 1
        fine = torch.clamp(torch.round((t - code.sc * c) / code.delta), 0, fmax)
        q = code.sc * c + code.delta * fine
        cost = (q - t).square().sum(-1)
        return new_states, cost, fine.to(torch.int64)
    word = syav_word(new_states, phase)
    q = word_bytes(word.unsqueeze(-1)).to(torch.float32)
    cost = (q - t).square().sum(-1)
    return new_states, cost, None


def _beam_pass(
    code: FITQCode,
    targets: torch.Tensor,
    keep: int,
    order: torch.Tensor,
    init_states: torch.Tensor,
    constraints: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
):
    """One beam pass over the steps in ``order``.

    ``constraints[step] = (mask, value)``: branch bits b with ``b & mask != value``
    are forbidden at that step (per ring tensors ``[R]``).
    Returns per-step chosen bits ``[R, len(order)]``, fine ``[R, len(order), 4]`` and costs ``[R]``.
    """

    rings = targets.shape[0]
    device = targets.device
    kS = code.trellis_kS
    states = init_states.reshape(rings, -1)
    costs = torch.zeros_like(states, dtype=torch.float32)
    history_parent = []
    history_bits = []
    history_fine = []
    for step in order.tolist():
        new_states, step_cost, fine = _step_candidates(code, states, step, targets[:, step])
        total = costs.unsqueeze(-1) + step_cost
        if constraints is not None and step in constraints:
            cmask, cvalue = constraints[step]
            branches = torch.arange(1 << kS, device=device, dtype=torch.int64)
            bad = (branches.unsqueeze(0) & cmask.unsqueeze(1)) != cvalue.unsqueeze(1)
            total = total.masked_fill(bad.unsqueeze(1), float("inf"))
        flat = total.reshape(rings, -1)
        width = min(keep, flat.shape[1])
        # Equal path costs are common (masked branches, dead weights), and plain
        # ``topk`` keeps a device-specific subset of them, so CPU and CUDA would
        # encode different rings. Resolve ties by candidate index instead.
        best, index = deterministic_topk(flat, width, dim=1, largest=False)
        parent = index // (1 << kS)
        branch = index % (1 << kS)
        states = new_states.reshape(rings, -1).gather(1, index)
        costs = best
        history_parent.append(parent)
        history_bits.append(branch)
        if fine is not None:
            history_fine.append(fine.reshape(rings, -1, 4).gather(1, index.unsqueeze(-1).expand(-1, -1, 4)))
    # Backtrack from the best survivor.
    n = len(history_parent)
    chosen = torch.zeros(rings, n, dtype=torch.int64, device=device)
    chosen_fine = torch.zeros(rings, n, 4, dtype=torch.int64, device=device) if history_fine else None
    slot = torch.zeros(rings, 1, dtype=torch.int64, device=device)
    for i in range(n - 1, -1, -1):
        chosen[:, i] = history_bits[i].gather(1, slot).squeeze(1)
        if chosen_fine is not None:
            chosen_fine[:, i] = history_fine[i].gather(1, slot.unsqueeze(-1).expand(-1, 1, 4)).squeeze(1)
        slot = history_parent[i].gather(1, slot)
    return chosen, chosen_fine, costs[:, 0]


def _encode_rings_chunk(
    targets: torch.Tensor,
    code: FITQCode,
    keep: int,
    warmup_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rings, n_values = targets.shape
    n_steps = n_values // VALUES_PER_STEP
    device = targets.device
    kS = code.trellis_kS
    overlap = code.L - kS
    t = targets.to(torch.float32).reshape(rings, n_steps, 4)

    warm = min(warmup_steps, n_steps)
    order1 = torch.cat((torch.arange(n_steps - warm, n_steps), torch.arange(n_steps)))
    zero = torch.zeros(rings, 1, dtype=torch.int64, device=device)
    bits1, _, _ = _beam_pass(code, t, keep, order1, zero)
    bits1 = bits1[:, warm:]
    stream1 = assemble_stream(bits1, kS)
    # Prefix P = the last ``overlap`` bits of the trellis stream.
    total_bits = n_steps * kS
    x = torch.arange(total_bits - overlap, total_bits, device=device)
    pbits = (stream1[:, x >> 5] >> (31 - (x & 31))) & 1
    prefix = (pbits * torch.bitwise_left_shift(
        torch.ones(overlap, dtype=torch.int64, device=device),
        torch.arange(overlap - 1, -1, -1, device=device),
    )).sum(-1)

    # Constraints: stream bits [total-overlap, total) must equal P.
    constraints: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    first = total_bits - overlap
    for step in range(n_steps):
        lo, hi = step * kS, (step + 1) * kS
        a, b = max(lo, first), min(hi, total_bits)
        if a >= b:
            continue
        width = b - a
        # bits a..b-1 of the stream are bits (a-lo)..(b-lo-1) of this step, MSB-first.
        shift_in_step = hi - b
        cmask = ((1 << width) - 1) << shift_in_step
        shift_in_prefix = total_bits - b
        cvalue = ((prefix >> shift_in_prefix) & ((1 << width) - 1)) << shift_in_step
        constraints[step] = (torch.full_like(prefix, cmask), cvalue)
    bits2, fine2, _ = _beam_pass(code, t, keep, torch.arange(n_steps), prefix.unsqueeze(1), constraints)
    coarse_words = assemble_stream(bits2, kS)
    if code.split:
        fine_words_ = assemble_fine(fine2.reshape(rings, n_values), code.f_bits)
        words = torch.cat((coarse_words, fine_words_), dim=1)
    else:
        words = coarse_words
    q = decode_rings(words, code, n_values)
    return words & _U32, q


def encode_rings_reference(
    targets: torch.Tensor,
    code: FITQCode | str,
    keep: Optional[int] = None,
    warmup_steps: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode rings of q-domain targets ``[R, n_values]`` into stream words ``[R, W]``.

    Two passes per ring (tail-biting): pass 1 warms the beam up on the ring's
    last ``warmup_steps`` steps, runs every step and reads the prefix ``P`` (the
    final ``L - kS`` trellis bits). Pass 2 starts from ``P`` and forces the
    last steps to write ``P`` again, so the stored ring is consistent. Rings
    are independent, so they are evaluated in chunks that keep the candidate
    and backpointer tables within a bounded scratch budget.
    Returns ``(words int64 [R, W], q uint8 [R, n_values])``.
    """

    code = get_code(code) if isinstance(code, str) else code
    keep = code.default_keep if keep is None else int(keep)
    rings, n_values = targets.shape
    n_steps = n_values // VALUES_PER_STEP
    if rings == 0:
        return (
            torch.empty((0, code.words_per_ring(n_values)), dtype=torch.int64, device=targets.device),
            torch.empty((0, n_values), dtype=torch.uint8, device=targets.device),
        )
    candidate_bytes = 192 if code.split else 128
    per_ring = (
        keep * (1 << code.trellis_kS) * candidate_bytes
        + n_steps * keep * (48 if code.split else 16)
        + n_values
    )
    chunk = max(1, _ENCODE_RING_SCRATCH_BYTES // max(1, per_ring))
    if rings <= chunk:
        return _encode_rings_chunk(targets, code, keep, warmup_steps)
    words = torch.empty(
        (rings, code.words_per_ring(n_values)),
        dtype=torch.int64,
        device=targets.device,
    )
    q = torch.empty((rings, n_values), dtype=torch.uint8, device=targets.device)
    for start in range(0, rings, chunk):
        stop = min(start + chunk, rings)
        words_chunk, q_chunk = _encode_rings_chunk(targets[start:stop], code, keep, warmup_steps)
        words[start:stop].copy_(words_chunk)
        q[start:stop].copy_(q_chunk)
    return words, q


def q_targets(x: torch.Tensor, code: FITQCode | str, unit: float) -> torch.Tensor:
    """Map normalized rotated weights ``x = w~ / s_row`` to the q domain."""

    code = get_code(code) if isinstance(code, str) else code
    return x / unit + code.centre


__all__ = [
    "CODES",
    "CODE_BY_BITS",
    "FITQCode",
    "TILE",
    "TILE_VALUES",
    "assemble_fine",
    "assemble_stream",
    "check_pad_bits",
    "decode_packed_q",
    "decode_rings",
    "dequantize_rotated",
    "dequantize_rotated_rows",
    "encode_rings_reference",
    "from_rotated_basis",
    "get_code",
    "hadamard_blocks",
    "largest_pow2_divisor",
    "matrix_to_tiles",
    "pack_signs",
    "q_targets",
    "random_signs",
    "ring_values",
    "rotate",
    "tiles_to_matrix",
    "to_int32_words",
    "to_rotated_basis",
    "unpack_signs",
    "unrotate",
]
