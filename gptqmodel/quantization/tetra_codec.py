# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Tetra (arXiv:2609.35465) 48-bit block codec.

Tetra stores one 24-weight block in a 48-bit word.  The point is a Leech
lattice vector

    y_j = p + 2*c_j + 4*k_j,        sum_j k_j == p (mod 2),

where ``c`` is a Golay codeword.  The three octads below split the 24
coordinates into three sections of eight, which makes the Golay code a
64-state trellis.  A section is addressed by a pattern byte (the eight
``c_j`` bits) and an 11-bit rank vector; the rank vector is a row of one
shared 4,096-row table.

This module builds the tables from their definitions and provides the
vectorised Torch decode/encode used by the quantizer and the runtime kernel.
No table or code path is copied from another implementation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import torch


DIM = 24
SECTION = 8
SECTIONS = 3
CLASS_ROWS = 2048
N0 = 1240
ROWS = 4096
LABEL_BITS = 47
WORD_BITS = 48
WORD_MASK = (1 << WORD_BITS) - 1
LABEL_MASK = (1 << LABEL_BITS) - 1

# Rows per vectorized block in the canonical-point decode on CPU.  The block
# keeps the ``[B, 3, 8]`` gather index tensors cache-resident while keeping
# dispatch overhead low.
_DECODE_POINT_BLOCK = 4096
# Words per decode chunk.  Every decode stage computes word fields and
# coordinates inside this bound, so a full-width layer does not materialize
# full-size ``[N, 3, 8]`` and ``[N, 24]`` scratch beside the returned tensors.
_DECODE_WORD_BLOCK = 262144
# Words per weight-only decode chunk.  This path reuses the returned weight
# tensor as its point buffer, so a smaller word bound keeps the coordinate
# scratch below the full-vector baseline without extra output planes.
_DECODE_WEIGHT_WORD_BLOCK = 65536
# Maximum block rows evaluated together when the search grid is batched.
# The trellis join materializes ``[rows, state, branch]`` intermediates, so
# this bounds the working set while still amortizing per-configuration
# dispatch.
_ENCODE_ROW_BUDGET = 16384
# Blocks per outer encode chunk.  Together with ``_ENCODE_ROW_BUDGET`` this
# keeps a single search call bounded even when a caller passes a full layer
# of blocks.
_ENCODE_BLOCK_BUDGET = 16384
# Pattern bytes gathered together per section-cost pass.
_SECTION_PATTERN_BLOCK = 16
# Trellis states evaluated together by the middle-section join.
_BEST_PATH_STATE_BLOCK = 8

# QR generator of the (24, 12, 8) Golay code.  The parity bit is bit 23.
GOLAY_GENERATOR = 0xC75
# Three disjoint octads covering all 24 coordinates (paper section 3.2).
TRIO = (0x00149F, 0x0F6840, 0xF08320)

# Search constants from the paper's shape-gain rule.  The two adaptive
# scales are ALPHA*||x||/sqrt(24) and RATIO times it.
ALPHA = 0.3218
RATIO = 1.14

# Tetra's rotation is Q = (Q_odd (x) H_m) D, where m is the largest power of
# two dividing the width and k = width / m is odd.  Q_odd is a dense k x k
# orthogonal factor built with a QR decomposition: building it costs O(k^3)
# and the checkpoint payload costs O(k^2) per layer.  Bound the odd factor so
# a width such as 4095 (k=4095) cannot silently spend tens of seconds and
# 64 MiB per layer.  k is odd, so 255 is the largest accepted value.
TETRA_MAX_ROTATION_K = 255


def tetra_rotation_factors(width: int) -> Tuple[int, int]:
    """Return ``(m, k)`` with ``m`` the largest power of two dividing ``width``."""

    width = int(width)
    if width <= 0:
        raise ValueError("Tetra rotation needs a positive width")
    m = width & -width
    return m, width // m


def _tetra_rotation_width_message(width: int, k: int, context: str) -> str:
    return (
        f"{context}: in_features={width} has odd rotation factor k={k}, above the "
        f"supported maximum {TETRA_MAX_ROTATION_K}. The Tetra rotation stores a "
        f"k x k orthogonal factor per layer, so building it costs O(k^3) and the "
        f"checkpoint payload costs O(k^2). Quantize a width whose odd factor is at "
        f"most {TETRA_MAX_ROTATION_K}, or pad the input width to a "
        f"power-of-two-friendly size."
    )


def tetra_rotation_width_error(width: int, *, context: str = "Tetra") -> Optional[str]:
    """Return why ``width`` cannot use the dense rotation factor, or ``None``."""

    try:
        _, k = tetra_rotation_factors(width)
    except ValueError as exc:
        return f"{context}: {exc}."
    if k <= TETRA_MAX_ROTATION_K:
        return None
    return _tetra_rotation_width_message(width, k, context)


def validate_tetra_rotation_width(width: int, *, context: str = "Tetra") -> Tuple[int, int]:
    """Return ``(m, k)``, rejecting a width whose dense odd factor is too large."""

    m, k = tetra_rotation_factors(width)
    if k > TETRA_MAX_ROTATION_K:
        raise ValueError(_tetra_rotation_width_message(width, k, context))
    return m, k


_RANK_CLASS_BITS = (0, 1, 1, 0, 0, 1, 1, 0)
_RANK_WEIGHTS = tuple((2 * rank + 1) ** 2 for rank in range(8))
# The high bits of the sort key hold the total cost. The low bits hold the
# ranks in coordinate order, so equal-cost entries use the table's tie break.
_RANK_SORT_TERMS = tuple(
    tuple(
        (cost << (3 * SECTION)) + (rank << (3 * (SECTION - 1 - coord)))
        for rank, cost in enumerate(_RANK_WEIGHTS)
    )
    for coord in range(SECTION)
)


def _rank_sort_key(rank: Sequence[int]) -> int:
    return sum(_RANK_SORT_TERMS[coord][value] for coord, value in enumerate(rank))


def _clmul(a: int, b: int) -> int:
    acc = 0
    while b:
        if b & 1:
            acc ^= a
        a <<= 1
        b >>= 1
    return acc


def _golay_words() -> List[int]:
    words = []
    for message in range(1 << 12):
        code = _clmul(message, GOLAY_GENERATOR)
        code |= (code.bit_count() & 1) << 23
        words.append(code)
    return words


def _echelon(vectors: Sequence[int]) -> List[int]:
    basis: List[int] = []

    def pivot(value: int) -> int:
        return 1 << (value.bit_length() - 1)

    for value in vectors:
        reduced = value
        for row in basis:
            if reduced & pivot(row):
                reduced ^= row
        if not reduced:
            continue
        bit = pivot(reduced)
        for index, row in enumerate(basis):
            if row & bit:
                basis[index] ^= reduced
        basis.append(reduced)
    return basis


def _reduce_word(word: int, basis: Sequence[int]) -> int:
    for row in basis:
        if word & (1 << (row.bit_length() - 1)):
            word ^= row
    return word


def _build_trellis(golay: Sequence[int]) -> Tuple[List[int], List[List[int]], List[List[int]], List[List[int]]]:
    for octad in TRIO:
        if octad not in golay or octad.bit_count() != 8:
            raise AssertionError("the pinned trio is not three Golay octads")
    if (TRIO[0] & TRIO[1]) | (TRIO[0] & TRIO[2]) | (TRIO[1] & TRIO[2]):
        raise AssertionError("the pinned octads overlap")
    if TRIO[0] | TRIO[1] | TRIO[2] != (1 << 24) - 1:
        raise AssertionError("the pinned octads do not cover 24 coordinates")

    order: List[int] = []
    for octad in TRIO:
        order.extend(index for index in range(24) if (octad >> index) & 1)

    def permute(word: int) -> int:
        out = 0
        for new_index, old_index in enumerate(order):
            out |= ((word >> old_index) & 1) << new_index
        return out

    words = [permute(word) for word in golay]

    def states(cut: int) -> List[int]:
        low = (1 << cut) - 1
        side = [word for word in words if (word & low) == 0 or (word & ~low) == 0]
        basis = _echelon(side)
        if len(basis) != 6:
            raise AssertionError(f"cut {cut} has {len(basis)} states")
        reps = [_reduce_word(word, basis) for word in words]
        distinct = sorted(set(reps))
        if len(distinct) != 64:
            raise AssertionError(f"cut {cut} has {len(distinct)} states")
        return [distinct.index(rep) for rep in reps]

    state8 = states(8)
    state16 = states(16)

    prefixes: List[List[int]] = [[] for _ in range(64)]
    suffixes: List[List[int]] = [[] for _ in range(64)]
    branches: List[List[Tuple[int, int]]] = [[] for _ in range(64)]
    for index, word in enumerate(words):
        prefixes[state8[index]].append(word & 0xFF)
        suffixes[state16[index]].append((word >> 16) & 0xFF)
        branches[state8[index]].append(((word >> 8) & 0xFF, state16[index]))

    out_prefixes: List[List[int]] = []
    out_suffixes: List[List[int]] = []
    out_branches: List[List[int]] = []
    for state in range(64):
        prefix = sorted(set(prefixes[state]))
        suffix = sorted(set(suffixes[state]))
        branch = sorted(set(branches[state]))
        if len(prefix) != 2 or len(suffix) != 2 or len(branch) != 16:
            raise AssertionError(f"state {state} has the wrong trellis degree")
        if prefix[0] ^ prefix[1] != 0xFF or suffix[0] ^ suffix[1] != 0xFF:
            raise AssertionError("prefix/suffix pairs are not complements")
        out_prefixes.append(prefix)
        out_suffixes.append(suffix)
        out_branches.append([(byte | (next_state << 8)) for byte, next_state in branch])
    return order, out_prefixes, out_suffixes, out_branches


def _progressions() -> List[List[int]]:
    table = [[0] * SECTION for _ in range(4)]
    for offset in range(4):
        count = 0
        magnitude = 0
        while count < SECTION:
            if magnitude % 4 == offset:
                table[offset][count] = magnitude
                count += 1
            if magnitude > 0 and count < SECTION and (-magnitude) % 4 == offset:
                table[offset][count] = -magnitude
                count += 1
            magnitude += 1
    return table


VALUES = _progressions()


def _rank_class(rank: Sequence[int]) -> int:
    return sum((VALUES[0][value] // 4) % 2 for value in rank) & 1


def _rank_cost(rank: Sequence[int]) -> int:
    return sum((2 * value + 1) ** 2 for value in rank)


def _pack_rank(rank: Sequence[int]) -> int:
    key = 0
    for index, value in enumerate(rank):
        key |= value << (4 * index)
    return key


def _unpack_rank(key: int) -> Tuple[int, ...]:
    return tuple((key >> (4 * index)) & 0xF for index in range(SECTION))


def _build_rank_table() -> Tuple[List[int], List[int], List[List[int]], int, List[int]]:
    candidates = [
        rank
        for rank in itertools.product(range(5), repeat=SECTION)
        if _rank_cost(rank) < 128
    ]
    candidates.sort(key=lambda rank: (_rank_cost(rank), rank))

    classes: List[List[Tuple[int, ...]]] = [[], []]
    for rank in candidates:
        cls = _rank_class(rank)
        if len(classes[cls]) < CLASS_ROWS:
            classes[cls].append(rank)
    if len(classes[0]) != CLASS_ROWS or len(classes[1]) != CLASS_ROWS:
        raise AssertionError("the class table did not fill 2,048 rows per class")

    mixed = candidates[:CLASS_ROWS]
    if sum(_rank_class(rank) == 0 for rank in mixed) != N0:
        raise AssertionError("the mixed table does not hold N0 class-0 rows")

    rows = [0] * ROWS
    for cls in range(2):
        for index, rank in enumerate(classes[cls]):
            rows[cls * CLASS_ROWS + index] = _pack_rank(rank)

    last0 = classes[0][-1]
    last1 = classes[1][-1]
    last_mixed = mixed[-1]
    if _rank_cost(last0) != 88 or list(last0) != [1, 1, 0, 3, 0, 0, 1, 1]:
        raise AssertionError("class-0 bound does not match the paper")
    if _rank_cost(last1) != 96 or list(last1) != [0, 0, 2, 2, 2, 0, 1, 1]:
        raise AssertionError("class-1 bound does not match the paper")
    if _rank_cost(last_mixed) != 72 or list(last_mixed) != [3, 0, 0, 0, 1, 0, 1, 0]:
        raise AssertionError("mixed bound does not match the paper")
    if max(max(rank) for rank in candidates[:CLASS_ROWS] + classes[0] + classes[1]) > 4:
        raise AssertionError("a retained rank is above 4")

    return rows, [_rank_cost(last0), _rank_cost(last1)], [list(last0), list(last1)], _rank_cost(last_mixed), list(last_mixed)


@lru_cache(maxsize=1)
def _python_tables() -> Dict[str, object]:
    golay = _golay_words()
    if len(set(golay)) != 4096:
        raise AssertionError("the Golay generator did not produce 4,096 distinct words")
    order, prefixes, suffixes, branches = _build_trellis(golay)
    rows, class_cost, class_cut, mixed_cost, mixed_cut = _build_rank_table()

    row_keys = sorted(set(rows))
    if len(row_keys) != ROWS:
        raise AssertionError("the rank table rows are not unique")
    row_positions = {key: index for index, key in enumerate(rows)}

    prefix_mask = [False] * 256
    suffix_mask = [False] * 256
    branch_mask = [False] * 256
    for state in range(64):
        for byte in prefixes[state]:
            prefix_mask[byte] = True
        for byte in suffixes[state]:
            suffix_mask[byte] = True
        for packed in branches[state]:
            branch_mask[packed & 0xFF] = True

    pattern_bytes = sorted(
        {byte for state in range(64) for byte in prefixes[state] + suffixes[state]}
        | {packed & 0xFF for state in range(64) for packed in branches[state]}
    )
    if len(pattern_bytes) != 128:
        raise AssertionError("the trellis does not admit 128 pattern bytes")
    pattern_bits = [
        [(byte >> coordinate) & 1 for coordinate in range(SECTION)]
        for byte in pattern_bytes
    ]
    position = {byte: index for index, byte in enumerate(pattern_bytes)}
    # Bytes outside the trellis are never gathered; map them to zero so the
    # table stays a dense 256-entry lookup.
    pattern_index = [position.get(byte, 0) for byte in range(256)]

    return {
        "order": order,
        "prefixes": prefixes,
        "suffixes": suffixes,
        "branches": branches,
        "rows": rows,
        "row_keys": row_keys,
        "row_positions": row_positions,
        "class_cost": class_cost,
        "class_cut": class_cut,
        "mixed_cost": mixed_cost,
        "mixed_cut": mixed_cut,
        "values": VALUES,
        "prefix_mask": prefix_mask,
        "suffix_mask": suffix_mask,
        "branch_mask": branch_mask,
        "pattern_bytes": pattern_bytes,
        "pattern_bits": pattern_bits,
        "pattern_index": pattern_index,
    }


@dataclass(frozen=True)
class TetraTables:
    """Read-only Torch view of the Tetra tables."""

    order: torch.Tensor
    prefixes: torch.Tensor
    suffixes: torch.Tensor
    branches: torch.Tensor
    rows: torch.Tensor
    row_keys: torch.Tensor
    row_positions: torch.Tensor
    values: torch.Tensor
    class_rank_limit: torch.Tensor
    mixed_rank_limit: int
    rank_class: torch.Tensor
    rank_sort_terms: torch.Tensor
    prefix_mask: torch.Tensor
    suffix_mask: torch.Tensor
    branch_mask: torch.Tensor
    pattern_bytes: torch.Tensor
    pattern_bits: torch.Tensor
    pattern_index: torch.Tensor

    def to(self, device: torch.device | str) -> "TetraTables":
        return TetraTables(
            order=self.order.to(device),
            prefixes=self.prefixes.to(device),
            suffixes=self.suffixes.to(device),
            branches=self.branches.to(device),
            rows=self.rows.to(device),
            row_keys=self.row_keys.to(device),
            row_positions=self.row_positions.to(device),
            values=self.values.to(device),
            class_rank_limit=self.class_rank_limit.to(device),
            mixed_rank_limit=self.mixed_rank_limit,
            rank_class=self.rank_class.to(device),
            rank_sort_terms=self.rank_sort_terms.to(device),
            prefix_mask=self.prefix_mask.to(device),
            suffix_mask=self.suffix_mask.to(device),
            branch_mask=self.branch_mask.to(device),
            pattern_bytes=self.pattern_bytes.to(device),
            pattern_bits=self.pattern_bits.to(device),
            pattern_index=self.pattern_index.to(device),
        )


@lru_cache(maxsize=8)
def tetra_tables(device: torch.device | str | None = None) -> TetraTables:
    """Return the Tetra tables on ``device`` (CPU by default)."""

    data = _python_tables()
    target = torch.device("cpu") if device is None else torch.device(device)
    return TetraTables(
        order=torch.tensor(data["order"], dtype=torch.int64, device=target),
        prefixes=torch.tensor(data["prefixes"], dtype=torch.int64, device=target),
        suffixes=torch.tensor(data["suffixes"], dtype=torch.int64, device=target),
        branches=torch.tensor(data["branches"], dtype=torch.int64, device=target),
        rows=torch.tensor(data["rows"], dtype=torch.int64, device=target),
        row_keys=torch.tensor(data["row_keys"], dtype=torch.int64, device=target),
        row_positions=torch.tensor(
            [data["row_positions"][key] for key in data["row_keys"]], dtype=torch.int64, device=target
        ),
        values=torch.tensor(data["values"], dtype=torch.int64, device=target),
        class_rank_limit=torch.tensor(
            [_rank_sort_key(cut) for cut in data["class_cut"]], dtype=torch.int64, device=target
        ),
        mixed_rank_limit=_rank_sort_key(data["mixed_cut"]),
        rank_class=torch.tensor(_RANK_CLASS_BITS, dtype=torch.int64, device=target),
        rank_sort_terms=torch.tensor(_RANK_SORT_TERMS, dtype=torch.int64, device=target),
        prefix_mask=torch.tensor(data["prefix_mask"], dtype=torch.bool, device=target),
        suffix_mask=torch.tensor(data["suffix_mask"], dtype=torch.bool, device=target),
        branch_mask=torch.tensor(data["branch_mask"], dtype=torch.bool, device=target),
        pattern_bytes=torch.tensor(data["pattern_bytes"], dtype=torch.int64, device=target),
        pattern_bits=torch.tensor(data["pattern_bits"], dtype=torch.int64, device=target),
        pattern_index=torch.tensor(data["pattern_index"], dtype=torch.int64, device=target),
    )


def tetra_word_fields(word: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Split 48-bit words into their ten fields (paper table 1)."""

    return {
        "p": (word >> 0) & 1,
        "r": (word >> 1) & 1,
        "s8": (word >> 2) & 63,
        "b1": (word >> 8) & 1,
        "i1": (word >> 9) & 2047,
        "b2": (word >> 20) & 15,
        "i2": (word >> 24) & 2047,
        "b3": (word >> 35) & 1,
        "i3": (word >> 36) & 2047,
        "gain": (word >> 47) & 1,
    }


def _word_patterns_and_rows(
    words: torch.Tensor,
    tables: TetraTables,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(parity, patterns [N, 3], rows [N, 3], gains [N])``."""

    fields = tetra_word_fields(words)
    p = fields["p"]
    r = fields["r"]
    prefix = tables.prefixes[fields["s8"], fields["b1"]]
    branch = tables.branches[fields["s8"], fields["b2"]]
    c2 = branch & 0xFF
    s16 = (branch >> 8) & 63
    c3 = tables.suffixes[s16, fields["b3"]]
    row1 = tables.rows[r * CLASS_ROWS + fields["i1"]]
    mid = fields["i2"] < N0
    row2 = tables.rows[torch.where(mid, fields["i2"], 808 + fields["i2"])]
    r3 = p ^ r ^ (~mid).to(p.dtype)
    row3 = tables.rows[r3 * CLASS_ROWS + fields["i3"]]
    patterns = torch.stack((prefix, c2, c3), dim=1)
    rows = torch.stack((row1, row2, row3), dim=1)
    return (
        p.to(torch.int32),
        patterns.to(torch.int32),
        rows.to(torch.int32),
        fields["gain"],
    )


def _gather_points(
    target: torch.Tensor,
    p: torch.Tensor,
    patterns: torch.Tensor,
    rows: torch.Tensor,
    tables: TetraTables,
    *,
    dtype: torch.dtype,
) -> None:
    """Fill a canonical point block from int32 word fields."""

    size = target.shape[0]
    if size == 0:
        return
    coords = torch.arange(SECTION, dtype=torch.int32, device=target.device)
    values = tables.values.to(dtype).reshape(-1)
    if dtype == torch.float32 and target.device.type != "cpu":
        # The weight-only and float-point paths reuse their target tensor as
        # the output plane; one section at a time keeps the live index scratch
        # small without changing the gather arithmetic.
        for section in range(SECTIONS):
            index = (patterns[:, section].unsqueeze(-1) >> coords) & 1
            index.mul_(2)
            index.add_(p.unsqueeze(-1))
            index.mul_(SECTION)
            ranks = (rows[:, section].unsqueeze(-1) >> (4 * coords)) & 0xF
            index.add_(ranks)
            del ranks
            target.scatter_(
                1,
                tables.order[section * SECTION : (section + 1) * SECTION]
                .unsqueeze(0)
                .expand(size, -1),
                values[index],
            )
        return
    # Build the flat table index in place so only one ``[size, 3, 8]`` index
    # tensor is live beside the gathered coordinates.
    index = (patterns.unsqueeze(-1) >> coords) & 1
    index.mul_(2)
    index.add_(p.unsqueeze(-1).unsqueeze(-1))
    index.mul_(SECTION)
    ranks = (rows.unsqueeze(-1) >> (4 * coords)) & 0xF
    index.add_(ranks)
    del ranks
    target.scatter_(
        1,
        tables.order.unsqueeze(0).expand(size, -1),
        values[index].reshape(size, DIM),
    )


def _decode_points(
    words: torch.Tensor,
    tables: TetraTables,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(points [N, 24] float32, gains [N])`` in canonical order.

    Every lattice coordinate is a small integer, so the float32 matrix is
    exact.  Word fields and coordinate gathers are evaluated in bounded word
    blocks; the per-section gather avoids a full ``[N, 3, 8]`` int64 scratch
    tensor.
    """

    count = words.numel()
    device = words.device
    point = torch.empty((count, DIM), dtype=torch.float32, device=device)
    gain = torch.empty((count,), dtype=torch.int64, device=device)
    inner = _DECODE_POINT_BLOCK if device.type == "cpu" else _DECODE_WORD_BLOCK
    for block_start in range(0, count, _DECODE_WORD_BLOCK):
        block_end = min(block_start + _DECODE_WORD_BLOCK, count)
        p, patterns, rows, block_gain = _word_patterns_and_rows(
            words[block_start:block_end], tables
        )
        gain[block_start:block_end] = block_gain
        size = block_end - block_start
        for start in range(0, size, inner):
            end = min(start + inner, size)
            _gather_points(
                point[block_start + start : block_start + end],
                p[start:end],
                patterns[start:end],
                rows[start:end],
                tables,
                dtype=torch.float32,
            )
        del p, patterns, rows, block_gain
    return point, gain


def _decode_word_weights(
    words: torch.Tensor,
    row_scales: torch.Tensor,
    gain_centroids: torch.Tensor,
    tables: TetraTables,
    *,
    dtype: torch.dtype,
    return_points: bool,
    fused_scale: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Decode ``[N]`` words in bounded word chunks.

    The canonical point and weight arithmetic is evaluated per chunk with the
    same operations and coordinate order as the whole-vector path, so the
    returned values are bit-identical while the word-field and coordinate
    scratch stay bounded by ``_DECODE_WORD_BLOCK``.
    """

    count = words.numel()
    device = words.device
    weights = torch.empty((count, DIM), dtype=dtype, device=device)
    points = torch.empty((count, DIM), dtype=torch.int64, device=device) if return_points else None
    inner = _DECODE_POINT_BLOCK if device.type == "cpu" else _DECODE_WORD_BLOCK
    word_block = _DECODE_WORD_BLOCK if return_points else _DECODE_WEIGHT_WORD_BLOCK
    if not return_points and device.type != "cpu":
        inner = word_block
    for block_start in range(0, count, word_block):
        block_end = min(block_start + word_block, count)
        size = block_end - block_start
        p, patterns, rows, gain = _word_patterns_and_rows(
            words[block_start:block_end], tables
        )
        if return_points:
            for start in range(0, size, inner):
                end = min(start + inner, size)
                _gather_points(
                    points[block_start + start : block_start + end],
                    p[start:end],
                    patterns[start:end],
                    rows[start:end],
                    tables,
                    dtype=torch.int64,
                )
            point_f = points[block_start:block_end].to(dtype)
            direct = False
        elif dtype == torch.float32:
            point_f = weights[block_start:block_end]
            for start in range(0, size, inner):
                end = min(start + inner, size)
                _gather_points(
                    point_f[start:end],
                    p[start:end],
                    patterns[start:end],
                    rows[start:end],
                    tables,
                    dtype=torch.float32,
                )
            direct = True
        else:
            point_f = torch.empty((size, DIM), dtype=torch.float32, device=device)
            for start in range(0, size, inner):
                end = min(start + inner, size)
                _gather_points(
                    point_f[start:end],
                    p[start:end],
                    patterns[start:end],
                    rows[start:end],
                    tables,
                    dtype=torch.float32,
                )
            point_f = point_f.to(dtype)
            direct = False
        norm_sq = point_f.square().sum(dim=1)
        norm = torch.sqrt(norm_sq.clamp_min(1.0))
        if fused_scale:
            scale = (gain_centroids[gain] / norm) * row_scales[block_start:block_end]
            scale = torch.where(norm_sq > 0, scale, torch.zeros_like(scale))
            point_f.mul_(scale.unsqueeze(1))
            if not direct:
                weights[block_start:block_end] = point_f
            del scale
        else:
            point_f.mul_((gain_centroids[gain] / norm).unsqueeze(1))
            point_f.mul_(row_scales[block_start:block_end].unsqueeze(1))
            point_f.mul_((norm_sq > 0).to(dtype).unsqueeze(1))
            if not direct:
                weights[block_start:block_end] = point_f
        del p, patterns, rows, gain, point_f, norm_sq, norm
    return weights, points


def tetra_decode_words(
    words: torch.Tensor,
    row_scales: torch.Tensor,
    gain_centroids: torch.Tensor,
    tables: TetraTables,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode ``[N]`` words into ``(weights [N, 24], points [N, 24])``."""

    weights, point = _decode_word_weights(
        words, row_scales, gain_centroids, tables, dtype=dtype, return_points=True
    )
    return weights, point


def tetra_decode_weights(
    words: torch.Tensor,
    row_scales: torch.Tensor,
    gain_centroids: torch.Tensor,
    tables: TetraTables,
) -> torch.Tensor:
    """Decode ``[N]`` words into ``weights [N, 24]`` for inference.

    The canonical point matrix is built once and scaled in place, so the
    runtime path does not allocate the int64 point copy or the separate
    scaled-point tensor.  The gain and row scale are fused into one multiply;
    the result therefore differs from :func:`tetra_decode_words` by at most
    one floating-point rounding step.
    """

    weights, _ = _decode_word_weights(
        words,
        row_scales,
        gain_centroids,
        tables,
        dtype=torch.float32,
        return_points=False,
        fused_scale=True,
    )
    return weights


def _nearest_rank(target: torch.Tensor, offset: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest rank and squared distance over the eight progression values.

    Entries are separated by four. Compare in target units so the
    representable neighbors of a midpoint remain distinguishable. Exact
    ties choose the lower rank in the progression table.
    """

    offset_float = offset.to(target.dtype)
    lower_k = torch.floor_divide(target - offset_float, 4.0)
    midpoint = offset_float + 4.0 * lower_k + 2.0
    negative_first = offset == 3
    # The lower entry wins ties on the positive side and at offset three's
    # midpoint between its first two values, -1 and 3.
    tie_keeps_lower = (lower_k >= 0) | (negative_first & (lower_k == -1))
    choose_upper = (target > midpoint) | ((target == midpoint) & ~tie_keeps_lower)
    zero = offset == 0
    low = torch.where(zero, -3.0, -4.0)
    high = torch.where(zero, 4.0, 3.0)
    k_float = torch.minimum(torch.maximum(lower_k + choose_upper, low), high)
    value = offset_float + 4.0 * k_float
    dist = (value - target) ** 2
    k = k_float.to(torch.int64)
    # Offset zero starts at the origin; offset three starts at -1 and puts
    # the origin second.  Offsets one and two start at the origin too but
    # continue on the negative side.
    positive_rank = torch.where(
        negative_first, 2 * k + 1, torch.where(zero, 2 * k - 1, 2 * k)
    )
    negative_rank = torch.where(
        negative_first, -2 * k - 2, torch.where(zero, -2 * k, -2 * k - 1)
    )
    rank_at_zero = negative_first.to(torch.int64)
    rank = torch.where(
        k == 0, rank_at_zero, torch.where(k < 0, negative_rank, positive_rank)
    )
    return rank, dist


def _section_costs(
    target: torch.Tensor,
    parity: int | torch.Tensor,
    tables: TetraTables,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return squared distances and rank classes for the 128 pattern bytes.

    Each coordinate only takes two offsets, ``parity`` and ``parity + 2``.
    Evaluate the nearest rank for those two offsets once per coordinate, then
    select the per-pattern result, instead of repeating the search for every
    pattern byte. The selected distances and classes are summed in the same
    coordinate order as the direct evaluation.
    """

    device = target.device
    num_blocks = target.shape[0]
    offsets = torch.arange(2, device=device).view(1, 2, 1)
    if torch.is_tensor(parity):
        parity = parity.reshape(-1, 1, 1)
    offsets = parity + 2 * offsets
    ranks, dist = _nearest_rank(target.unsqueeze(1), offsets)
    pattern_bits = tables.pattern_bits
    pattern_count = pattern_bits.shape[0]
    costs = torch.empty(
        (num_blocks, pattern_count), dtype=dist.dtype, device=device
    )
    classes = torch.empty(
        (num_blocks, pattern_count), dtype=torch.int64, device=device
    )
    # Bound the per-pattern gather scratch instead of materializing the full
    # [rows, 128, 8] float and int64 tensors at once.  Every pattern keeps its
    # own eight-coordinate sum, so the result is unchanged.
    for start in range(0, pattern_count, _SECTION_PATTERN_BLOCK):
        stop = min(start + _SECTION_PATTERN_BLOCK, pattern_count)
        index = pattern_bits[start:stop].unsqueeze(0).expand(num_blocks, -1, -1)
        distances = torch.gather(dist, 1, index)
        costs[:, start:stop] = distances.sum(dim=-1)
        rank_bits = torch.gather(ranks, 1, index)
        classes[:, start:stop] = tables.rank_class[rank_bits].sum(dim=-1) & 1
    return costs, classes


def _gather_pattern(costs: torch.Tensor, patterns: torch.Tensor, tables: TetraTables) -> torch.Tensor:
    index = tables.pattern_index[patterns]
    gathered = torch.gather(
        costs, 1, index.reshape(1, -1).expand(costs.shape[0], -1)
    )
    return gathered.reshape(costs.shape[0], *patterns.shape)


def _build_end_entries(
    costs: torch.Tensor,
    classes: torch.Tensor,
    patterns: torch.Tensor,
    tables: TetraTables,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Min over the two pattern bytes of each end state for each class."""

    num_blocks = costs.shape[0]
    pattern_grid = patterns.unsqueeze(0).expand(num_blocks, -1, -1)
    gathered = _gather_pattern(costs, patterns, tables)
    gathered_class = _gather_pattern(classes, patterns, tables)
    values = []
    bytes_out = []
    indices_out = []
    for cls in range(2):
        masked = gathered.masked_fill(gathered_class != cls, torch.inf)
        value, index = masked.min(dim=-1)
        byte = torch.gather(pattern_grid, 2, index.unsqueeze(-1)).squeeze(-1)
        values.append(value)
        bytes_out.append(byte)
        indices_out.append(index)
    return torch.stack(values, dim=1), torch.stack(bytes_out, dim=1), torch.stack(indices_out, dim=1)


def _best_path(
    e1: torch.Tensor,
    e3: torch.Tensor,
    e1_byte: torch.Tensor,
    e3_byte: torch.Tensor,
    mid_costs: torch.Tensor,
    mid_classes: torch.Tensor,
    branches: torch.Tensor,
    parity: int | torch.Tensor,
    tables: TetraTables,
) -> Tuple[torch.Tensor, ...]:
    """Join the three sections and return the cheapest path.

    The middle section and the path join are evaluated in state blocks.  Each
    block's local minimum is compared against the running best by flattened
    index, so equal-cost paths keep the first path in the original
    ``(r, delta, state, branch)`` order without materializing all
    ``[rows, 2, 2, 64, 16]`` candidates at once.
    """

    num_blocks = e1.shape[0]
    device = e1.device
    if not torch.is_tensor(parity):
        parity = torch.full((num_blocks,), parity, dtype=torch.int64, device=device)
    byte = branches & 0xFF
    next_state = (branches >> 8) & 63
    best_value = torch.full((num_blocks,), torch.inf, dtype=e1.dtype, device=device)
    best_index = torch.full(
        (num_blocks,), (1 << 62), dtype=torch.int64, device=device
    )
    for state_start in range(0, 64, _BEST_PATH_STATE_BLOCK):
        state_stop = min(state_start + _BEST_PATH_STATE_BLOCK, 64)
        block_byte = byte[state_start:state_stop]
        block_next = next_state[state_start:state_stop]
        block_cost = _gather_pattern(mid_costs, block_byte, tables)
        block_class = _gather_pattern(mid_classes, block_byte, tables)
        block_size = state_stop - state_start
        for r in range(2):
            e1_r = e1[:, r, state_start:state_stop].unsqueeze(-1)
            for delta in range(2):
                r3 = parity ^ r ^ delta
                e3_r3 = torch.gather(
                    e3, 1, r3.view(-1, 1, 1).expand(num_blocks, 1, 64)
                ).squeeze(1)
                e3_selected = torch.gather(
                    e3_r3,
                    1,
                    block_next.reshape(1, -1).expand(num_blocks, -1),
                ).reshape(num_blocks, block_size, 16)
                middle = block_cost.masked_fill(block_class != delta, torch.inf)
                cost = e1_r + middle + e3_selected
                local_value, local_index = cost.reshape(
                    num_blocks, block_size * 16
                ).min(dim=1)
                full_index = (
                    r * (2 * 64 * 16)
                    + delta * (64 * 16)
                    + state_start * 16
                    + local_index
                )
                better = (local_value < best_value) | (
                    (local_value == best_value) & (full_index < best_index)
                )
                best_value = torch.where(better, local_value, best_value)
                best_index = torch.where(better, full_index, best_index)

    r = best_index // (2 * 64 * 16)
    rem = best_index % (2 * 64 * 16)
    delta = rem // (64 * 16)
    rem = rem % (64 * 16)
    state = rem // 16
    branch = rem % 16
    r3 = parity ^ r ^ delta
    s16 = next_state[state, branch]
    rows = torch.arange(num_blocks, device=device)
    byte1 = e1_byte[rows, r, state]
    byte2 = byte[state, branch]
    byte3 = e3_byte[rows, r3, s16]
    return best_value, r, delta, state, branch, r3, s16, byte1, byte2, byte3


def _repair_ranks(
    target: torch.Tensor,
    parity: int | torch.Tensor,
    byte: torch.Tensor,
    required_class: torch.Tensor,
    rank_limit: torch.Tensor,
    tables: TetraTables,
    *,
    chunk: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the nearest rank vector that is a member of the requested table.

    The unconstrained nearest vector can sit outside the 2,048-row region.  A
    two-stage local search first tries single-coordinate changes and pairs of
    unit changes; only the unresolved vectors pay for the wider pair search.
    Every candidate of a stage is evaluated in one batched tensor so the
    search costs a handful of kernels instead of one per candidate.
    """

    device = target.device
    coords = torch.arange(SECTION, device=device)
    parity = parity.unsqueeze(-1) if torch.is_tensor(parity) else parity
    offset_all = parity + 2 * ((byte.unsqueeze(-1) >> coords) & 1)
    base, _ = _nearest_rank(target, offset_all)
    num = target.shape[0]
    out_rank = base.clone()
    out_dist = torch.empty(num, dtype=torch.float32, device=device)

    value = tables.values[offset_all, base]
    base_dist = ((value.to(target.dtype) - target) ** 2).sum(dim=-1)
    base_order = tables.rank_sort_terms[coords, base].sum(dim=-1)
    base_class = tables.rank_class[base].sum(dim=-1) & 1
    base_valid = (base_class == required_class) & (base_order <= rank_limit)
    out_dist.copy_(base_dist)
    needs = (~base_valid).nonzero(as_tuple=False).flatten()
    if needs.numel() == 0:
        return out_rank, out_dist
    # The base distance is finite even when the base rank is outside the
    # table.  Clear it for every row that needs a repair so an unresolved
    # row reaches the canonical fallback instead of keeping a stale value.
    out_dist[needs] = torch.inf

    def search(index: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(index.numel(), device=device)
        candidate = (base[index].unsqueeze(1) + deltas.unsqueeze(0)).clamp_(0, 7)
        offset = offset_all[index].unsqueeze(1)
        value = tables.values[offset, candidate]
        dist = (value.to(target.dtype) - target[index].unsqueeze(1)) ** 2
        order = tables.rank_sort_terms[coords, candidate].sum(dim=-1)
        cls = tables.rank_class[candidate].sum(dim=-1) & 1
        valid = (cls == required_class[index].unsqueeze(1)) & (
            order <= rank_limit[index].unsqueeze(1)
        )
        masked = dist.sum(dim=-1).masked_fill(~valid, torch.inf)
        best = masked.argmin(dim=1)
        picked = candidate[rows, best]
        picked_dist = masked[rows, best]
        resolved = torch.isfinite(picked_dist)
        out_rank[index[resolved]] = picked[resolved]
        out_dist[index[resolved]] = picked_dist[resolved]
        return index[~resolved]

    unresolved = needs
    for start in range(0, unresolved.numel(), chunk):
        block = unresolved[start : start + chunk]
        unresolved_after = search(block, _repair_deltas(device, wide=False))
        if unresolved_after.numel():
            search(unresolved_after, _repair_deltas(device, wide=True))

    # A canonical member for any class the local search still misses.
    final = torch.nonzero(~torch.isfinite(out_dist), as_tuple=False).flatten()
    if final.numel():
        req = required_class[final]
        fallback = torch.zeros((final.numel(), SECTION), dtype=torch.int64, device=device)
        fallback[req.eq(1), 0] = 1
        out_rank[final] = fallback
        value = tables.values[offset_all[final], fallback]
        out_dist[final] = ((value.to(target.dtype) - target[final]) ** 2).sum(dim=-1)
    return out_rank, out_dist


def _pack_rank_torch(rank: torch.Tensor) -> torch.Tensor:
    key = torch.zeros(rank.shape[:-1], dtype=torch.int64, device=rank.device)
    for index in range(SECTION):
        key |= rank[..., index] << (4 * index)
    return key


_REPAIR_DELTAS: Dict[Tuple[str, bool], torch.Tensor] = {}


def _repair_deltas(device: torch.device, wide: bool) -> torch.Tensor:
    """Cached per-coordinate moves for the two repair stages.

    The narrow stage tries single-coordinate moves of up to two ranks and
    pairs of unit moves.  The wide stage keeps the singles and widens the
    pairs to two ranks each.
    """

    key = (str(device), bool(wide))
    cached = _REPAIR_DELTAS.get(key)
    if cached is not None:
        return cached
    rows: List[List[int]] = []
    for coord in range(SECTION):
        for delta in (-2, -1, 1, 2):
            row = [0] * SECTION
            row[coord] = delta
            rows.append(row)
    steps = (-2, -1, 1, 2) if wide else (-1, 1)
    for first in range(SECTION):
        for second in range(first + 1, SECTION):
            for first_step in steps:
                for second_step in steps:
                    row = [0] * SECTION
                    row[first] = first_step
                    row[second] = second_step
                    rows.append(row)
    tensor = torch.tensor(rows, dtype=torch.int64, device=device)
    _REPAIR_DELTAS[key] = tensor
    return tensor


def _pack_word(
    parity: int | torch.Tensor,
    r: torch.Tensor,
    state: torch.Tensor,
    branch: torch.Tensor,
    r3: torch.Tensor,
    s16: torch.Tensor,
    byte1: torch.Tensor,
    byte2: torch.Tensor,
    byte3: torch.Tensor,
    rank1: torch.Tensor,
    rank2: torch.Tensor,
    rank3: torch.Tensor,
    gain: torch.Tensor,
    tables: TetraTables,
) -> torch.Tensor:
    """Assemble the 48-bit word from the chosen path and rank vectors."""

    b1 = (tables.prefixes[state] == byte1.unsqueeze(-1)).to(torch.int64).argmax(dim=-1)
    b3 = (tables.suffixes[s16] == byte3.unsqueeze(-1)).to(torch.int64).argmax(dim=-1)
    b2 = ((tables.branches[state] & 0xFF) == byte2.unsqueeze(-1)).to(torch.int64).argmax(dim=-1)

    key1 = _pack_rank_torch(rank1)
    key2 = _pack_rank_torch(rank2)
    key3 = _pack_rank_torch(rank3)

    def position(key: torch.Tensor) -> torch.Tensor:
        index = torch.searchsorted(tables.row_keys, key).clamp(0, ROWS - 1)
        found = tables.row_keys[index] == key
        if not bool(found.all()):
            bad = (~found).nonzero(as_tuple=False).flatten()[0]
            rank = [(int(key[bad]) >> (4 * j)) & 0xF for j in range(SECTION)]
            cost = sum((2 * r + 1) ** 2 for r in rank)
            cls = sum(_RANK_CLASS_BITS[r] for r in rank) & 1
            raise AssertionError(
                f"a repaired rank vector is not in the table: key={int(key[bad]):#x} "
                f"rank={rank} cost={cost} class={cls}"
            )
        return tables.row_positions[index]

    pos1 = position(key1)
    pos2 = position(key2)
    pos3 = position(key3)
    i1 = pos1 - CLASS_ROWS * r
    mixed_delta = (pos2 >= CLASS_ROWS).to(torch.int64)
    i2 = torch.where(mixed_delta == 1, pos2 - 808, pos2)
    i3 = pos3 - CLASS_ROWS * r3

    word = (
        parity
        | (r << 1)
        | (state << 2)
        | (b1 << 8)
        | (i1 << 9)
        | (b2 << 20)
        | (i2 << 24)
        | (b3 << 35)
        | (i3 << 36)
        | (gain << 47)
    )
    return word & WORD_MASK


def _where(better: torch.Tensor, value: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    while better.dim() < value.dim():
        better = better.unsqueeze(-1)
    return torch.where(better, value, other)


def _encode_scale_parity(
    x: torch.Tensor,
    target: torch.Tensor,
    parity: int | torch.Tensor,
    tables: TetraTables,
) -> Dict[str, torch.Tensor]:
    """Run the trellis join and rank repair for one scale and per-row parity."""

    device = x.device
    num_blocks = x.shape[0]
    if torch.is_tensor(parity):
        parity = parity.to(device=device)
    else:
        parity = torch.full((num_blocks,), parity, dtype=torch.int64, device=device)
    costs = []
    classes = []
    for section in range(SECTIONS):
        distance, cls = _section_costs(target[:, section], parity, tables)
        costs.append(distance)
        classes.append(cls)

    e1, e1_byte, _ = _build_end_entries(costs[0], classes[0], tables.prefixes, tables)
    e3, e3_byte, _ = _build_end_entries(costs[2], classes[2], tables.suffixes, tables)
    _, r, delta, state, branch, r3, s16, byte1, byte2, byte3 = _best_path(
        e1,
        e3,
        e1_byte,
        e3_byte,
        costs[1],
        classes[1],
        tables.branches,
        parity,
        tables,
    )

    rank1, dist1 = _repair_ranks(
        target[:, 0], parity, byte1, r, tables.class_rank_limit[r], tables
    )
    rank2, dist2 = _repair_ranks(
        target[:, 1],
        parity,
        byte2,
        delta,
        torch.full_like(delta, tables.mixed_rank_limit),
        tables,
    )
    rank3, dist3 = _repair_ranks(
        target[:, 2], parity, byte3, r3, tables.class_rank_limit[r3], tables
    )

    coords = torch.arange(SECTION, device=device)
    offsets1 = parity.unsqueeze(-1) + 2 * ((byte1.unsqueeze(-1) >> coords) & 1)
    offsets2 = parity.unsqueeze(-1) + 2 * ((byte2.unsqueeze(-1) >> coords) & 1)
    offsets3 = parity.unsqueeze(-1) + 2 * ((byte3.unsqueeze(-1) >> coords) & 1)
    point_trio = torch.stack(
        (
            tables.values[offsets1, rank1],
            tables.values[offsets2, rank2],
            tables.values[offsets3, rank3],
        ),
        dim=1,
    ).reshape(num_blocks, DIM)
    point = torch.empty_like(point_trio)
    point.scatter_(1, tables.order.unsqueeze(0).expand(num_blocks, -1), point_trio)

    point_f = point.to(torch.float32)
    norm2 = (point_f * point_f).sum(dim=1)
    projection = (x * point_f).sum(dim=1) / torch.sqrt(norm2.clamp_min(1.0))
    projection = torch.where(norm2 > 0, projection, torch.full_like(projection, -torch.inf))
    return {
        "t": projection,
        "dist": dist1 + dist2 + dist3,
        "point": point,
        "parity": parity,
        "r": r,
        "delta": delta,
        "state": state,
        "branch": branch,
        "r3": r3,
        "s16": s16,
        "byte1": byte1,
        "byte2": byte2,
        "byte3": byte3,
        "rank1": rank1,
        "rank2": rank2,
        "rank3": rank3,
    }


def tetra_encode_blocks(
    x: torch.Tensor,
    row_scales: torch.Tensor,
    gain_centroids: torch.Tensor,
    tables: TetraTables,
    *,
    scale_ratios: Sequence[float] = (1.0, RATIO),
    shrinks: Sequence[float] = (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ``[N, 24]`` blocks and return ``(words, points, gains)``.

    The search follows the paper's shape-gain rule: two adaptive scales, a
    small set of target shrinks, a trellis join over both block parities, and
    a rank-vector repair that keeps the chosen vector inside the shared
    table.  It is vectorised over blocks.
    """

    device = x.device
    num_blocks = x.shape[0]
    x = x.to(torch.float32)
    row_scales = row_scales.to(torch.float32).reshape(-1)
    gain_centroids = gain_centroids.to(torch.float32).reshape(-1)

    magnitude = x.abs().amax(dim=1)
    safe_magnitude = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude))
    # Search and score in block units. Form both stored gain products in
    # float64 before rescaling to preserve the range of the intermediates.
    x = x / safe_magnitude.unsqueeze(1)
    gain_levels = (
        row_scales.double().unsqueeze(1) * gain_centroids.double()
        / safe_magnitude.double().unsqueeze(1)
    ).float()
    # Word zero is always a legal candidate.
    best_error = x.square().sum(dim=1)
    lower = ALPHA * torch.sqrt(best_error / DIM)
    lower = torch.where(magnitude > 0, lower, torch.ones_like(lower))

    best_word = torch.zeros(num_blocks, dtype=torch.int64, device=device)
    best_point = torch.zeros((num_blocks, DIM), dtype=torch.int64, device=device)
    best_gain = torch.zeros(num_blocks, dtype=torch.int64, device=device)

    configs = []
    for ratio in scale_ratios:
        scale = lower * ratio
        for shrink in shrinks:
            search_scale = scale / shrink
            configs.append((search_scale, 0))
            configs.append((search_scale, 1))

    for block_start in range(0, num_blocks, _ENCODE_BLOCK_BUDGET):
        block_stop = min(block_start + _ENCODE_BLOCK_BUDGET, num_blocks)
        block_count = block_stop - block_start
        block_x = x[block_start:block_stop]
        block_gain_levels = gain_levels[block_start:block_stop]
        block_error = best_error[block_start:block_stop]
        max_configs = max(1, _ENCODE_ROW_BUDGET // max(1, block_count))
        for start in range(0, len(configs), max_configs):
            chunk = configs[start : start + max_configs]
            count = len(chunk)
            search_scales = torch.stack(
                [config[0][block_start:block_stop] for config in chunk], dim=0
            )
            parities = torch.tensor(
                [config[1] for config in chunk], dtype=torch.int64, device=device
            ).repeat_interleave(block_count)
            x_chunk = block_x.repeat(count, 1)
            target = (x_chunk / search_scales.reshape(-1).unsqueeze(1))[
                :, tables.order
            ].reshape(count * block_count, SECTIONS, SECTION)
            candidate = _encode_scale_parity(x_chunk, target, parities, tables)
            gain_levels_chunk = block_gain_levels.repeat(count, 1)
            gain = (candidate["t"].unsqueeze(1) - gain_levels_chunk).abs().argmin(dim=1)
            word = _pack_word(
                parity=candidate["parity"],
                r=candidate["r"],
                state=candidate["state"],
                branch=candidate["branch"],
                r3=candidate["r3"],
                s16=candidate["s16"],
                byte1=candidate["byte1"],
                byte2=candidate["byte2"],
                byte3=candidate["byte3"],
                rank1=candidate["rank1"],
                rank2=candidate["rank2"],
                rank3=candidate["rank3"],
                gain=gain,
                tables=tables,
            )
            point_f = candidate["point"].to(torch.float32)
            point_norm = torch.sqrt((point_f * point_f).sum(dim=1).clamp_min(1e-12))
            strength = gain_levels_chunk.gather(1, gain.unsqueeze(1))
            recon = point_f * (strength / point_norm.unsqueeze(1))
            error = (recon - x_chunk).square().sum(dim=1)

            errors = error.reshape(count, block_count)
            words = word.reshape(count, block_count)
            points = candidate["point"].reshape(count, block_count, DIM)
            gains = gain.reshape(count, block_count)
            for index in range(count):
                better = errors[index] < block_error
                block_error = torch.where(better, errors[index], block_error)
                best_point[block_start:block_stop] = _where(
                    better, points[index], best_point[block_start:block_stop]
                )
                best_gain[block_start:block_stop] = torch.where(
                    better, gains[index], best_gain[block_start:block_stop]
                )
                best_word[block_start:block_stop] = torch.where(
                    better, words[index], best_word[block_start:block_stop]
                )

    return best_word, best_point, best_gain
