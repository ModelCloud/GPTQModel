# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lossless, projection-local NFX storage for Iterative-GPTQ."""

from dataclasses import dataclass

import torch


_ESCAPE_COMPACT_MIN_BYTES = 2 << 20


@dataclass(frozen=True)
class PackedRows:
    """NF28 source weights or NF57 projected weights with a shared escape table."""

    packed: torch.Tensor
    escapes: torch.Tensor
    base: int
    rows: torch.Tensor | None = None

    @property
    def device(self):
        return self.packed.device

    def __len__(self):
        return len(self.packed) if self.rows is None else len(self.rows)

    def __getitem__(self, index):
        # Slices keep global escape offsets. Active sets compose indices
        # without materializing the selected FP64 rows.
        if self.rows is None and isinstance(index, slice):
            return PackedRows(self.packed[index], self.escapes, self.base)
        if self.rows is not None:
            index = self.rows[index]
        elif index.dtype == torch.bool:
            index = index.nonzero().flatten()
        return PackedRows(self.packed, self.escapes, self.base, index.contiguous())

    def read(self, codes=None, steps=None, *, widen=False):
        from .gptq_cuda import _ITERATIVE

        return _ITERATIVE.op("nfx_consume")(
            self.packed, self.escapes, self.base, self.rows,
            codes.contiguous() if codes is not None else None,
            steps.contiguous() if steps is not None else None,
            self.escapes.dtype == torch.int64, widen,
        )


def _predict_nf57_overflow(matrix):
    """Estimate low-exponent escapes before scanning or packing the full matrix."""
    groups = matrix.view(-1, 8)
    if len(groups) < 65536:
        return False
    # Odd strides cover different columns of power-of-two projections.
    stride = (len(groups) // 4096) | 1
    sample = groups[stride // 2::stride]
    exponents = (sample.view(torch.int64) >> 52) & 2047
    # The full peak can only raise the lower edge of the exponent window.
    # Require twice the 1% escape budget to allow for sampling noise.
    base = 2 * ((exponents.amax() - 14) // 2)
    return bool((exponents.amin(dim=1) < base).sum() * 50 > len(sample))


def pack_rows(matrix, stats=None):
    """Keep the dense source until the complete compressed payload is usable."""
    def record(reason, used=0, stored=None):
        if stats is not None:
            for key, value in (
                (reason, 1), ("escape_groups", used), ("dense_bytes", matrix.nbytes),
                ("allocated_bytes", matrix.nbytes if stored is None else stored),
            ):
                stats[key] = stats.get(key, 0) + value

    if (
        matrix.device.type != "cuda" or torch.version.hip is not None
        or matrix.dtype not in (torch.float32, torch.float64) or not matrix.is_contiguous()
        or matrix.ndim != 2 or matrix.size(1) % 128 or not 0 < matrix.numel() < 2**31
    ):
        record("unsupported")
        return matrix
    from gptqmodel_nfx import format_for

    from .gptq_cuda import _ITERATIVE

    spec = format_for(matrix.dtype).SPEC
    pack = _ITERATIVE.op("nfx_pack")
    try:
        if matrix.dtype == torch.float64 and _predict_nf57_overflow(matrix):
            record("predicted_overflow")
            return matrix
        # Leave one exponent above the peak when aligning to NFX's even
        # window. Reserve bounded space for exceptional groups of eight.
        low, high = torch.aminmax(matrix)
        peak = torch.maximum(low.abs(), high.abs()).view(spec.int_dtype)
        exponent = (peak >> spec.mantissa_bits) & spec.exp_mask
        base = 2 * int(((exponent - 14) // 2).clamp(0, spec.max_exp_base))
        capacity = max(1, matrix.numel() // 8 // (32 if matrix.dtype == torch.float32 else 100))
        packed, escapes, count = pack(matrix, base, capacity)
        used = int(count)
    except torch.cuda.OutOfMemoryError:
        # The dense matrix is already available. No partial table escapes.
        record("oom")
        return matrix
    if used > capacity:
        record("overflow", used)
        return matrix
    # The kernel needs the bounded capacity before the escape count is known.
    # A view would pin that whole reserve for the packed weight's lifetime, so
    # copy the live rows into an exact allocation when that releases at least
    # 2 MiB. Smaller reserves stay as views: on faster GPUs the copy launch
    # costs more latency than the small allocation saves.
    reserve_bytes = capacity * escapes.element_size() * escapes.shape[1]
    live_bytes = used * escapes.element_size() * escapes.shape[1]
    if reserve_bytes - live_bytes >= _ESCAPE_COMPACT_MIN_BYTES:
        escapes = escapes[:used].clone()
    else:
        escapes = escapes[:used]
    record("packed", used, packed.nbytes + escapes.untyped_storage().nbytes())
    return PackedRows(packed, escapes, base)
