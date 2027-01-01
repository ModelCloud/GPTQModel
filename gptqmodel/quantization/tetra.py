# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tetra weight quantizer (arXiv:2609.35465), clean-room Torch implementation.

One 24-weight block becomes a 48-bit word: a 47-bit Golay/trellis label and
one gain bit.  The encoder rotates each row into an incoherent basis, fixes
one RMS scale per output row, fits two gain centroids, and runs a GPTQ-style
block loop that compensates each block's error into the remaining columns.
Columns that do not fill a whole block are kept exact.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import is_conv1d

from ..looper.named_module import NamedModule
from ..quantization.config import TetraConfig
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.metal_linalg import qr as _metal_qr
from ..utils.p2p import safe_move_to
from ..utils.triangular import solve_triangular as _solve_triangular
from .device_order import ordered_partial_devices as _ordered_partial_devices
from .gptq import recover_damped_hessian_factor
from .quantizer import _neutralize_dead_columns
from .tetra_codec import (
    DIM,
    RATIO,
    tetra_decode_words,
    tetra_encode_blocks,
    tetra_tables,
    validate_tetra_rotation_width,
)


log = setup_logger()

_HESSIAN_DTYPE = torch.float64
# Bound the float64 weight scratch used to accumulate block norms, with room
# for at least one whole block.
_BLOCK_GAIN_CHUNK_BYTES = 16 * 1024 * 1024
# Bound the temporary row buffers used by the incoherence rotation.  A
# rotation row needs two scratch planes (the working plane and the
# ping-pong butterfly plane), so this caps both together.
_ROTATION_SCRATCH_BYTES = 16 * 1024 * 1024
# Bound the row slice used to scan a Hessian for non-finite entries.
_HESSIAN_CHECK_CHUNK_BYTES = 4 * 1024 * 1024
# Bound the rows evaluated together when independent blocks are batched.
_FALLBACK_BLOCK_ROWS = 16384
_TETRA_SEARCH = {
    "fast": {"scale_ratios": (1.0,), "shrinks": (1.0, 0.7)},
    "balanced": {"scale_ratios": (1.0, RATIO), "shrinks": (1.0, 0.7)},
    "paper": {"scale_ratios": (1.0, RATIO), "shrinks": (1.0, 1.0 / RATIO, 0.7, 0.55)},
}


@dataclass
class TetraQuantResult:
    """Checkpoint payload produced by :class:`Tetra`."""

    codes: torch.Tensor              # [out_features, nblocks, 6] uint8
    row_scales: torch.Tensor         # [out_features] float32
    gain_centroids: torch.Tensor     # [2] float32
    tail: torch.Tensor               # [out_features, in_features % 24] float32
    rotation_signs: torch.Tensor     # [in_features] float32
    rotation_small: torch.Tensor     # [k, k] float32
    rotation_m: int
    rotation_k: int
    quantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


class TetraRotation:
    """The paper's incoherence rotation ``Q = (Q_odd (x) H_m) D``.

    ``m`` is the largest power of two dividing the width and ``k = n / m``.
    ``D`` is a random sign diagonal, ``H_m`` is the scaled Walsh-Hadamard
    transform, and ``Q_odd`` is a small dense orthogonal block.  ``Q_odd`` is
    stored as a ``k x k`` matrix and built with a QR decomposition, so widths
    whose odd factor exceeds ``TETRA_MAX_ROTATION_K`` are rejected instead
    of paying O(k^3) construction and O(k^2) payload per layer.
    """

    def __init__(self, n: int, seed: int):
        self.n = int(n)
        self.m, self.k = validate_tetra_rotation_width(self.n, context="TetraRotation")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        signs = torch.where(torch.randn(self.n, generator=generator) < 0, -1.0, 1.0)
        if self.k > 1:
            gaussian = torch.randn(self.k, self.k, generator=generator)
            q, r = _metal_qr(gaussian)
            diagonal = torch.diagonal(r)
            q = q * torch.where(diagonal >= 0, 1.0, -1.0).unsqueeze(0)
            small = q
        else:
            small = torch.ones((1, 1), dtype=torch.float32)
        self.signs = signs.to(torch.float32)
        self.small = small.to(torch.float32)

    def to(self, device: torch.device) -> "TetraRotation":
        self.signs = self.signs.to(device)
        self.small = self.small.to(device)
        return self

    @staticmethod
    def _normalized_butterfly(x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        width = 1
        while width < n:
            x = x.reshape(*x.shape[:-1], n // (2 * width), 2, width)
            left = x[..., 0, :]
            right = x[..., 1, :]
            x = torch.stack((left + right, left - right), dim=-2)
            x = x.reshape(*x.shape[:-3], n)
            width *= 2
        return x / math.sqrt(n)

    @staticmethod
    def _normalized_butterfly_owned(x: torch.Tensor) -> torch.Tensor:
        """Butterfly an owned tensor with one extra plane instead of a stack.

        The elementwise adds and subtracts are the same operations as the
        ``torch.stack`` path above; they write into a second ping-pong buffer
        so a stage does not allocate two full intermediates beside ``x``.
        """

        n = x.shape[-1]
        if n == 1 or not x.numel():
            return x.div_(math.sqrt(n))
        prefix = x.shape[:-1]
        work = torch.empty_like(x, memory_format=torch.contiguous_format)
        src = x
        dst = work
        width = 1
        while width < n:
            src_view = src.reshape(*prefix, n // (2 * width), 2, width)
            dst_view = dst.reshape(*prefix, n // (2 * width), 2, width)
            left = src_view[..., 0, :]
            right = src_view[..., 1, :]
            torch.add(left, right, out=dst_view[..., 0, :])
            torch.sub(left, right, out=dst_view[..., 1, :])
            src, dst = dst, src
            width *= 2
        src.div_(math.sqrt(n))
        return src

    @staticmethod
    def _wht(x: torch.Tensor, *, owned: bool = False) -> torch.Tensor:
        """Apply the normalized Walsh-Hadamard transform.

        ``owned`` allows the input buffer to be reused by the ping-pong
        butterfly; callers pass it only for a tensor they may overwrite.
        """

        n = x.shape[-1]
        if n == 1 or not x.numel():
            if owned:
                return x.div_(math.sqrt(n))
            return TetraRotation._normalized_butterfly(x)
        if x.dtype != torch.float32:
            if owned:
                return TetraRotation._normalized_butterfly_owned(x)
            return TetraRotation._normalized_butterfly(x)
        if x.device.type in ("cpu", "cuda"):
            low, high = torch.aminmax(x, dim=-1)
            peak = torch.maximum(-low, high)
        else:
            peak = x.abs().amax(dim=-1)
        # The unnormalized butterfly can grow by n before the final divide.
        wide = peak >= torch.finfo(x.dtype).max / n
        needs_wide = bool(wide.any())
        if not needs_wide and owned:
            return TetraRotation._normalized_butterfly_owned(x)
        result = TetraRotation._normalized_butterfly(x)
        if needs_wide:
            wide_device = x.device if x.device.type in ("cpu", "cuda") else torch.device("cpu")
            selected = wide.nonzero(as_tuple=True)
            precise = TetraRotation._normalized_butterfly(x[selected].to(device=wide_device, dtype=torch.float64))
            result[selected] = precise.to(device=x.device, dtype=x.dtype)
        return result

    def _transform_rows(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        *,
        inverse: bool,
    ) -> None:
        """Rotate every row of a 2-D tensor into ``target`` in bounded chunks.

        ``source`` and ``target`` may be the same tensor.  Each row is
        independent, so a row chunk keeps the temporary rotation planes below
        ``_ROTATION_SCRATCH_BYTES`` without changing per-row arithmetic.
        """

        rows, columns = source.shape
        if columns != self.n:
            raise ValueError(
                f"TetraRotation expected width {self.n}, got {columns}."
            )
        if target.shape != source.shape:
            raise ValueError(
                f"TetraRotation target shape {tuple(target.shape)} does not match "
                f"source shape {tuple(source.shape)}."
            )
        if rows == 0:
            return
        result_dtype = torch.result_type(source, self.signs)
        if target.dtype != result_dtype:
            raise ValueError(
                f"TetraRotation target dtype {target.dtype} does not match "
                f"the promoted rotation dtype {result_dtype}."
            )
        element_bytes = torch.empty((), dtype=result_dtype).element_size()
        # One owned plane plus one butterfly ping-pong plane per row.
        bytes_per_row = max(1, 2 * columns * element_bytes)
        rows_per_chunk = max(1, _ROTATION_SCRATCH_BYTES // bytes_per_row)
        if not inverse:
            for start in range(0, rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, rows)
                count = stop - start
                # The transpose view of a Hessian has column-strided rows.
                # Writing into an owned contiguous buffer avoids a hidden
                # contiguous copy in ``reshape`` while keeping the same
                # elementwise multiply.
                chunk = torch.empty(
                    (count, columns),
                    dtype=result_dtype,
                    device=source.device,
                )
                torch.mul(source[start:stop], self.signs, out=chunk)
                chunk = chunk.reshape(count, self.k, self.m)
                chunk = self._wht(chunk, owned=True)
                target[start:stop].copy_(chunk.reshape(count, self.n))
            if self.k > 1:
                # Batch the odd-factor multiply over every row, matching the
                # unchunked call's batched GEMM shape exactly.
                working = target.reshape(rows, self.k, self.m)
                if self.m > 1:
                    # The butterfly's final stage returns a contiguous plane;
                    # with m == 1 the old path preserved the source strides.
                    working = working.contiguous()
                rotated = working.transpose(1, 2) @ self.small.t()
                rotated = rotated.transpose(1, 2).reshape(rows, self.n)
                target.copy_(rotated)
                del working
                del rotated
            return

        if self.k > 1:
            # Apply the odd factor before the butterfly, over the full row
            # batch to preserve the original GEMM reduction order.
            middle = source.reshape(rows, self.k, self.m).transpose(1, 2) @ self.small
            middle = middle.transpose(1, 2)
            for start in range(0, rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, rows)
                count = stop - start
                chunk = middle[start:stop].reshape(count, self.k, self.m).clone(
                    memory_format=torch.contiguous_format
                )
                chunk = self._wht(chunk, owned=True)
                chunk = chunk.reshape(count, self.n) * self.signs
                target[start:stop].copy_(chunk)
            del middle
            return

        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            count = stop - start
            chunk = source[start:stop].clone(memory_format=torch.contiguous_format)
            chunk = chunk.reshape(count, self.k, self.m)
            chunk = self._wht(chunk, owned=True)
            chunk = chunk.reshape(count, self.n) * self.signs
            target[start:stop].copy_(chunk)

    def apply_rows(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply ``Q`` to every row of ``weight``."""

        out = torch.empty(
            weight.shape,
            dtype=torch.result_type(weight, self.signs),
            device=weight.device,
        )
        self._transform_rows(
            weight.reshape(-1, self.n),
            out.reshape(-1, self.n),
            inverse=False,
        )
        return out

    def apply_rows_(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply ``Q`` to every row of an owned, contiguous ``weight``."""

        if not weight.is_contiguous():
            raise ValueError("TetraRotation in-place rows require a contiguous tensor.")
        expected = torch.result_type(weight, self.signs)
        if expected != weight.dtype:
            raise ValueError(
                f"TetraRotation in-place rows require dtype {expected}, got {weight.dtype}."
            )
        flat = weight.reshape(-1, self.n)
        self._transform_rows(flat, flat, inverse=False)
        return weight

    def unrotate_rows(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply ``Q^T`` to every row of ``weight`` (the inverse rotation)."""

        out = torch.empty(
            weight.shape,
            dtype=torch.result_type(weight, self.signs),
            device=weight.device,
        )
        self._transform_rows(
            weight.reshape(-1, self.n),
            out.reshape(-1, self.n),
            inverse=True,
        )
        return out

    def unrotate_rows_(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply ``Q^T`` to every row of an owned, contiguous ``weight``."""

        if not weight.is_contiguous():
            raise ValueError("TetraRotation in-place rows require a contiguous tensor.")
        expected = torch.result_type(weight, self.signs)
        if expected != weight.dtype:
            raise ValueError(
                f"TetraRotation in-place rows require dtype {expected}, got {weight.dtype}."
            )
        flat = weight.reshape(-1, self.n)
        self._transform_rows(flat, flat, inverse=True)
        return weight

    def rotate_hessian(self, hessian: torch.Tensor) -> torch.Tensor:
        """Return ``Q H Q^T`` for a symmetric Hessian."""

        first = self.apply_rows(hessian)
        # Each column of ``first`` is transformed independently, so the second
        # pass can overwrite the first pass's buffer in place.
        self._transform_rows(first.t(), first.t(), inverse=False)
        return first

    def rotate_hessian_(self, hessian: torch.Tensor) -> torch.Tensor:
        """Rotate an owned Hessian in place and return it."""

        if hessian.dim() != 2 or hessian.shape[0] != hessian.shape[1]:
            raise ValueError("TetraRotation in-place Hessian rotation requires a square matrix.")
        expected = torch.result_type(hessian, self.signs)
        if expected != hessian.dtype:
            raise ValueError(
                f"TetraRotation in-place Hessian rotation requires dtype {expected}, "
                f"got {hessian.dtype}."
            )
        self._transform_rows(hessian, hessian, inverse=False)
        self._transform_rows(hessian.t(), hessian.t(), inverse=False)
        return hessian


def _block_gains(
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """Return every block's norm divided by its row scale.

    Tile over rows and whole blocks so the weight scratch fits the budget
    even when a row is wider than a tile. Each block is reduced in float64.
    """

    rows, columns = weight.shape
    nblocks = columns // block
    blocks = weight[:, : nblocks * block].reshape(rows, nblocks, block)
    scales = row_scales.to(torch.float64).expand(rows)
    scales = torch.where(scales <= 0, 1e-12, scales)
    gains = torch.empty((rows, nblocks), dtype=torch.float64, device=weight.device)
    max_blocks = max(1, _BLOCK_GAIN_CHUNK_BYTES // (block * 8))
    blocks_per_chunk = min(nblocks, max_blocks)
    rows_per_chunk = max_blocks // blocks_per_chunk
    for row_start in range(0, rows, rows_per_chunk):
        row_stop = row_start + rows_per_chunk
        chunk_scales = scales[row_start:row_stop].unsqueeze(1)
        for block_start in range(0, nblocks, blocks_per_chunk):
            block_stop = block_start + blocks_per_chunk
            # Own the scratch before squaring, including for float64 inputs.
            chunk = blocks[row_start:row_stop, block_start:block_stop].to(torch.float64, copy=True)
            chunk.square_()
            norms = chunk.sum(dim=-1).sqrt_()
            del chunk
            gains[row_start:row_stop, block_start:block_stop] = norms / chunk_scales
    return gains.flatten()


def fit_gain_centroids(
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    block: int = DIM,
    iters: int = 10,
    sample_limit: int = 262144,
) -> torch.Tensor:
    """Two-level Lloyd-Max fit of block norms relative to the row scale.

    ``row_scales`` can supply one scale per row or one shared scale.
    The fit is deterministic: when there are more gains than ``sample_limit``,
    it uses a stratified sample of the sorted gains instead of a random
    permutation, so repeated fits on the same weights are bit-identical.
    """

    nblocks = weight.shape[1] // block
    if nblocks == 0:
        return torch.ones(2, dtype=torch.float32, device=weight.device)
    gains = _block_gains(weight, row_scales, block)
    gains = gains[torch.isfinite(gains) & (gains > 0)]
    if gains.numel() == 0:
        return torch.ones(2, dtype=torch.float32, device=weight.device)
    gains, _ = torch.sort(gains, stable=True)
    if gains.numel() > sample_limit:
        # One gain from the centre of each equal-width order-statistic bin.
        index = (
            (2 * torch.arange(sample_limit, dtype=torch.int64, device=gains.device) + 1)
            * gains.numel()
        ) // (2 * sample_limit)
        gains = gains[index]
    centroids = torch.stack(
        (
            gains[gains.numel() // 4],
            gains[(3 * gains.numel()) // 4],
        )
    )
    for _ in range(iters):
        assignment = (gains.unsqueeze(1) - centroids.unsqueeze(0)).abs().argmin(dim=1)
        for index in range(2):
            assigned = gains[assignment == index]
            if assigned.numel():
                centroids[index] = assigned.mean()
            del assigned
        centroids, _ = torch.sort(centroids, stable=True)
    return centroids.to(torch.float32)


def _pack_codes(words: torch.Tensor) -> torch.Tensor:
    """Pack ``[out, nblocks]`` 48-bit words into ``[out, nblocks, 6]`` bytes."""

    if sys.byteorder == "little" and words.dtype == torch.int64 and words.device.type in ("cpu", "cuda"):
        octets = words.contiguous().view(-1).view(torch.uint8).view(*words.shape, 8)
        return octets[..., :6].clone(memory_format=torch.contiguous_format)

    codes = torch.empty((*words.shape, 6), dtype=torch.uint8, device=words.device)
    for index in range(6):
        codes[..., index] = ((words >> (8 * index)) & 0xFF).to(torch.uint8)
    return codes


class Tetra:
    """Torch Tetra quantizer for one ``nn.Linear`` or ``Conv1D``."""

    search_options = _TETRA_SEARCH
    config_cls = TetraConfig
    codec_tables = staticmethod(tetra_tables)
    encode_blocks = staticmethod(tetra_encode_blocks)
    decode_words = staticmethod(tetra_decode_words)

    def __init__(self, module: nn.Module, qcfg: Optional[TetraConfig] = None):
        self.qcfg = qcfg if qcfg is not None else self.config_cls()
        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)
        self._validate_module(self.layer)

        weight = self.layer.weight
        if is_conv1d(self.layer):
            self.rows, self.columns = weight.shape[1], weight.shape[0]
        else:
            self.rows, self.columns = weight.shape[0], weight.shape[1]
        # The rotation's dense odd factor is paid once per layer at quantization
        # time, so reject an oversized width here instead of after calibration.
        validate_tetra_rotation_width(self.columns, context=f"Tetra: `{self.name}`")
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._materialized_samples = 0
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None
        self.quant_result: Optional[TetraQuantResult] = None

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not (isinstance(module, nn.Linear) or is_conv1d(module)):
            raise ValueError(
                f"Tetra supports only `nn.Linear` and `transformers.Conv1D` layers, got "
                f"`{module.__class__.__name__}`."
            )

    def free(self) -> None:
        self.H2 = None
        self._materialized_samples = 0
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
        """Accumulate ``H = mean(x^T x)`` for one calibration batch."""

        del out
        if inp.dim() == 0:
            raise ValueError("Tetra.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"Tetra.add_batch expected {self.columns} input features, got {inp.shape[-1]}."
            )
        inp = inp.reshape(-1, self.columns).t().to(dtype=_HESSIAN_DTYPE)
        device = inp.device
        with self.lock:
            self.fwd_counter += 1
            partial = self._device_hessian_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=device
                )
                self._device_hessian_partials[device] = partial
            partial.addmm_(inp, inp.t(), beta=1.0, alpha=1.0)
            self._device_sample_counts[device] = (
                self._device_sample_counts.get(device, 0) + inp.shape[1]
            )
            self.nsamples += inp.shape[1]

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge the per-device partials into one mean Hessian."""

        target = torch.device(self.dev if target_device is None else target_device)
        pending = sum(self._device_sample_counts.values())
        total = self._materialized_samples + pending
        if total == 0:
            self.H2 = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target
            )
            self.nsamples = 0
            return self.H2
        if pending == 0:
            if self.H2 is not None:
                self.nsamples = self._materialized_samples
                return safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE)
            self._materialized_samples = 0
            self.H2 = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target
            )
            self.nsamples = 0
            return self.H2

        if self._materialized_samples and self.H2 is not None:
            merged = safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE)
            merged = merged * float(self._materialized_samples)
        else:
            self._materialized_samples = 0
            merged = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target
            )
        for device in _ordered_partial_devices(self._device_hessian_partials):
            partial = self._device_hessian_partials.pop(device)
            merged.add_(safe_move_to(partial, target, dtype=_HESSIAN_DTYPE))
            del partial
        merged.div_(float(total))
        self.H2 = merged
        self.nsamples = total
        self._materialized_samples = total
        self._device_sample_counts.clear()
        return self.H2

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if is_conv1d(self.layer):
            weight = weight.t()
        return weight

    def adopt_hessian_from(self, leader: "Tetra") -> None:
        """Replace this task's Hessian with a private copy of ``leader``'s.

        Sibling projections of one shared-input group see the same activation
        rows, so their float64 means are identical.  ``quantize_weight`` may
        normalize the buffer in place, so the follower keeps an independent
        copy instead of aliasing the leader.
        """

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"Tetra: cannot share a Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )

        source = leader.materialize_hessian(self.dev)
        with leader.lock:
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            materialized_samples = leader._materialized_samples
            copy = safe_move_to(
                source.detach(),
                self.dev,
                dtype=_HESSIAN_DTYPE,
                copy=True,
            )

        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._materialized_samples = materialized_samples
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    def _target_dtype(self) -> torch.dtype:
        dtype = self.layer.weight.data.dtype if self.layer is not None else torch.float32
        return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

    @staticmethod
    def _hessian_is_usable(hessian: torch.Tensor) -> bool:
        rows, columns = hessian.shape
        row_bytes = max(1, columns * hessian.element_size())
        rows_per_chunk = max(1, _HESSIAN_CHECK_CHUNK_BYTES // row_bytes)
        finite = True
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            if not bool(torch.isfinite(hessian[start:stop]).all()):
                finite = False
                break
        nonzero = torch.diagonal(hessian).abs().sum() > 0
        return bool(finite and bool(nonzero))

    @torch.no_grad()
    def quantize(self) -> Tuple[TetraQuantResult, float, float]:
        """Run Tetra and return ``(result, duration_seconds, loss)``."""

        start = time.time()
        hessian = self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(self.dev)
        self.free()
        # Release the float64 calibration buffer before the solver starts.  The
        # FP32 Hessian is the only copy the block loop consumes.
        hessian = hessian.to(dtype=torch.float32)
        result, loss = self.quantize_weight(weight, hessian, owns_hessian=True)
        duration = time.time() - start
        result.stats["loss"] = loss
        result.stats["nsamples"] = self.nsamples
        result.stats["duration"] = duration
        self.quant_result = result
        return result, duration, loss

    def _prepare_rotation(self, weight: torch.Tensor, *, inplace: bool = False):
        """Return weights in coding coordinates and the matching activation transform."""
        rotation = TetraRotation(weight.shape[1], int(self.qcfg.rotation_seed)).to(weight.device)
        if inplace:
            return rotation.apply_rows_(weight), rotation
        return rotation.apply_rows(weight), rotation

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> Tuple[TetraQuantResult, float]:
        """Quantize ``weight`` ``[out, in]`` with ``hessian`` ``[in, in]``."""

        # The lattice search and error feedback use a fixed FP32 working
        # representation regardless of the model's ambient autocast policy.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            return self._quantize_weight(weight, hessian, target_dtype, owns_hessian=owns_hessian)

    def _quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        target_dtype: Optional[torch.dtype],
        *,
        owns_hessian: bool,
    ) -> Tuple[TetraQuantResult, float]:
        target_dtype = self._target_dtype() if target_dtype is None else target_dtype
        qcfg = self.qcfg
        device = weight.device
        rows, columns = weight.shape
        nblocks = columns // DIM
        tail = columns % DIM

        self.fallback_used = False
        fallback_requested = should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        work_weight = weight.to(
            dtype=torch.float32,
            copy=True,
            memory_format=torch.contiguous_format,
        )
        if fallback_requested:
            self.fallback_used = True
            log.warn(
                f"Tetra: `{self.name}` observed {self.nsamples} calibration tokens, below the "
                f"configured fallback {self.fallback!r}; encoding each block independently "
                "without Hessian compensation."
            )
            factor = None
            used_damp = 0.0
        else:
            source_hessian = hessian
            hessian = hessian.to(device=device, dtype=torch.float32)
            if not owns_hessian and hessian is source_hessian:
                hessian = hessian.clone()
            del source_hessian
            if not self._hessian_is_usable(hessian):
                log.warn(
                    f"Tetra: `{self.name}` has no usable Hessian (samples={self.nsamples}); "
                    "using the identity Hessian."
                )
                hessian = torch.eye(columns, dtype=torch.float32, device=device)
                self.fallback_used = True

            _neutralize_dead_columns(hessian, work_weight)

        if nblocks:
            weight_rot, rotation = self._prepare_rotation(work_weight, inplace=True)
            del work_weight
        else:
            weight_rot, rotation = self._prepare_rotation(work_weight)
        if not fallback_requested:
            hessian_rot = rotation.rotate_hessian_(hessian)
            del hessian

        if nblocks == 0:
            codes = torch.zeros((rows, 0, 6), dtype=torch.uint8, device=device)
            row_scales = torch.ones(rows, dtype=torch.float32, device=device)
            centroids = torch.ones(2, dtype=torch.float32, device=device)
            tail_weight = weight_rot
            quantized = work_weight
            return (
                TetraQuantResult(
                    codes=codes.cpu(),
                    row_scales=row_scales.cpu(),
                    gain_centroids=centroids.cpu(),
                    tail=tail_weight.cpu(),
                    rotation_signs=rotation.signs.cpu(),
                    rotation_small=rotation.small.cpu(),
                    rotation_m=rotation.m,
                    rotation_k=rotation.k,
                    quantized_weight=quantized.to(target_dtype),
                    stats={"fallback": self.fallback_used, "damp": 0.0},
                ),
                0.0,
            )

        packed_columns = weight_rot[:, : nblocks * DIM]
        magnitude = packed_columns.abs().amax(dim=1)
        zero_rows = magnitude == 0
        unit_weights = packed_columns / torch.where(zero_rows, 1.0, magnitude).unsqueeze(1)
        row_scales = torch.sqrt(unit_weights.square_().sum(dim=1) / nblocks) * magnitude
        # Keep the existing zero-row placeholder, and floor nonzero rows only
        # at the smallest positive scale the checkpoint dtype can represent.
        limits = torch.finfo(row_scales.dtype)
        row_scales = torch.where(zero_rows, 1e-12, row_scales.clamp_min(limits.tiny * limits.eps))
        del unit_weights
        if not bool(torch.isfinite(row_scales).all()):
            raise ValueError(f"Tetra: row scales for {self.name!r} cannot be stored as finite float32 values.")
        centroids = fit_gain_centroids(weight_rot, row_scales)

        if not fallback_requested:
            factor, used_damp = recover_damped_hessian_factor(
                hessian_rot,
                damp_percent=float(qcfg.percdamp),
                damp_auto_increment=float(qcfg.damp_auto_increment),
                name=self.name,
            )
            del hessian_rot
            if factor is None:
                raise RuntimeError(
                    f"Tetra: Hessian for `{self.name}` is not positive definite; "
                    "increase `percdamp` or provide more calibration data."
                )

        tables = self.codec_tables(device)
        search = self.search_options.get(qcfg._search_preset, self.search_options["balanced"])
        working = weight_rot
        words = torch.zeros((rows, nblocks), dtype=torch.int64, device=device)

        if factor is None:
            # Without Hessian compensation the 24-column blocks are
            # independent. Batch them in bounded row chunks instead of
            # dispatching once per block.
            block_budget = max(1, _FALLBACK_BLOCK_ROWS // max(1, rows))
            for block_start in range(0, nblocks, block_budget):
                block_stop = min(block_start + block_budget, nblocks)
                block_count = block_stop - block_start
                start = block_start * DIM
                end = block_stop * DIM
                blocks = working[:, start:end].reshape(rows * block_count, DIM)
                block_scales = row_scales.repeat_interleave(block_count)
                block_words, _, _ = self.encode_blocks(
                    blocks,
                    block_scales,
                    centroids,
                    tables,
                    **search,
                )
                words[:, block_start:block_stop] = block_words.reshape(
                    rows, block_count
                )
                decoded, _ = self.decode_words(
                    block_words, block_scales, centroids, tables
                )
                working[:, start:end].copy_(
                    decoded.reshape(rows, block_count * DIM)
                )
        else:
            for block_index in range(nblocks):
                start = block_index * DIM
                end = start + DIM
                block = working[:, start:end]
                block_words, _, _ = self.encode_blocks(
                    block,
                    row_scales,
                    centroids,
                    tables,
                    **search,
                )
                words[:, block_index] = block_words
                decoded, _ = self.decode_words(
                    block_words, row_scales, centroids, tables
                )
                error = block - decoded
                # The untouched columns include the exact tail: it is unquantized,
                # so it can absorb the block error without adding any of its own.
                if end < columns:
                    block_factor = factor[start:end, start:end]
                    scaled = _solve_triangular(
                        block_factor.t(), error.t(), upper=False
                    ).t()
                    working[:, end:] -= scaled @ factor[start:end, end:]

                # Feedback has consumed the current block. Keep its decoded values
                # in place so final replay can also use the compensated tail.
                block.copy_(decoded)

        del factor
        tail_cpu = working[:, nblocks * DIM :].to(
            "cpu", copy=True, memory_format=torch.contiguous_format
        )
        quantized = rotation.unrotate_rows_(working)

        energy = torch.zeros((), dtype=torch.float64, device=weight.device)
        error = torch.zeros_like(energy)
        for source_rows, replay_rows in zip(weight.split(256), quantized.split(256), strict=True):
            source = source_rows.to(torch.float64, copy=True)
            delta = replay_rows.to(torch.float64, copy=True).sub_(source)
            energy += source.square_().sum()
            error += delta.square_().sum()
        loss = float(error / energy.clamp_min_(torch.finfo(torch.float64).tiny))

        codes = _pack_codes(words)
        return (
            TetraQuantResult(
                codes=codes.cpu(),
                row_scales=row_scales.cpu(),
                gain_centroids=centroids.cpu(),
                tail=tail_cpu,
                rotation_signs=rotation.signs.cpu(),
                rotation_small=rotation.small.cpu(),
                rotation_m=rotation.m,
                rotation_k=rotation.k,
                quantized_weight=quantized.to(target_dtype),
                stats={
                    "fallback": self.fallback_used,
                    "damp": used_damp,
                    "nblocks": nblocks,
                    "tail": tail,
                    "search_effort": qcfg._search_preset,
                },
            ),
            loss,
        )
