# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room AQLM additive-vector quantizer for one linear layer.

The implementation follows the published AQLM objective and search stages:
shared per-layer codebooks, one output-row scale, residual k-means
initialization, deterministic beam search over the discrete codes, and Adam
updates of the continuous codebooks/scales.  It is deliberately independent of
the authors' reference implementation; the only shared contract is the public
packed layout described in :mod:`gptqmodel.quantization.aqlm_codec`.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.named_module import NamedModule
from ..utils.deterministic_order import deterministic_topk
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .aqlm_codec import (
    AQLM_CODE_LAYOUT_SIGNED,
    AQLMQuantResult,
    decode_aqlm_weight,
    pack_codebook_indices,
    validate_aqlm_shapes,
    validate_code_layout,
)
from .device_order import ordered_partial_devices


log = setup_logger()

_HESSIAN_DTYPE = torch.float64
_WORK_DTYPE = torch.float32
_ROW_CHUNK_BYTES = 64 * 1024 * 1024
_TEMPORARY_CHUNK_BYTES = 32 * 1024 * 1024
_ACTIVATION_CHUNK_BYTES = 8 * 1024 * 1024
_ERROR_ROW_BYTES = 24 * 1024 * 1024
_ERROR_SCALE_BYTES = 4 * 1024 * 1024
_ERROR_INDEX_BYTES = 4 * 1024 * 1024
_FINITENESS_CHUNK_BYTES = 16 * 1024 * 1024
_SOLVER_FINITENESS_BYTES = 64 * 1024 * 1024
_HESSIAN_TILE_ROWS = 1024
_ADAM_EPS = 1e-8


def _argmin_rows(dist: torch.Tensor) -> torch.Tensor:
    """Return the first column attaining the row minimum.

    ``torch.argmin`` does not document a tie order across devices.  Selecting
    the smallest column index among equal minima gives the same tie rule as a
    stable sort without relying on backend ordering.
    """
    rows, columns = dist.shape
    if rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=dist.device)
    # Bound the integer mask plane to one million elements.  The column index
    # fits in int32 for every AQLM codebook, so the masked plane is half the
    # width of an int64 index plane.
    row_chunk = max(1, min(rows, (1 << 20) // max(1, columns)))
    positions = torch.arange(columns, dtype=torch.int32, device=dist.device)
    if row_chunk >= rows:
        min_values = dist.amin(dim=1, keepdim=True)
        equal = dist.eq(min_values)
        masked = torch.where(equal, positions[None, :], columns)
        return masked.amin(dim=1).to(torch.int64)
    best = torch.empty((rows,), dtype=torch.int64, device=dist.device)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        chunk = dist[start:stop]
        min_values = chunk.amin(dim=1, keepdim=True)
        equal = chunk.eq(min_values)
        masked = torch.where(equal, positions[None, :], columns)
        best[start:stop] = masked.amin(dim=1)
    return best


def _row_chunk_size(num_centers: int, vector_len: int, *, byte_budget: int = _ROW_CHUNK_BYTES) -> int:
    # Distance matrix (float32), equality mask (bool), and masked positions
    # (int64) are the largest transient tensors in one assignment chunk.
    per_row_bytes = max(1, num_centers * (vector_len * 4 + 1 + 8))
    return max(1, min(1024, byte_budget // per_row_bytes))


def _temporary_chunk_rows(
    columns: int,
    *,
    itemsize: int,
    stages: int = 1,
    byte_budget: int = _TEMPORARY_CHUNK_BYTES,
) -> int:
    """Rows whose ``stages`` intermediate planes fit the transient budget."""
    per_row_bytes = max(1, int(columns) * int(itemsize) * max(1, int(stages)))
    return max(1, int(byte_budget) // per_row_bytes)


def _all_finite(
    tensor: torch.Tensor,
    *,
    byte_budget: int = _FINITENESS_CHUNK_BYTES,
) -> bool:
    """Check finiteness without materializing a full ``abs`` plane.

    ``torch.isfinite`` and ``torch.isinf`` allocate a working plane the shape
    and dtype of their input.  For a large 2-D weight or Hessian that is a
    second full plane solely to answer a boolean.  Row chunks bound both the
    working plane and the boolean result; scalar and small tensors keep the
    direct check.
    """
    if tensor.numel() == 0:
        return True
    if tensor.dim() != 2:
        return not (bool(torch.isnan(tensor).any()) or bool(torch.isinf(tensor).any()))
    rows, columns = tensor.shape
    # ``isinf`` temporarily allocates an input-width plane and returns a bool
    # plane, so budget one input element plus one result byte per column.
    per_row_bytes = max(1, columns * (tensor.element_size() + 1))
    chunk_rows = max(1, int(byte_budget) // per_row_bytes)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = tensor[start:stop]
        if chunk.is_cuda:
            # ``isfinite`` fuses the two predicates into one device sync.
            if not bool(torch.isfinite(chunk).all()):
                return False
        elif bool(torch.isnan(chunk).any()) or bool(torch.isinf(chunk).any()):
            return False
    return True


def _symmetrize_hessian_inplace(hessian: torch.Tensor) -> None:
    """Replace ``H`` by ``0.5 * (H + H.T)`` one bounded tile at a time.

    The arithmetic is the same FP64 add-then-halve as the previous full-plane
    expression.  Only one ``tile x tile`` temporary is live, so an owned
    ``I x I`` Hessian can be normalized without a second full FP64 copy.
    """
    size = hessian.shape[0]
    tile = _HESSIAN_TILE_ROWS
    for row_start in range(0, size, tile):
        row_stop = min(row_start + tile, size)
        diagonal = hessian[row_start:row_stop, row_start:row_stop]
        symmetric = diagonal + diagonal.t()
        symmetric.mul_(0.5)
        diagonal.copy_(symmetric)
        for column_start in range(row_stop, size, tile):
            column_stop = min(column_start + tile, size)
            block = hessian[row_start:row_stop, column_start:column_stop]
            transpose = hessian[column_start:column_stop, row_start:row_stop]
            symmetric = block + transpose.t()
            symmetric.mul_(0.5)
            block.copy_(symmetric)
            transpose.copy_(symmetric.t())


def _assign_centers(
    vectors: torch.Tensor,
    centers: torch.Tensor,
    *,
    chunk_rows: Optional[int] = None,
) -> torch.Tensor:
    """Assign each row of ``vectors`` to its deterministic nearest center."""
    if vectors.numel() == 0:
        return torch.empty((vectors.shape[0],), dtype=torch.int64, device=vectors.device)
    rows = vectors.shape[0]
    centers_count = centers.shape[0]
    if chunk_rows is None:
        chunk_rows = _row_chunk_size(centers_count, vectors.shape[-1])
    result = torch.empty((rows,), dtype=torch.int64, device=vectors.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        # Direct differences avoid the cancellation in ||x||^2 + ||c||^2 - 2xc.
        differences = vectors[start:stop, None, :] - centers[None, :, :]
        # The subtraction owns its storage. Release it before building tie masks.
        distances = differences.square_().sum(dim=-1)
        del differences
        result[start:stop] = _argmin_rows(distances)
        del distances
    return result


def _segment_sum_by_index(
    values: torch.Tensor,
    indices: torch.Tensor,
    num_buckets: int,
    *,
    return_counts: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Deterministically sum rows of ``values`` by integer bucket.

    Sorting by bucket with ``stable=True`` fixes the within-bucket order on
    every device; ``segment_reduce`` then avoids floating-point atomics.
    """
    if values.shape[0] == 0:
        sums = torch.zeros(
            (num_buckets, *values.shape[1:]),
            dtype=values.dtype,
            device=values.device,
        )
        counts = torch.zeros((num_buckets,), dtype=torch.int64, device=values.device)
        return sums, counts if return_counts else None

    order = torch.argsort(indices, stable=True)
    sorted_values = values.index_select(0, order)
    counts = torch.bincount(indices, minlength=num_buckets)
    nonempty = counts > 0
    sums = torch.zeros(
        (num_buckets, *values.shape[1:]),
        dtype=values.dtype,
        device=values.device,
    )
    if nonempty.any():
        lengths = counts[nonempty]
        reduced = torch.segment_reduce(sorted_values, "sum", lengths=lengths)
        sums[nonempty] = reduced
    return sums, counts if return_counts else None


def _sample_indices(total: int, count: int, seed: int, device: torch.device) -> torch.Tensor:
    if count >= total:
        return torch.arange(total, dtype=torch.int64, device=device)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    picked = torch.randperm(total, generator=generator, dtype=torch.int64)[:count]
    return picked.to(device=device)


def _fit_kmeans(
    vectors: torch.Tensor,
    num_centers: int,
    *,
    iterations: int,
    seed: int,
    sample_limit: int,
) -> torch.Tensor:
    """Fit deterministic Euclidean k-means centers on a bounded sample."""
    if vectors.shape[0] == 0:
        return torch.zeros((num_centers, vectors.shape[-1]), dtype=vectors.dtype, device=vectors.device)

    sample_count = min(
        vectors.shape[0],
        max(1, int(sample_limit), int(num_centers)),
    )
    if sample_count < vectors.shape[0]:
        sample = vectors.index_select(0, _sample_indices(vectors.shape[0], sample_count, seed, vectors.device))
    else:
        sample = vectors

    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    if sample.shape[0] >= num_centers:
        order = torch.randperm(sample.shape[0], generator=generator, dtype=torch.int64)
        initial = order[:num_centers].to(sample.device)
        centers = sample.index_select(0, initial).clone()
    else:
        centers = torch.zeros((num_centers, vectors.shape[-1]), dtype=vectors.dtype, device=vectors.device)
        centers[: sample.shape[0]] = sample

    for _ in range(max(0, int(iterations))):
        assignment = _assign_centers(sample, centers)
        sums, counts = _segment_sum_by_index(sample, assignment, num_centers, return_counts=True)
        nonempty = counts > 0
        updated = centers.clone()
        if nonempty.any():
            updated[nonempty] = sums[nonempty] / counts[nonempty].to(centers.dtype).unsqueeze(1)
        centers = updated
    return centers


def _hessian_usable(hessian: torch.Tensor) -> bool:
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        return False
    if not _all_finite(hessian, byte_budget=_SOLVER_FINITENESS_BYTES):
        return False
    diagonal = hessian.diagonal()
    if bool((diagonal < 0).any()):
        return False
    return bool(diagonal.sum() > 0)


def _adam_update(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    max_second_moment: Optional[torch.Tensor],
    step: int,
    *,
    learning_rate: float,
    beta1: float,
    beta2: float,
    amsgrad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], bool]:
    """Apply one deterministic Adam step and return updated state.

    The final boolean is false when the proposed parameter is non-finite; in
    that case the caller keeps the previous parameter and state.
    """
    if not bool(torch.isfinite(gradient).all()):
        return parameter, first_moment, second_moment, max_second_moment, False

    first = first_moment.mul(beta1).add(gradient, alpha=1.0 - beta1)
    second = second_moment.mul(beta2).addcmul(gradient, gradient, value=1.0 - beta2)
    max_second = max_second_moment
    if amsgrad:
        if max_second is None:
            max_second = second.clone()
        else:
            max_second = torch.maximum(max_second, second)
        denominator_source = max_second
    else:
        denominator_source = second

    bias_correction1 = 1.0 - beta1**step
    bias_correction2 = 1.0 - beta2**step
    denominator = denominator_source.sqrt() / math.sqrt(bias_correction2) + _ADAM_EPS
    update = learning_rate * (first / bias_correction1) / denominator
    proposed = parameter - update
    if not bool(torch.isfinite(proposed).all()):
        return parameter, first_moment, second_moment, max_second_moment, False
    return proposed, first, second, max_second, True


class AQLM:
    """Torch AQLM solver for one ``nn.Linear`` or ``Conv1D`` projection."""

    def __init__(self, module: nn.Module, qcfg: Optional[Any] = None):
        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)

        if not isinstance(self.layer, (nn.Linear, Conv1D)):
            raise ValueError(f"AQLM supports only `nn.Linear` and `Conv1D`, got `{self.layer.__class__.__name__}`.")
        if not isinstance(getattr(self.layer, "weight", None), torch.Tensor):
            raise ValueError("AQLM requires a layer with a 2-D `weight` tensor.")

        self.qcfg = qcfg
        weight = self.layer.weight
        if weight.ndim != 2:
            raise ValueError(f"AQLM requires a 2-D weight matrix, got {tuple(weight.shape)}.")
        if isinstance(self.layer, Conv1D):
            self.rows, self.columns = int(weight.shape[1]), int(weight.shape[0])
        else:
            self.rows, self.columns = int(weight.shape[0]), int(weight.shape[1])

        self.num_codebooks = int(getattr(qcfg, "num_codebooks", 1))
        self.nbits_per_codebook = int(getattr(qcfg, "nbits_per_codebook", 16))
        self.in_group_size = int(getattr(qcfg, "in_group_size", 8))
        self.out_group_size = int(getattr(qcfg, "out_group_size", 1))
        self.scale_nbits = int(getattr(qcfg, "scale_nbits", 0))
        self.codebook_value_nbits = int(getattr(qcfg, "codebook_value_nbits", 16))

        if self.out_group_size != 1:
            raise ValueError("AQLM supports only `out_group_size=1`.")
        if self.scale_nbits != 0:
            raise ValueError("AQLM supports only `scale_nbits=0`.")
        if self.codebook_value_nbits != 16:
            raise ValueError("AQLM supports only `codebook_value_nbits=16`.")
        if self.num_codebooks < 1:
            raise ValueError("AQLM requires `num_codebooks >= 1`.")
        if self.nbits_per_codebook not in (8, 12, 16):
            raise ValueError(f"AQLM supports `nbits_per_codebook` in (8, 12, 16), got {self.nbits_per_codebook}.")
        if self.in_group_size <= 0:
            raise ValueError("AQLM requires a positive `in_group_size`.")
        if self.columns % self.in_group_size != 0:
            raise ValueError(
                f"AQLM requires `in_features` ({self.columns}) to be divisible by "
                f"`in_group_size` ({self.in_group_size}); no padding is applied."
            )

        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._materialized_samples = 0
        self.fallback = getattr(qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None
        self.quant_result: Optional[AQLMQuantResult] = None

    # ------------------------------------------------------------------
    # Hessian capture
    # ------------------------------------------------------------------
    def free(self) -> None:
        self.H2 = None
        self._materialized_samples = 0
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
        """Accumulate the unnormalized Gram ``sum X^T X`` for one batch."""
        del out
        if inp.dim() == 0:
            raise ValueError("AQLM.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(f"AQLM.add_batch expected {self.columns} input features, got {inp.shape[-1]}.")
        rows_view = inp.reshape(-1, self.columns)
        if rows_view.shape[0] == 0:
            return
        device = rows_view.device
        chunk_rows = _temporary_chunk_rows(
            self.columns,
            itemsize=8,
            byte_budget=_ACTIVATION_CHUNK_BYTES,
        )
        # FP64 inputs need no widening copy, and small batches keep the
        # original single-GEMM path bit for bit.  A large low-precision
        # calibration batch is widened in bounded row chunks so the full FP64
        # activation plane never exists beside the Hessian.
        single_gemm = rows_view.dtype == _HESSIAN_DTYPE or rows_view.shape[0] <= chunk_rows
        with self.lock:
            self.fwd_counter += 1
            partial = self._device_hessian_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns),
                    dtype=_HESSIAN_DTYPE,
                    device=device,
                )
                self._device_hessian_partials[device] = partial
            if single_gemm:
                flat = rows_view.to(dtype=_HESSIAN_DTYPE)
                partial.addmm_(flat.t(), flat)
            else:
                for start in range(0, rows_view.shape[0], chunk_rows):
                    stop = min(start + chunk_rows, rows_view.shape[0])
                    flat = rows_view[start:stop].to(dtype=_HESSIAN_DTYPE)
                    partial.addmm_(flat.t(), flat)
                    del flat
            self._device_sample_counts[device] = self._device_sample_counts.get(device, 0) + int(rows_view.shape[0])
            self.nsamples += int(rows_view.shape[0])

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge partial Gram matrices and return the mean Hessian ``X^T X / T``."""
        target = torch.device(self.dev if target_device is None else target_device)
        pending_samples = sum(self._device_sample_counts.values())
        total = self._materialized_samples + pending_samples
        if total == 0:
            self.H2 = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target)
            self.nsamples = 0
            return self.H2

        if pending_samples == 0:
            if self.H2 is not None:
                self.nsamples = self._materialized_samples
                if self.H2.device == target and self.H2.dtype == _HESSIAN_DTYPE:
                    return self.H2
                return safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE, copy=True)
            self.H2 = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target)
            self._materialized_samples = 0
            self.nsamples = 0
            return self.H2

        if self._materialized_samples and self.H2 is not None:
            if self.H2.device == target and self.H2.dtype == _HESSIAN_DTYPE:
                merged = self.H2
            else:
                merged = safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE, copy=True)
            merged.mul_(float(self._materialized_samples))
            partial_devices = ordered_partial_devices(self._device_hessian_partials)
        else:
            self._materialized_samples = 0
            partial_devices = ordered_partial_devices(self._device_hessian_partials)
            first = partial_devices[0] if partial_devices else None
            first_partial = None if first is None else self._device_hessian_partials[first]
            if first_partial is not None and first_partial.device == target and first_partial.dtype == _HESSIAN_DTYPE:
                # Reuse the first partial as the accumulator. Adding it to a
                # zero buffer would have produced exactly this tensor, so the
                # remaining additions keep their deterministic device order.
                merged = self._device_hessian_partials.pop(first)
                merged.add_(0.0)
                partial_devices = partial_devices[1:]
            else:
                merged = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target)

        for device in partial_devices:
            partial = self._device_hessian_partials.pop(device)
            if partial.device == target and partial.dtype == _HESSIAN_DTYPE:
                merged.add_(partial)
            else:
                merged.add_(safe_move_to(partial, target, dtype=_HESSIAN_DTYPE))
            del partial
        merged.div_(float(total))
        self.H2 = merged
        self._materialized_samples = total
        self.nsamples = total
        self._device_sample_counts.clear()
        return self.H2

    def adopt_hessian_from(self, leader: "AQLM") -> None:
        """Copy a leader's materialized Hessian for a shared-input sibling."""
        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"AQLM: cannot share a Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )
        source = leader.materialize_hessian(self.dev)
        with leader.lock:
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            materialized_samples = leader._materialized_samples
            copy = safe_move_to(source.detach(), self.dev, dtype=_HESSIAN_DTYPE, copy=True)
        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._materialized_samples = materialized_samples
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    # ------------------------------------------------------------------
    # Solver helpers
    # ------------------------------------------------------------------
    def _target_dtype(self) -> torch.dtype:
        dtype = self.layer.weight.dtype if self.layer is not None else torch.float32
        return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if isinstance(self.layer, Conv1D):
            weight = weight.t()
        return weight

    def _optimizer_settings(self) -> Tuple[float, float, bool]:
        profile = str(getattr(self.qcfg, "optimizer_profile", "paper"))
        beta1 = float(getattr(self.qcfg, "beta1", 0.90 if profile == "paper" else 0.0))
        beta2 = float(getattr(self.qcfg, "beta2", 0.95))
        amsgrad = bool(getattr(self.qcfg, "amsgrad", False))
        if profile == "reference":
            beta1, beta2, amsgrad = 0.0, 0.95, True
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("AQLM Adam betas must be in [0, 1).")
        return beta1, beta2, amsgrad

    def _initial_scales(self, weight32: torch.Tensor) -> torch.Tensor:
        out_features, in_features = weight32.shape
        row_norms = torch.empty((out_features,), dtype=_WORK_DTYPE, device=weight32.device)
        positive = torch.empty((out_features,), dtype=torch.bool, device=weight32.device)
        chunk_rows = _temporary_chunk_rows(in_features, itemsize=8)
        max_finite = torch.finfo(_WORK_DTYPE).max
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            norms64 = torch.linalg.vector_norm(
                weight32[start:stop].to(torch.float64),
                dim=1,
            )
            positive[start:stop] = norms64 > 0
            norms64.clamp_(max=max_finite)
            row_norms[start:stop].copy_(norms64)
        scales = row_norms
        scales = torch.where(positive & (scales == 0), torch.ones_like(scales), scales)
        # A zero row has a zero scale, so any codebook assignment reconstructs
        # exactly zero without depending on a nonzero center being present.
        scales = torch.where(~positive, torch.zeros_like(scales), scales)
        if not bool(torch.isfinite(scales).all()):
            raise ValueError("AQLM: row scale initialization produced non-finite values.")
        return scales

    def _initialize_codes(
        self,
        weight32: torch.Tensor,
        scales: torch.Tensor,
        *,
        num_codebooks: int,
        codebook_size: int,
        in_group_size: int,
        kmeans_iters: int,
        kmeans_seed: int,
        kmeans_sample_limit: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Residual k-means initialization of codebooks and codes."""
        out_features, in_features = weight32.shape
        num_groups = in_features // in_group_size
        normalized = torch.empty_like(weight32)
        chunk_rows = _temporary_chunk_rows(in_features, itemsize=8, stages=2)
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            chunk64 = weight32[start:stop].to(torch.float64)
            scales64 = scales[start:stop].to(torch.float64).unsqueeze(1)
            positive = scales64 > 0
            safe_scales64 = torch.where(positive, scales64, torch.ones_like(scales64))
            # Divide in FP64 and zero non-positive rows in place.  This is the
            # same per-element arithmetic as the previous full ``where`` plane
            # but never materializes an FP64 copy of the whole weight.
            chunk64.div_(safe_scales64)
            chunk64.masked_fill_(~positive, 0.0)
            normalized[start:stop].copy_(chunk64)
            del chunk64, scales64, positive, safe_scales64
        if not _all_finite(normalized, byte_budget=_SOLVER_FINITENESS_BYTES):
            normalized.copy_(weight32)
            scales = torch.where(scales > 0, torch.ones_like(scales), scales)
        flat = normalized.reshape(out_features * num_groups, in_group_size)

        codebooks = torch.empty(
            (num_codebooks, codebook_size, in_group_size),
            dtype=_WORK_DTYPE,
            device=weight32.device,
        )
        codes = torch.empty(
            (out_features, num_groups, num_codebooks),
            dtype=torch.int64,
            device=weight32.device,
        )
        residual = flat
        for codebook_index in range(num_codebooks):
            centers = _fit_kmeans(
                residual,
                codebook_size,
                iterations=kmeans_iters,
                seed=kmeans_seed + 1009 * codebook_index,
                sample_limit=kmeans_sample_limit,
            )
            assignment = _assign_centers(residual, centers)
            codebooks[codebook_index] = centers
            codes[:, :, codebook_index] = assignment.reshape(out_features, num_groups)
            if codebook_index + 1 == num_codebooks:
                break  # No subsequent fit consumes the final residual.
            chunk_rows = _temporary_chunk_rows(in_group_size, itemsize=4)
            for start in range(0, residual.shape[0], chunk_rows):
                stop = min(start + chunk_rows, residual.shape[0])
                residual[start:stop].sub_(centers.index_select(0, assignment[start:stop]))
            # The codes tensor owns a copy. Free the full index vector before the next fit.
            del assignment, centers
        return codebooks, codes

    def _gradients(
        self,
        weight32: torch.Tensor,
        hessian32: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        chunk_rows: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return codebook and scale gradients for the current discrete codes."""
        out_features, in_features = weight32.shape
        num_codebooks, codebook_size, in_group_size = codebooks.shape
        num_groups = in_features // in_group_size
        grad_codebooks = torch.zeros_like(codebooks)
        grad_scales = torch.zeros_like(scales)
        factor = 2.0 / float(out_features)

        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            rows = stop - start
            codes_chunk = codes[start:stop]
            scales_chunk = scales[start:stop]

            unscaled = torch.zeros(
                (rows, num_groups, in_group_size),
                dtype=_WORK_DTYPE,
                device=weight32.device,
            )
            for codebook_index in range(num_codebooks):
                selected = codebooks[codebook_index].index_select(0, codes_chunk[:, :, codebook_index].reshape(-1))
                unscaled.add_(selected.reshape(rows, num_groups, in_group_size))
                del selected
            decoded = (unscaled * scales_chunk[:, None, None]).reshape(rows, in_features)
            error = decoded - weight32[start:stop]
            del decoded
            if hessian32 is None:
                error_hessian = error
            else:
                error_hessian = error @ hessian32
            grad = error_hessian * factor
            del error, error_hessian
            grad_3d = grad.reshape(rows, num_groups, in_group_size)

            contribution = grad_3d * scales_chunk[:, None, None]
            flat_contribution = contribution.reshape(rows * num_groups, in_group_size)
            for codebook_index in range(num_codebooks):
                indices = codes_chunk[:, :, codebook_index].reshape(-1)
                sums, _ = _segment_sum_by_index(flat_contribution, indices, codebook_size)
                grad_codebooks[codebook_index].add_(sums)
                del sums, indices
            del flat_contribution, contribution

            grad_scales[start:stop] = (grad_3d * unscaled).sum(dim=(1, 2))
            # Release both views and their owners before decoding the next chunk.
            del grad_3d, grad, unscaled
        return grad_codebooks, grad_scales

    def _adam_optimize(
        self,
        weight32: torch.Tensor,
        hessian32: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        steps: int,
        learning_rate: float,
        beta1: float,
        beta2: float,
        amsgrad: bool,
        start_step: int,
    ) -> int:
        if steps <= 0:
            return start_step
        first_cb = torch.zeros_like(codebooks)
        second_cb = torch.zeros_like(codebooks)
        max_cb = torch.zeros_like(codebooks) if amsgrad else None
        first_s = torch.zeros_like(scales)
        second_s = torch.zeros_like(scales)
        max_s = torch.zeros_like(scales) if amsgrad else None

        step = start_step
        for _ in range(steps):
            grad_cb, grad_s = self._gradients(weight32, hessian32, codebooks, scales, codes)
            if not (bool(torch.isfinite(grad_cb).all()) and bool(torch.isfinite(grad_s).all())):
                break
            step += 1
            new_cb, first_cb, second_cb, max_cb, ok_cb = _adam_update(
                codebooks,
                grad_cb,
                first_cb,
                second_cb,
                max_cb,
                step,
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                amsgrad=amsgrad,
            )
            new_s, first_s, second_s, max_s, ok_s = _adam_update(
                scales,
                grad_s,
                first_s,
                second_s,
                max_s,
                step,
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                amsgrad=amsgrad,
            )
            if not (ok_cb and ok_s):
                break
            codebooks.copy_(new_cb)
            scales.copy_(new_s)
        return step

    def _beam_search(
        self,
        weight32: torch.Tensor,
        hessian32: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        beam_size: int,
    ) -> torch.Tensor:
        # Search ranks candidates independently per output row. Rescale both
        # operands by the same power of two so squared errors neither overflow
        # nor vanish for extreme FP32/BF16 rows. Keep stored scales unchanged.
        # max(|x|) == max(max(x), -min(x)); this avoids a full FP32 absolute
        # plane beside the working weight and gives the same magnitude bits.
        row_magnitude = torch.maximum(
            weight32.amax(dim=1),
            -weight32.amin(dim=1),
        )
        magnitude = torch.maximum(row_magnitude, scales.abs())
        exponent = (-torch.frexp(magnitude).exponent).clamp(-126, 126)
        # These powers are normal FP32 values with zero sign and fraction bits.
        # Encode the biased exponent directly to avoid pow rounding on ROCm
        # and ldexp's current-device dependency (#5263).
        factor_bits = torch.bitwise_left_shift(exponent + 127, 23)
        factor = factor_bits.view(torch.float32).to(dtype=scales.dtype)
        scaled_scales = scales * factor
        if beam_size <= 1:
            return self._greedy_search(
                weight32,
                hessian32,
                codebooks,
                scaled_scales,
                codes,
                weight_factor=factor,
            )
        return self._beam_search_rows(
            weight32,
            hessian32,
            codebooks,
            scaled_scales,
            codes,
            beam_size=beam_size,
            weight_factor=factor,
        )

    def _greedy_search(
        self,
        weight32: torch.Tensor,
        hessian32: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        weight_factor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Vectorize the default beam-width-one code refinement across rows."""
        out_features, in_features = weight32.shape
        num_codebooks, codebook_size, group_size = codebooks.shape
        num_groups = in_features // group_size
        identity_hessian = hessian32 is None
        # Build the error-Hessian plane in bounded row chunks directly into
        # its final buffer.  Keeping the group loop outside the row chunks
        # avoids recomputing codebook projections per chunk and keeps the
        # kernel launch count identical to the full-plane search.
        error_h = torch.empty(
            (out_features, in_features),
            dtype=_WORK_DTYPE,
            device=weight32.device,
        )
        error_chunk_rows = max(1, _ERROR_ROW_BYTES // max(1, in_features * 4))
        scale_chunk_rows = max(
            1,
            _ERROR_SCALE_BYTES // max(1, in_features * 4),
        )
        index_chunk_rows = max(
            1,
            _ERROR_INDEX_BYTES // max(1, group_size * 4),
        )
        for row_start in range(0, out_features, error_chunk_rows):
            row_stop = min(row_start + error_chunk_rows, out_features)
            chunk_rows = row_stop - row_start
            error = torch.zeros(
                (chunk_rows, num_groups, group_size),
                dtype=_WORK_DTYPE,
                device=weight32.device,
            )
            chunk_codes = codes[row_start:row_stop]
            flat_error = error.view(-1, group_size)
            flat_codes = chunk_codes[:, :, 0].reshape(-1)
            torch.index_select(codebooks[0], 0, flat_codes, out=flat_error)
            # Adding zero preserves the previous zeros-then-add sign handling
            # for negative zero without allocating a full gather plane.
            error.add_(0.0)
            for codebook_index in range(1, num_codebooks):
                flat_codes = chunk_codes[:, :, codebook_index].reshape(-1)
                codebook = codebooks[codebook_index]
                for index_start in range(0, flat_codes.shape[0], index_chunk_rows):
                    index_stop = min(index_start + index_chunk_rows, flat_codes.shape[0])
                    selected = codebook.index_select(0, flat_codes[index_start:index_stop])
                    flat_error[index_start:index_stop].add_(selected)
                    del selected
            error.mul_(scales[row_start:row_stop, None, None])
            error = error.reshape(chunk_rows, in_features)
            if weight_factor is None:
                error.sub_(weight32[row_start:row_stop])
            else:
                # Rescale the source weight in bounded sub-chunks instead of
                # materializing a second full FP32 weight beside ``weight32``.
                for scale_start in range(0, chunk_rows, scale_chunk_rows):
                    scale_stop = min(scale_start + scale_chunk_rows, chunk_rows)
                    scaled = (
                        weight32[row_start + scale_start : row_start + scale_stop]
                        * weight_factor[row_start + scale_start : row_start + scale_stop, None]
                    )
                    error[scale_start:scale_stop].sub_(scaled)
                    del scaled
            if identity_hessian:
                error_h[row_start:row_stop].copy_(error)
            else:
                torch.mm(error, hessian32, out=error_h[row_start:row_stop])
            del flat_error, flat_codes
            del error

        refined = codes.clone()
        # Candidate scores are shaped [rows, codebook_size] in FP32, and the
        # deterministic argmin allocates another few bytes per candidate.
        # Bound the combined temporary allocation independently of layer size.
        row_chunk = max(
            1,
            (64 * 1024 * 1024) // max(1, codebook_size * 16),
        )
        for group_index in range(num_groups):
            start = group_index * group_size
            stop = start + group_size
            hessian_block = None if identity_hessian else hessian32[start:stop, start:stop]
            hessian_rows = None if identity_hessian else hessian32[start:stop, :]

            for codebook_index in range(num_codebooks):
                codebook = codebooks[codebook_index]
                if identity_hessian:
                    codebook_h = codebook
                    quadratic_diagonal = (codebook * codebook).sum(dim=1)
                else:
                    codebook_h = codebook @ hessian_block
                    quadratic_diagonal = (codebook_h * codebook).sum(dim=1)

                for row_start in range(0, out_features, row_chunk):
                    row_stop = min(row_start + row_chunk, out_features)
                    old_indices = codes[row_start:row_stop, group_index, codebook_index]
                    old_vectors = codebook.index_select(0, old_indices)
                    row_scales = scales[row_start:row_stop]
                    error_h_group = error_h[row_start:row_stop, start:stop]

                    linear = codebook @ error_h_group.t()
                    cross = codebook_h @ old_vectors.t()
                    # Terms shared by every candidate can hide a small
                    # coordinate improvement when the rest of the row has
                    # large residual error. Rank only the varying terms.
                    scale = row_scales[None, :]
                    # Accumulate in place into the two large score planes.
                    # Each step performs the same multiply and add order as
                    # the expression form, avoiding extra full-size results.
                    linear.mul_(2.0 * scale)
                    cross.mul_(2.0).neg_().add_(quadratic_diagonal[:, None])
                    cross.mul_(scale.square())
                    linear.add_(cross)
                    best = _argmin_rows(linear.t())
                    del linear, cross
                    refined[row_start:row_stop, group_index, codebook_index] = best

                    new_vectors = codebook.index_select(0, best)
                    delta = row_scales[:, None] * (new_vectors - old_vectors)
                    if identity_hessian:
                        error_h[row_start:row_stop, start:stop].add_(delta)
                    else:
                        error_h[row_start:row_stop].addmm_(delta, hessian_rows)
        del error_h
        return refined

    def _beam_search_rows(
        self,
        weight32: torch.Tensor,
        hessian32: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        beam_size: int,
        weight_factor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministically refine codes row-by-row with full Hessian scoring."""
        out_features, in_features = weight32.shape
        num_codebooks, codebook_size, group_size = codebooks.shape
        num_groups = in_features // group_size
        if beam_size < 1:
            beam_size = 1
        identity_hessian = hessian32 is None
        refined = codes.clone()

        for row in range(out_features):
            codes_row = codes[row].clone()
            weight_row = weight32[row]
            if weight_factor is not None:
                weight_row = weight_row * weight_factor[row]
            unscaled = torch.zeros((num_groups, group_size), dtype=_WORK_DTYPE, device=weight32.device)
            for codebook_index in range(num_codebooks):
                selected = codebooks[codebook_index].index_select(0, codes_row[:, codebook_index])
                unscaled.add_(selected)
            scale_value = scales[row]
            decoded = (unscaled * scale_value).reshape(in_features)
            error = decoded - weight_row
            error_hessian = error if identity_hessian else error @ hessian32
            # Scores are relative to the best retained candidate at the
            # previous step. A large error shared by the whole beam cannot
            # erase a smaller improvement in the coordinate being searched.
            beam = [{"codes": codes_row, "error_h": error_hessian, "score": 0.0}]

            for group_index in range(num_groups):
                start = group_index * group_size
                stop = start + group_size
                hessian_block = None if identity_hessian else hessian32[start:stop, start:stop].contiguous()
                hessian_rows = None if identity_hessian else hessian32[start:stop, :]

                for codebook_index in range(num_codebooks):
                    scores = []
                    for candidate in beam:
                        old_code = int(candidate["codes"][group_index, codebook_index].item())
                        old_vector = codebooks[codebook_index, old_code]
                        deltas = scale_value * (codebooks[codebook_index] - old_vector)
                        linear = 2.0 * (deltas @ candidate["error_h"][start:stop])
                        if identity_hessian:
                            quadratic = (deltas * deltas).sum(dim=1)
                        else:
                            quadratic = ((deltas @ hessian_block) * deltas).sum(dim=1)
                        scores.append(candidate["score"] + linear + quadratic)
                    flat_scores = torch.cat(scores, dim=0) if len(scores) > 1 else scores[0]
                    keep = min(beam_size, flat_scores.numel())
                    selected_scores, selected = deterministic_topk(
                        flat_scores,
                        keep,
                        largest=False,
                        prefer_direct=True,
                    )
                    next_beam = []
                    relative_scores = (selected_scores - selected_scores[0]).tolist()
                    for selected_flat, score in zip(selected.tolist(), relative_scores):
                        parent_index = selected_flat // codebook_size
                        new_code = selected_flat % codebook_size
                        parent = beam[parent_index]
                        old_code = int(parent["codes"][group_index, codebook_index].item())
                        delta = scale_value * (
                            codebooks[codebook_index, new_code] - codebooks[codebook_index, old_code]
                        )
                        new_codes = parent["codes"].clone()
                        new_codes[group_index, codebook_index] = new_code
                        if identity_hessian:
                            new_error_h = parent["error_h"].clone()
                            new_error_h[start:stop] += delta
                        else:
                            new_error_h = parent["error_h"] + delta @ hessian_rows
                        next_beam.append({"codes": new_codes, "error_h": new_error_h, "score": score})
                    beam = next_beam

            refined[row] = beam[0]["codes"]

        return refined

    def _objective_loss(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor],
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        codes: torch.Tensor,
        *,
        chunk_rows: int = 256,
    ) -> float:
        """Evaluate the FP64 objective ``tr(E H E^T) / O``."""
        out_features, in_features = weight.shape
        num_codebooks, _, in_group_size = codebooks.shape
        num_groups = in_features // in_group_size
        codebooks64 = codebooks.to(torch.float64)
        scales64 = scales.to(torch.float64)
        total = torch.zeros((), dtype=torch.float64, device=weight.device)
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            rows = stop - start
            unscaled = torch.zeros(
                (rows, num_groups, in_group_size),
                dtype=torch.float64,
                device=weight.device,
            )
            codes_chunk = codes[start:stop]
            for codebook_index in range(num_codebooks):
                selected = codebooks64[codebook_index].index_select(0, codes_chunk[:, :, codebook_index].reshape(-1))
                unscaled.add_(selected.reshape(rows, num_groups, in_group_size))
                del selected
            decoded = (unscaled * scales64[start:stop, None, None]).reshape(rows, in_features)
            del unscaled
            # Convert only the current row block to FP64 instead of keeping a
            # full FP64 copy of the source weight alive through scoring.
            error = decoded - weight[start:stop].to(torch.float64)
            del decoded
            if hessian is None:
                total = total + (error * error).sum()
            else:
                total = total + (error * (error @ hessian)).sum()
            # Only the scalar total needs to survive into the next row block.
            del error
        return float(total / float(out_features))

    # ------------------------------------------------------------------
    # Public quantization API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def quantize(self) -> Tuple[AQLMQuantResult, float, float]:
        start = time.time()
        hessian = self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(device=self.dev, dtype=_WORK_DTYPE)
        nsamples = self.nsamples
        # Transfer Hessian ownership to the solver and drop this task's
        # reference before it runs, so the solver can symmetrize the buffer in
        # place instead of allocating a second full FP64 matrix.
        self.free()
        result, loss = self.quantize_weight(weight, hessian, owns_hessian=True)
        duration = time.time() - start
        result.stats["nsamples"] = int(nsamples)
        result.stats["duration"] = duration
        self.quant_result = result
        return result, duration, loss

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> Tuple[AQLMQuantResult, float]:
        """Quantize ``weight`` ``[O, I]`` against ``hessian`` ``[I, I]``.

        When ``owns_hessian`` is true the caller transfers a same-device FP64
        buffer that is no longer needed after this call.  The solver may
        symmetrize that buffer in place and release its temporary planes
        without a second full FP64 copy.  With ``owns_hessian=False`` the
        caller's tensor is never modified.
        """
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            raise ValueError("AQLM.quantize_weight expects a 2-D weight tensor.")
        # Search and Adam use FP32 working operands even when the caller
        # runs its source model under autocast.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            return self._quantize_weight(weight, hessian, target_dtype, owns_hessian=owns_hessian)

    def _quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype],
        *,
        owns_hessian: bool,
    ) -> Tuple[AQLMQuantResult, float]:
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        if out_features <= 0 or in_features <= 0:
            raise ValueError(f"AQLM requires positive output and input features, got {out_features} x {in_features}.")
        if out_features != self.rows or in_features != self.columns:
            raise ValueError(
                f"AQLM weight shape {tuple(weight.shape)} does not match layer shape ({self.rows}, {self.columns})."
            )
        if in_features % self.in_group_size != 0:
            raise ValueError(f"AQLM in_features {in_features} must be divisible by {self.in_group_size}.")
        if not _all_finite(weight, byte_budget=_SOLVER_FINITENESS_BYTES):
            raise ValueError("AQLM.quantize_weight received non-finite weight values.")

        target_dtype = self._target_dtype() if target_dtype is None else target_dtype
        if target_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"AQLM target dtype must be floating point, got {target_dtype}.")

        fallback_requested = should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples)
        hessian64: Optional[torch.Tensor]
        hessian32: Optional[torch.Tensor] = None
        if fallback_requested or hessian is None or not isinstance(hessian, torch.Tensor):
            self.fallback_used = True
            hessian64 = None
        else:
            if hessian.ndim != 2 or tuple(hessian.shape) != (in_features, in_features):
                raise ValueError(
                    f"AQLM Hessian must have shape ({in_features}, {in_features}), got {tuple(hessian.shape)}."
                )
            candidate = hessian.to(device=weight.device, dtype=_HESSIAN_DTYPE)
            own_storage = candidate is not hessian or (
                owns_hessian and candidate.is_contiguous() and getattr(candidate, "_base", None) is None
            )
            if own_storage:
                _symmetrize_hessian_inplace(candidate)
                symmetric = candidate
            else:
                symmetric = torch.empty_like(candidate)
                torch.add(candidate, candidate.t(), out=symmetric)
                symmetric.mul_(0.5)
            if not _hessian_usable(symmetric):
                self.fallback_used = True
                hessian64 = None
            else:
                self.fallback_used = False
                hessian64 = symmetric
            candidate = None
            symmetric = None

        # Drop this function's reference to the input Hessian; the prepared
        # ``hessian64``/``hessian32`` buffers remain owned below.
        hessian = None

        weight32 = weight.to(device=weight.device, dtype=_WORK_DTYPE)
        if not _all_finite(weight32, byte_budget=_SOLVER_FINITENESS_BYTES):
            raise ValueError("AQLM weight values cannot be represented as finite FP32 working values.")
        scales = self._initial_scales(weight32)

        num_codebooks = self.num_codebooks
        codebook_size = 1 << self.nbits_per_codebook
        in_group_size = self.in_group_size
        kmeans_iters = int(getattr(self.qcfg, "kmeans_iters", 10))
        kmeans_seed = int(getattr(self.qcfg, "kmeans_seed", 42))
        kmeans_sample_limit = int(getattr(self.qcfg, "kmeans_sample_limit", 4096))
        codebooks, codes = self._initialize_codes(
            weight32,
            scales,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            in_group_size=in_group_size,
            kmeans_iters=kmeans_iters,
            kmeans_seed=kmeans_seed,
            kmeans_sample_limit=kmeans_sample_limit,
        )

        # Build the FP32 search Hessian only after k-means initialization.
        # The initialization needs only the weight and scales, so overlapping
        # both full matrices raised peak memory without changing any value.
        if hessian64 is not None:
            # Keep the original Gram for reporting. An extreme calibration
            # scale can erase the entire metric or overflow FP32 scores.
            # Leave ordinary gradients (including Adam epsilon) unchanged.
            peak = float(hessian64.diagonal().amax())
            rescale = peak < 2.0**-60 or peak > 2.0**60
            hessian32 = torch.empty(
                (in_features, in_features),
                dtype=_WORK_DTYPE,
                device=weight.device,
            )
            chunk_rows = _temporary_chunk_rows(in_features, itemsize=8, stages=2)
            for start in range(0, in_features, chunk_rows):
                stop = min(start + chunk_rows, in_features)
                chunk64 = hessian64[start:stop]
                if rescale:
                    chunk64 = chunk64.clone()
                    chunk64.div_(peak)
                hessian32[start:stop].copy_(chunk64)
                del chunk64
            if not _all_finite(hessian32, byte_budget=_SOLVER_FINITENESS_BYTES):
                self.fallback_used = True
                hessian64 = None
                hessian32 = None

        beam_size = int(getattr(self.qcfg, "beam_size", 1))
        steps_per_epoch = int(getattr(self.qcfg, "steps_per_epoch", 100))
        epochs = int(getattr(self.qcfg, "epochs", 1))
        learning_rate = float(getattr(self.qcfg, "learning_rate", 1e-4))
        beta1, beta2, amsgrad = self._optimizer_settings()

        if epochs > 0:
            for _ in range(epochs):
                self._adam_optimize(
                    weight32,
                    hessian32,
                    codebooks,
                    scales,
                    codes,
                    steps=max(0, steps_per_epoch),
                    learning_rate=learning_rate,
                    beta1=beta1,
                    beta2=beta2,
                    amsgrad=amsgrad,
                    start_step=0,
                )
                codes = self._beam_search(
                    weight32,
                    hessian32,
                    codebooks,
                    scales,
                    codes,
                    beam_size=max(1, beam_size),
                )

        # The objective scores the stored parameters against the FP64 Gram;
        # the FP32 search Hessian is no longer needed.
        del hessian32

        if not (bool(torch.isfinite(codebooks).all()) and bool(torch.isfinite(scales).all())):
            raise ValueError("AQLM optimization produced non-finite codebooks or scales.")

        # Persist codebooks and scales at the checkpoint precision (the model
        # dtype), then score the rounded parameters.  A non-zero scale that
        # underflows to zero would erase an entire output row, so reject it
        # instead of silently changing the reconstruction.
        stored_codebooks = codebooks.to(dtype=target_dtype)
        stored_scales = scales.to(dtype=target_dtype)
        if not (bool(torch.isfinite(stored_codebooks).all()) and bool(torch.isfinite(stored_scales).all())):
            raise ValueError(f"AQLM codebooks/scales cannot be represented as finite {target_dtype} values.")
        if bool(((scales > 0) & (stored_scales == 0)).any()):
            raise ValueError(
                f"AQLM positive row scales underflow to zero in {target_dtype}; "
                "the checkpoint cannot preserve those rows."
            )

        loss = self._objective_loss(
            weight32,
            hessian64,
            stored_codebooks,
            stored_scales,
            codes,
        )
        if not math.isfinite(loss):
            raise ValueError("AQLM rounded checkpoint parameters produced a non-finite loss.")

        del hessian64, weight32

        # Store codes in the official signed container and codebooks/scales in
        # the documented shapes, or pair 2x12 indices into three bytes when the
        # configured layout requests it.  These are detached host copies; no
        # dense decoded weight is retained by this result.
        layout_version = getattr(
            self.qcfg, "layout_version", AQLM_CODE_LAYOUT_SIGNED
        )
        layout_version = validate_code_layout(
            layout_version,
            bits=self.nbits_per_codebook,
            num_codebooks=num_codebooks,
        )
        codebooks_out = (
            stored_codebooks.reshape(num_codebooks, codebook_size, 1, in_group_size).to(device="cpu").contiguous()
        )
        codes_out = pack_codebook_indices(
            codes,
            self.nbits_per_codebook,
            layout_version=layout_version,
        ).to("cpu")
        scales_out = stored_scales.reshape(out_features, 1, 1, 1).to(device="cpu").contiguous()
        del codebooks, scales, codes, stored_codebooks, stored_scales

        validate_aqlm_shapes(
            codebooks_out,
            codes_out,
            scales_out,
            in_features=in_features,
            out_features=out_features,
            layout_version=layout_version,
        )

        decoded = decode_aqlm_weight(
            codebooks_out,
            codes_out,
            scales_out,
            out_dtype=target_dtype,
            device=weight.device,
            tile_rows=None,
            layout_version=layout_version,
        )
        if not _all_finite(decoded, byte_budget=_SOLVER_FINITENESS_BYTES):
            raise ValueError(f"AQLM rounded codebooks and scales decode to non-finite {target_dtype} values.")

        result = AQLMQuantResult(
            codebooks=codebooks_out,
            codes=codes_out,
            scales=scales_out,
            quantized_weight=decoded,
            stats={
                "loss": float(loss),
                "fallback": bool(self.fallback_used),
                "bits": int(self.nbits_per_codebook),
                "num_codebooks": int(num_codebooks),
                "in_group_size": int(in_group_size),
                "beam_size": int(beam_size),
                "steps_per_epoch": int(steps_per_epoch),
                "epochs": int(epochs),
                "optimizer_profile": str(getattr(self.qcfg, "optimizer_profile", "paper")),
                "layout_version": layout_version,
            },
        )
        return result, float(loss)


__all__ = ["AQLM"]
