# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import functools
import inspect
import math
import threading
import time
import weakref
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union, cast

import pcre
import torch
from torch import nn
from torch.nn import Module

from gptqmodel_torch.awq import _awq_round_quotient, awq_affine_codes
from gptqmodel_torch.awq_quantize import (
    _awq_affine_qparams,
    _awq_bound_affine_into,
    _awq_round_affine_codes,
)
from gptqmodel_torch.awq_search import (
    ScaleSearchError,
    activation_mean,
    candidate_scales,
    replay_mse,
    search,
    weight_mean,
    wide_float64,
)
from gptqmodel_torch.layout import is_transformers_conv1d
from gptqmodel_torch.scale_storage import scale_storage_floor

from .._alloc_conf import clamp_budget_below_allocator_split
from ..looper.loop_processor import (
    DTYPE_SIZE_COLUMN,
    MODULE_FEATURE_COLUMN,
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
    active_padding_mask,
    bind_resolved_module_config,
    get_resolved_module_config,
    snapshot_eora_reconstructed_weight,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..models._const import DEVICE, SUPPORTS_MODULE_TYPES
from ..models.module_plan import _model_module_plan
from ..models.writer import (
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_NAME,
    PROCESS_LOG_TIME,
    PROCESS_USED_MEMORY,
    QUANT_LOG_LOSS,
    QUANT_LOG_NSAMPLES,
)
from ..nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from ..nn_modules.qlinear.gemv_awq import AwqGEMVLinear, AwqGEMVTorchLinear
from ..nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastLinear,
    AwqGEMVFastTorchLinear,
    LLMAwqLinear,
    LLMAwqTorchLinear,
)
from ..nn_modules.qlinear.torch_awq import AwqTorchLinear
from ..quantization.awq.fold_rules import DROP, OK, RAISE, check_layer, check_replay
from ..quantization.awq.quantize.scale import apply_clip, apply_scale
from ..quantization.awq.utils.module import append_str_prefix, get_op_by_name, get_op_name
from ..quantization.awq.utils.packing_utils import source_weight_out_in
from ..quantization.config import (
    FORMAT,
    METHOD,
    CalibrationConfig,
    DRQConfig,
    Fallback,
    FallbackStrategy,
    MSEConfig,
    OSAQConfig,
    QuantizeConfig,
    _normalize_drq,
    _normalize_mse,
    _normalize_osaq,
    resolve_quant_format,
)
from ..quantization.drq import refine_drq
from ..quantization.fallback_smooth import affine_range_with_zero, symmetric_range_from_bounds
from ..quantization.osaq import _all_finite, osaq_preprocess
from ..quantization.quantizer import narrowing_loses_codes
from ..utils.attn_mask import (
    align_single_head_capture,
    exclude_attn_sinks,
    is_compression_count_mask,
    normalize_seq_mask,
)
from ..utils.ctx import ctx
from ..utils.device import get_device
from ..utils.device import resolve_module_exec_device as _resolve_module_exec_device
from ..utils.fallback import normalize_fallback, resolve_fallback_strategy
from ..utils.inspect import safe_kwargs_call
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import (
    create_quant_module,
    find_modules,
    get_module_by_name_prefix,
    install_quant_module,
    move_to,
    pack_module,
    resolve_position_limit,
    restore_moe_topk,
    set_moe_topk,
)
from ..utils.module_locks import parent_module_lock
from ..utils.packing_math import awq_storage_dtype, scale_to_storage_dtype, scaled_zero_offset
from ..utils.torch import CPU
from .rotary import RotaryReplayMixin


log = setup_logger()


# Bound the transient materialized activation chunk while accumulating an
# OSAQ Gram matrix. The Hessian itself is N x N and local to one module.
_OSAQ_HESSIAN_CHUNK_BYTES = 16 * 1024 * 1024

#: Element budget for one transient plane while staging a symmetric AWQ
#: candidate or reducing a master weight's column maxima during scale search.
#: 4M FP32 elements is 16 MiB; larger weights reduce one row tile at a time.
_AWQ_SYMMETRIC_TILE_ELEMENTS = 4 * 1024 * 1024

#: Element budget for one transient plane while staging an affine AWQ
#: candidate.  An affine tile can hold a rounded code plane beside a FP32
#: pack/replay plane and the FP16 replay output, so the smaller 1M-element
#: budget keeps their combined scratch near 16 MiB.
_AWQ_AFFINE_TILE_ELEMENTS = 1024 * 1024


class _AWQScaleGroupError(ValueError):
    """A declared group cannot be evaluated safely with its current replay."""


#: ``RuntimeError`` messages Torch emits when a replay's tensor geometry does
#: not fit the module it is fed to. A packed token-row replay that exceeds a
#: module's fixed context (for example ``GPTNeoSelfAttn``'s
#: ``[max_position_embeddings, max_position_embeddings]`` causal buffer) raises
#: exactly these instead of a shape check in this processor, so they must reach
#: the configured scale-group fallback rather than abort ``quantize()`` (#5085).
_REPLAY_GEOMETRY_ERROR_MARKERS = (
    "must match the size of tensor",
    "expanded size of the tensor",
    "shapes cannot be multiplied",
    "mat1 and mat2 shapes",
)


def _is_replay_geometry_error(exc: BaseException) -> bool:
    """Whether ``exc`` is a Torch tensor-geometry failure from a replay forward.

    Only ``RuntimeError`` is considered, and only messages that name a broadcast
    or matrix-shape mismatch: memory, kernel and numerical failures must keep
    propagating so they are not silently downgraded to plain quantization.
    """

    if not isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return any(marker in text for marker in _REPLAY_GEOMETRY_ERROR_MARKERS)


# Carries the retained rows' real positions past `_sanitize_kwargs` for the
# rotary rebuild. Attention modules that take `position_embeddings` do not
# accept `position_ids`, so the ordinary key is dropped before
# `_prepare_module_forward` would otherwise fall back to `arange`.
_AWQ_ROTARY_POSITION_IDS = "_awq_rotary_position_ids"
# Kwargs whose entries line up one-for-one with the replayed token rows. AWQ
# replays a packed sample of captured rows, so these values must be packed with
# the same provenance (and their row count validated) or a router that indexes
# them (`hash_moe`: `tid2eid[input_ids]`) sees a different token count than the
# hidden states and raises deep inside the block (#4880).
_AWQ_TOKEN_ALIGNED_KWARGS = ("input_ids",)


# q/k outputs feed the qk bmm, where a clipped bound changes the attention
# logits instead of only the value path; AWQ leaves those projections unclipped.
_CLIP_SKIP_ROLES = frozenset({"q", "k"})
# Fused projections that emit q and k among other outputs. A module plan
# declares one role per leaf, so these are matched by their own leaf name.
_CLIP_SKIP_LEAVES = frozenset({
    "qkv_proj",  # Phi-3 / Phi-4
    "qkv",       # generic fused qkv
    "wqkv",      # MPT / InternLM2 (``Wqkv``)
    "c_attn",    # GPT-2 / Qwen-1
    "w_pack",    # Baichuan (``W_pack``)
})


def _clip_search_skips(name: str, plan: Optional[Any] = None) -> bool:
    """Whether AWQ clip search must leave one projection's weights alone.

    The decision used to be ``any(part in name for part in ["q_", "k_", ...])``
    over the whole dotted path, so the container ``block_sparse_moe`` matched
    ``k_`` and every routed expert of the Granite-MoE family silently skipped
    clipping (#5722). Roles from the model's module plan are authoritative; a
    leaf the plan does not declare falls back to a test on that leaf only.
    """

    roles = plan.roles(name) if plan is not None else ()
    if roles:
        return any(role in _CLIP_SKIP_ROLES for role in roles)
    leaf = name.rsplit(".", 1)[-1].lower()
    return leaf in _CLIP_SKIP_LEAVES or leaf.startswith(("q_", "k_", "query", "key"))


@dataclass
class _AWQLayerState:
    """Tracks subset progress and cached state needed to quantize one AWQ layer."""

    modules: Dict[str, NamedModule] = field(default_factory=dict)
    subset_total: Optional[int] = None
    processed_subsets: Set[int] = field(default_factory=set)
    layer_module: Optional[torch.nn.Module] = None
    previous_weight_scale: Optional[float] = None
    previous_weight_scale_source: Optional[Dict[str, NamedModule]] = None
    quantized: bool = False
    pending_modules: Set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class _TokenRowPlan:
    """Precomputed token-row quota and sampling plan for a layer."""

    lengths: List[int]
    budget: int
    max_tokens: int
    quotas: List[int]
    local_indices: Dict[int, torch.Tensor]


@dataclass(frozen=True)
class _AWQTokenRowView:
    """Stable replay view of one module's retained token rows.

    ``provenance`` names each packed row as ``(source_index, row_index)``.
    ``source_index`` indexes both ``batch_indices`` and ``row_counts``, which
    are aligned to ``source_tensors``.  A consumer can therefore rebuild the
    module's kwargs from the view alone, without knowing whether the rows came
    from planned chunks or from the priority reservoir.
    """

    rows: torch.Tensor
    provenance: List[Tuple[int, int]]
    batch_indices: List[Optional[int]]
    row_counts: List[int]
    source_tensors: List[torch.Tensor]
    raw_tokens: int
    max_tokens: int


class _AWQTokenRowOwner:
    """Owns one module's retained token rows and their replay mapping.

    Both capture paths submit the sampled tensor, its original row indices and
    its calibration batch identity here.  The owner alone decides whether the
    capture appends to the planned chunks or merges into the bounded priority
    reservoir, and it changes the rows, their provenance and the replay mapping
    together under the module's reservoir lock.  ``finalize`` waits for
    captures that already booked a slot, publishes one stable view and then
    ignores replay-time recaptures so they cannot corrupt that view.

    The task entry remains the storage location for compatibility with the
    rest of AWQ, but no other code transitions its row representation.
    """

    def __init__(self, processor: "AWQProcessor", module_name: str, entry: Dict[str, Any], lock):
        self._processor = processor
        self.module_name = module_name
        self.entry = entry
        self._condition = threading.Condition(lock)
        self._pending = 0
        self._finalized: Optional[_AWQTokenRowView] = None

    def submit(
        self,
        tensor: torch.Tensor,
        *,
        row_indices: torch.Tensor,
        batch_index: Optional[int],
        length: int,
        planned: bool,
        configured_max_tokens,
        plan: Optional[_TokenRowPlan],
        dedupe_batch: bool = False,
        reserved_batch_index: bool = False,
    ) -> bool:
        """Submit one capture and let this owner place its rows.

        Returns ``False`` when the capture is a duplicate batch or arrives
        after finalization; in both cases the retained view is unchanged.
        """

        if not torch.is_tensor(tensor):
            return False
        hidden = max(int(tensor.shape[-1]), 1)
        rows = tensor.reshape(-1, hidden)
        count = int(rows.shape[0])
        row_indices = row_indices.reshape(-1).to(dtype=torch.int64)
        if int(row_indices.numel()) != count:
            raise ValueError(
                "AWQ token-row indices must match the captured rows: "
                f"{int(row_indices.numel())} != {count}"
            )
        if count and not planned and count != int(length):
            raise ValueError(
                "A dynamic AWQ capture must submit every row of its batch: "
                f"{count} != {int(length)}"
            )

        with self._condition:
            if self._finalized is not None:
                # Replay hooks can fire after `_layer_input_features`; the
                # finalized view is authoritative and must not move again.
                return False
            entry = self.entry
            reopen_materialized = bool(entry.pop("reservoir_materialized", False))
            if dedupe_batch and batch_index is not None and not reserved_batch_index:
                seen_batch_indices = entry.setdefault("seen_batch_indices", set())
                if batch_index in seen_batch_indices:
                    return False
                seen_batch_indices.add(batch_index)

            slot = len(entry.setdefault("batch_row_counts", []))
            entry["batch_row_counts"].append(int(length))
            priority_key = self._processor._reservoir_priority_key(slot, batch_index)
            entry.setdefault("priority_keys", []).append(priority_key)
            entry.setdefault("batch_indices", []).append(batch_index)
            entry["raw_tokens"] = int(entry.get("raw_tokens", 0)) + int(length)

            if planned and entry.get("reservoir_buffer") is None and not reopen_materialized:
                entry["max_tokens"] = int(plan.max_tokens) if plan is not None else int(
                    entry.get("max_tokens", 0) or 0
                )
                budget_cap = None
            else:
                budget_cap = self._processor._reservoir_budget_cap(
                    configured_max_tokens, plan, entry
                )
                entry["max_tokens"] = budget_cap
            self._processor._enable_reservoir_candidates(entry, configured_max_tokens, plan)
            self._pending += 1

        # The priority draw is per-module work.  Dynamic captures keep it
        # outside the module lock so the existing #5233 lock granularity is
        # unchanged; planned captures only need it when a reservoir appeared
        # while this capture was booking.
        priorities = None
        try:
            if not planned:
                priorities = self._processor._reservoir_priorities(
                    priority_key, int(length)
                )
        except BaseException:
            with self._condition:
                self._pending -= 1
                self._condition.notify_all()
            raise

        with self._condition:
            try:
                entry = self.entry
                reservoir_exists = entry.get("reservoir_buffer") is not None
                if planned and not reservoir_exists and not reopen_materialized:
                    entry.setdefault("inputs", []).append(
                        tensor if tensor.dim() == 3 else rows.unsqueeze(0)
                    )
                    entry.setdefault("input_sources", []).append(slot)
                    if count:
                        entry.setdefault("provenance", []).extend(
                            (slot, int(row)) for row in row_indices.tolist()
                        )
                else:
                    if planned:
                        budget_cap = self._processor._reservoir_budget_cap(
                            configured_max_tokens, plan, entry
                        )
                        entry["max_tokens"] = budget_cap
                        priorities = self._processor._reservoir_priorities(
                            priority_key, int(length)
                        ).index_select(0, row_indices)
                    self._processor._merge_reservoir_rows(
                        entry,
                        rows,
                        priorities,
                        source_index=slot,
                        budget_cap=int(budget_cap),
                        row_indices=row_indices,
                    )
            finally:
                self._pending -= 1
                self._condition.notify_all()
        return True

    def finalize(self, max_tokens: Optional[int]) -> Optional[_AWQTokenRowView]:
        """Publish one stable row/provenance view for replay."""

        with self._condition:
            while self._pending:
                self._condition.wait()
            if self._finalized is not None:
                return self._finalized
            self._finalized = self._finalize_locked(max_tokens)
            return self._finalized

    def _finalize_locked(self, max_tokens: Optional[int]) -> Optional[_AWQTokenRowView]:
        entry = self.entry
        if entry.get("reservoir_buffer") is not None:
            self._processor._materialize_reservoir_provenance(entry)
        if entry.pop("reservoir_materialized", False):
            # A caller materialized the reservoir directly before replay.  The
            # rows and provenance are already the replay layout; keep them
            # instead of treating the packed view as one planned chunk.
            inputs = entry.get("inputs") or []
            if not inputs:
                return None
            rows = inputs[0]
            provenance = list(entry.get("provenance") or [])
            batch_indices = list(entry.get("batch_indices") or [])
            row_counts = list(entry.get("batch_row_counts") or [])
            source_count = max((int(source) for source, _row in provenance), default=-1) + 1
            if len(batch_indices) < source_count:
                batch_indices.extend([None] * (source_count - len(batch_indices)))
            if len(row_counts) < source_count:
                row_counts.extend([0] * (source_count - len(row_counts)))
            entry["inputs"] = [rows]
            return _AWQTokenRowView(
                rows=rows,
                provenance=provenance,
                batch_indices=batch_indices,
                row_counts=row_counts,
                source_tensors=[rows],
                raw_tokens=int(entry.get("raw_tokens", int(rows.shape[-2])) or int(rows.shape[-2])),
                max_tokens=int(entry.get("max_tokens", int(rows.shape[-2])) or int(rows.shape[-2])),
            )
        inputs = list(entry.get("inputs") or [])
        if not inputs:
            return None
        provenance = list(entry.get("provenance") or [])
        batch_indices = list(entry.get("batch_indices") or [])
        row_counts = list(entry.get("batch_row_counts") or [])
        sources = self._plan_chunk_sources(entry, inputs, provenance)

        order = list(range(len(inputs)))
        if sources and all(
            0 <= int(source) < len(batch_indices)
            and batch_indices[int(source)] is not None
            and int(batch_indices[int(source)]) >= 0
            for source in sources
        ):
            order.sort(key=lambda index: int(batch_indices[int(sources[index])]))

        ordered_tensors = [inputs[index] for index in order]
        ordered_sources = [int(sources[index]) for index in order]
        ordered_batch_indices: List[Optional[int]] = []
        ordered_row_counts: List[int] = []
        for position, source in enumerate(ordered_sources):
            ordered_batch_indices.append(
                batch_indices[source] if source < len(batch_indices) else None
            )
            if source < len(row_counts) and int(row_counts[source]) > 0:
                ordered_row_counts.append(int(row_counts[source]))
            else:
                tensor = ordered_tensors[position]
                hidden = max(int(tensor.shape[-1]), 1)
                ordered_row_counts.append(int(tensor.numel() // hidden))

        # Planned chunks were already sampled to the plan's own budget.  The
        # caller recomputes a budget from the chunk list, which would treat
        # each sampled chunk as a fresh calibration batch and shrink an
        # 80-row replay to the largest 40-row chunk.  Keep the plan budget.
        plan_budget = int(entry.get("max_tokens", 0) or 0)
        keep_plan_chunks = bool(provenance)
        if keep_plan_chunks and plan_budget > 0:
            max_tokens = plan_budget
        elif max_tokens is None or int(max_tokens) <= 0:
            max_tokens = plan_budget
        if int(max_tokens) <= 0:
            max_tokens = self._processor._token_row_budget_for_counts(ordered_row_counts)
        if int(max_tokens) <= 0:
            max_tokens = max(sum(ordered_row_counts), 1)

        # Planned chunks already carry the original row indices.  Preserve
        # them instead of re-deriving them from the sampled chunk positions,
        # which would turn local row 3 into row 1 after a partial quota.
        rows_by_source: Dict[int, List[int]] = {}
        for source, row in provenance:
            rows_by_source.setdefault(int(source), []).append(int(row))
        chunk_rows: List[Optional[List[int]]] = []
        for position, source in enumerate(ordered_sources):
            tensor = ordered_tensors[position]
            hidden = max(int(tensor.shape[-1]), 1)
            count = int(tensor.numel() // hidden)
            indices = rows_by_source.get(source)
            chunk_rows.append(indices if indices is not None and len(indices) == count else None)

        total_rows = sum(len(indices) if indices is not None else 0 for indices in chunk_rows)
        if keep_plan_chunks and plan_budget <= 0:
            # A pre-sampled chunk list without a recorded budget already owns
            # its rows; do not re-sample it from the chunk-shaped budget.
            actual_rows = sum(
                int(tensor.numel() // max(int(tensor.shape[-1]), 1))
                for tensor in ordered_tensors
            )
            max_tokens = max(total_rows, actual_rows, 1)
        if all(indices is not None for indices in chunk_rows) and total_rows <= int(max_tokens):
            hidden = max(int(ordered_tensors[0].shape[-1]), 1)
            rows = torch.cat(
                [tensor.reshape(-1, hidden) for tensor in ordered_tensors], dim=0
            ).unsqueeze(0)
            packed_provenance = [
                (position, int(row))
                for position, indices in enumerate(chunk_rows)
                for row in indices
            ]
            packed_raw = total_rows
        else:
            rows, packed_raw, packed_provenance = AWQProcessor._pack_token_rows(
                ordered_tensors,
                max_tokens=int(max_tokens),
                with_provenance=True,
            )
            # `_pack_token_rows` already reports its source in ordered-tensor
            # index space (`row_sources[batch_index]` indexes the full list,
            # including empty tensors).  Shifting it through a non-empty-only
            # list applied the leading-empty offset a second time, so a
            # zero-quota batch before a non-empty one replayed another batch's
            # document (#6264).  Only the row is local to the sampled chunk.
            remapped: List[Tuple[int, int]] = []
            for packed_position, packed_row in packed_provenance:
                position = int(packed_position)
                indices = chunk_rows[position] if 0 <= position < len(chunk_rows) else None
                if indices is not None and 0 <= int(packed_row) < len(indices):
                    packed_row = indices[int(packed_row)]
                remapped.append((position, int(packed_row)))
            packed_provenance = remapped
        raw_tokens = int(entry.get("raw_tokens", packed_raw) or packed_raw)
        entry["inputs"] = [rows]
        entry["provenance"] = list(packed_provenance)
        entry["batch_indices"] = list(ordered_batch_indices)
        entry["batch_row_counts"] = list(ordered_row_counts)
        entry["input_sources"] = list(range(len(ordered_tensors)))
        entry["max_tokens"] = int(max_tokens)
        entry["raw_tokens"] = raw_tokens
        return _AWQTokenRowView(
            rows=rows,
            provenance=list(packed_provenance),
            batch_indices=list(ordered_batch_indices),
            row_counts=list(ordered_row_counts),
            source_tensors=ordered_tensors,
            raw_tokens=raw_tokens,
            max_tokens=int(max_tokens),
        )

    @staticmethod
    def _plan_chunk_sources(
        entry: Dict[str, Any],
        inputs: List[torch.Tensor],
        provenance: List[Tuple[int, int]],
    ) -> List[int]:
        """Map each planned chunk to the capture slot its provenance names."""

        recorded = entry.get("input_sources")
        if isinstance(recorded, list) and len(recorded) == len(inputs):
            return [int(source) for source in recorded]
        if not provenance:
            return list(range(len(inputs)))
        # Provenance is extended in the same order as `inputs` is appended, so
        # the first occurrence order of its sources is the chunk order.
        order: List[int] = []
        seen = set()
        for source, _row in provenance:
            source = int(source)
            if source not in seen:
                seen.add(source)
                order.append(source)
        if len(order) == len(inputs):
            return order
        return list(range(len(inputs)))


def _awq_strategy_bounds_tile(
    values: torch.Tensor,
    strategy: FallbackStrategy,
    sigma: float,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select one row tile's fallback interval, widening the tile if asked."""

    if compute_dtype is not None and compute_dtype != values.dtype:
        values = values.to(dtype=compute_dtype)

    if strategy is FallbackStrategy.MIDPOINT:
        return (
            values.amin(dim=1, keepdim=True),
            values.amax(dim=1, keepdim=True),
        )
    if strategy is FallbackStrategy.MEAN:
        center = values.mean(dim=1, keepdim=True)
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.MEDIAN:
        center = values.median(dim=1, keepdim=True).values
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.STDCLIP:
        center = values.mean(dim=1, keepdim=True)
        deviation = values.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
        return center - sigma * deviation, center + sigma * deviation
    raise ValueError(f"Unsupported AWQ fallback strategy: {strategy}")


def _awq_strategy_bounds_typed(
    values: torch.Tensor,
    strategy: FallbackStrategy,
    sigma: float,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select a fallback strategy's per-row interval in ``values``' dtype.

    MEAN and MEDIAN subtract the row center from every group element before
    taking the maximum magnitude.  On a large weight that ``(values - center)``
    plane is weight-sized.  Each flattened group row is independent, so the
    same arithmetic runs on bounded row tiles; the interval tensors keep their
    original shape and dtype.
    """

    if values.ndim < 2 or values.numel() <= _AWQ_SYMMETRIC_TILE_ELEMENTS:
        return _awq_strategy_bounds_tile(values, strategy, sigma, compute_dtype)
    leading = values.shape[0]
    row_elements = max(values.numel() // max(leading, 1), 1)
    tile_rows = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // row_elements)
    if tile_rows >= leading:
        return _awq_strategy_bounds_tile(values, strategy, sigma, compute_dtype)
    minimums = []
    maximums = []
    for start in range(0, leading, tile_rows):
        end = min(start + tile_rows, leading)
        minimum, maximum = _awq_strategy_bounds_tile(
            values[start:end], strategy, sigma, compute_dtype
        )
        minimums.append(minimum)
        maximums.append(maximum)
    return torch.cat(minimums, dim=0), torch.cat(maximums, dim=0)


def _awq_strategy_bounds(
    w: torch.Tensor, strategy: FallbackStrategy, *, sigma: float = 3.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the per-row weight range selected by a fallback strategy.

    The ranges match the GPTQ fallback branches. AWQ maps them onto its own
    packed code layout in :meth:`AWQProcessor.pseudo_quantize_tensor`; the
    strategy only decides which values the grid must cover.

    A finite FP16 group can have a population standard deviation of 60000, so
    ``3 * std`` is 180000: forming that endpoint in FP16 overflows to infinity
    even though the selected interval and its INT4 codes decode finitely
    (#5821). MEAN/MEDIAN have the same problem when ``center +- deviation``
    leaves the FP16 range. Keep the narrow arithmetic whenever it is finite so
    ordinary ranges keep their exact previous grid, and recompute only an
    overflowing interval in at least FP32.
    """

    minimum, maximum = _awq_strategy_bounds_typed(w, strategy, sigma)
    if strategy is FallbackStrategy.MIDPOINT:
        # The raw extrema of finite weights are finite, so nothing can overflow.
        return minimum, maximum
    if bool(torch.isfinite(minimum).all() & torch.isfinite(maximum).all()):
        return minimum, maximum
    wide = torch.promote_types(w.dtype, torch.float32)
    if wide == w.dtype:
        # The input itself is already wide or non-finite; there is no wider
        # arithmetic left to try.
        return minimum, maximum
    # Widen one row tile at a time instead of materializing a full widened
    # weight plane before recomputing the overflowing interval.
    return _awq_strategy_bounds_typed(w, strategy, sigma, compute_dtype=wide)


def _awq_scaled_offset_replay(
    codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
) -> torch.Tensor:
    """Simulate the packed FP16 scaled-zero FMA used by GEMV_FAST."""
    stored_scales = scales.to(torch.float16)
    offset = scaled_zero_offset(stored_scales, zeros, validate=False)
    return (codes.float() * stored_scales.float() + offset.float()).to(torch.float16)


def _awq_symmetric_decode_dtype(
    dtype: torch.dtype, fmt: Optional[FORMAT]
) -> torch.dtype:
    """Dtype in which a group's checkpoint scale is decoded.

    AWQ GEMM and Marlin keep an FP16/BF16 source scale and otherwise store
    FP16; GEMV, GEMV-fast and LLM-AWQ always store FP16. BitBLAS keeps the
    packed scale at the source precision. The staged grid must be finite in
    this dtype, not only in the source weight dtype: a wider source scale is
    narrowed by the packer, and the kernel decodes the narrowed value.
    """

    if fmt == FORMAT.BITBLAS:
        return dtype
    return awq_storage_dtype(dtype, gemm=fmt in (FORMAT.GEMM, FORMAT.MARLIN))


@functools.lru_cache(maxsize=None)
def _awq_symmetric_scale_limit(decode_dtype: torch.dtype, factor: int) -> float:
    """Largest ``decode_dtype`` scale whose top code decodes finitely.

    A symmetric group decodes code ``c`` as ``c * scale``, so its checkpoint is
    only usable while ``factor * stored_scale`` is finite. ``amax / max_code``
    rounds to the nearest representable scale and can cross the overflow
    midpoint: FP16 ``65504 / 7`` rounds *up* to 9360 and ``7 * 9360`` is 65520,
    the value FP16 rounds to infinity. The largest usable FP16 scale is the next
    representable value down, 9352, whose top code decodes to 65464.

    The finite maximum itself is a usable bound: a product at or below it rounds
    back into range. So only a rounding artefact is stepped over, and a margin
    such as ``limit * (1 - eps)`` would drop a code that does fit (it would cut
    ``7 * 9352`` down to code 6).

    ``factor`` is the widest decoded magnitude in units of the scale, which is
    the top code of the grid. GEMV-fast and LLM-AWQ store an additional
    ``-2 ** (bits - 1) * scale`` offset in the checkpoint and reject a
    non-finite one in ``scaled_zero_offset``; that check is strictly stronger
    than this bound, so it stays their fail-closed guard and no scale is
    lowered here on its behalf.

    Compute the limit once on the CPU. The resulting scalar lets the CUDA
    selection run directly on the scales' ordinal without a mixed-device
    tensor operand or a device synchronization.
    """

    with torch.inference_mode(False):
        zero = torch.zeros((), dtype=decode_dtype, device="cpu")
        limit = torch.tensor(
            float(torch.finfo(decode_dtype).max) / factor, dtype=torch.float64, device="cpu"
        ).to(decode_dtype)
        # The float64 division can land one step above the bound and the narrow
        # cast can round up to it, so step down until the top product is finite.
        for _ in range(2):
            limit = torch.where(
                torch.isfinite(limit * factor), limit, torch.nextafter(limit, zero)
            )
    return float(limit)


def _awq_symmetric_code_bound(
    scales: torch.Tensor, max_code: int, decode_dtype: torch.dtype
) -> torch.Tensor:
    """Largest symmetric code magnitude whose decoded value is finite.

    A group decodes code ``c`` as ``c * scale``, so a group whose scale is
    large enough for its top code to overflow the decode dtype cannot be
    exported whole. ``floor(limit / scale)`` keeps every code that does decode
    finitely; an ordinary group resolves to ``max_code`` and keeps its grid.

    The quotient runs in float64 and the product is rechecked in the decode
    dtype, because a quotient that rounds up would admit a code whose narrow
    product overflows. The bound is a per-group column, so the caller can
    clamp a whole candidate tile without another reduction.
    """

    # MPS has no float64; the bound is a per-group column, so the quotient runs
    # on the host there and the result returns to the scales' device.
    stored = scales.to(decode_dtype)
    wide_stored = wide_float64(stored)
    # A Python float divides as the same float64 scalar without allocating a
    # device tensor for every candidate group.
    limit = float(torch.finfo(decode_dtype).max)
    bound = torch.floor(limit / wide_stored).clamp(max=max_code)
    # Reuse the host copy on MPS. Widening was exact, so converting back
    # recovers the stored values for the decode-dtype product.
    if wide_stored.device != stored.device:
        stored = wide_stored.to(decode_dtype)
    bound = torch.where(
        torch.isfinite(bound.to(decode_dtype) * stored), bound, bound - 1
    )
    return bound.clamp_(min=0).to(device=scales.device, dtype=scales.dtype)


def _awq_repair_symmetric_scale(
    scales: torch.Tensor,
    amplitude: torch.Tensor,
    factor: int,
    decode_dtype: torch.dtype,
) -> torch.Tensor:
    """Move only the scales whose top code cannot be exported onto the grid.

    A group whose amplitude is already outside the decode dtype has given up
    its top codes through the clip decision, so its scale is not tightened
    here; that would silently change the selected interval. A non-finite scale
    is the packer's fail-closed storage error and is left for it to report.
    Every other group, which is the whole ordinary case, keeps its exact
    previous scale, so its grid is bit-identical and no host read is needed.
    """

    stored = scales.to(decode_dtype)
    overflowing = (
        torch.isfinite(stored)
        & torch.isfinite(amplitude.to(decode_dtype))
        & ~torch.isfinite(stored * factor)
    )
    return torch.where(
        overflowing, _awq_symmetric_scale_limit(decode_dtype, factor), scales
    )


def _awq_abs_amax_dim0(weight: torch.Tensor) -> torch.Tensor:
    """Per-input-channel maximum magnitude, reduced in bounded output-row tiles.

    ``weight.abs().amax(dim=0)`` materializes a full weight-sized magnitude
    plane. The scale search only needs the per-column maximum to classify
    whether a group can skip the symmetric overflow guards, so the reduction
    walks output-row tiles whose magnitude plane is bounded by
    ``_AWQ_SYMMETRIC_TILE_ELEMENTS``. Elementwise ``maximum`` propagates NaN
    exactly like the full reduction, so the conservative classification is
    unchanged.
    """

    weight = weight.detach()
    if weight.ndim < 2 or weight.numel() <= _AWQ_SYMMETRIC_TILE_ELEMENTS:
        return weight.abs().amax(dim=0)
    row_elements = max(weight.numel() // weight.shape[0], 1)
    tile_rows = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // row_elements)
    column_max = weight[:tile_rows].abs().amax(dim=0)
    for start in range(tile_rows, weight.shape[0], tile_rows):
        tile_max = weight[start : start + tile_rows].abs().amax(dim=0)
        column_max = torch.maximum(column_max, tile_max)
    return column_max


def _awq_abs_amax_tiled(weight: torch.Tensor) -> torch.Tensor:
    """Global ``weight.abs().amax()`` reduced in bounded leading-axis tiles.

    The clip search checks the whole weight's magnitude against the safe range
    before it decides whether the symmetric grid guards can be skipped.  A
    single ``abs().amax()`` materializes a full weight-sized magnitude plane;
    reducing row tiles and combining with ``torch.maximum`` preserves NaN
    propagation and the exact scalar result.
    """

    if weight.ndim == 0 or weight.numel() <= _AWQ_SYMMETRIC_TILE_ELEMENTS:
        return weight.abs().amax()
    leading = weight.shape[0]
    row_elements = max(weight.numel() // max(leading, 1), 1)
    tile_rows = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // row_elements)
    if tile_rows >= leading:
        return weight.abs().amax()
    result = None
    for start in range(0, leading, tile_rows):
        tile_max = weight[start : start + tile_rows].abs().amax()
        result = tile_max if result is None else torch.maximum(result, tile_max)
    return result


def _awq_abs_amax_last_dim(weight: torch.Tensor) -> torch.Tensor:
    """``weight.abs().amax(dim=-1)`` reduced in bounded leading-axis tiles."""

    if weight.ndim == 0 or weight.numel() <= _AWQ_SYMMETRIC_TILE_ELEMENTS:
        return weight.abs().amax(dim=-1)
    leading = weight.shape[0]
    row_elements = max(weight.numel() // max(leading, 1), 1)
    tile_rows = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // row_elements)
    if tile_rows >= leading:
        return weight.abs().amax(dim=-1)
    parts = []
    for start in range(0, leading, tile_rows):
        parts.append(weight[start : start + tile_rows].abs().amax(dim=-1))
    return torch.cat(parts, dim=0)


def _awq_abs_amax_tokens(feature: torch.Tensor) -> torch.Tensor:
    """Clip-search activation magnitude maxima reduced in token-axis tiles."""

    if feature.ndim != 4 or feature.numel() <= _AWQ_SYMMETRIC_TILE_ELEMENTS:
        return feature.abs().amax(dim=(0, 1, 3))
    tokens = int(feature.shape[1])
    if tokens <= 0:
        return feature.abs().amax(dim=(0, 1, 3))
    per_token = max(feature.numel() // tokens, 1)
    tile_tokens = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // per_token)
    if tile_tokens >= tokens:
        return feature.abs().amax(dim=(0, 1, 3))
    result = None
    for start in range(0, tokens, tile_tokens):
        tile_max = feature[:, start : start + tile_tokens].abs().amax(dim=(0, 1, 3))
        result = tile_max if result is None else torch.maximum(result, tile_max)
    return result


def _awq_all_finite_tiled(
    tensor: torch.Tensor, *, tile_elements: int = _AWQ_SYMMETRIC_TILE_ELEMENTS
) -> bool:
    """``torch.isfinite(tensor).all()`` without a full-size boolean plane."""

    if tensor.numel() <= tile_elements or tensor.ndim == 0:
        return bool(torch.isfinite(tensor).all())
    rows = int(tensor.shape[0])
    if rows <= 0:
        return bool(torch.isfinite(tensor).all())
    row_elements = max(tensor.numel() // rows, 1)
    tile_rows = max(1, tile_elements // row_elements)
    if tile_rows >= rows:
        return bool(torch.isfinite(tensor).all())
    finite = torch.ones((), dtype=torch.bool, device=tensor.device)
    for start in range(0, rows, tile_rows):
        tile_ok = torch.isfinite(tensor[start : start + tile_rows]).all()
        torch.logical_and(finite, tile_ok, out=finite)
    return bool(finite)


def _awq_codes_within_bounds(
    codes: torch.Tensor,
    code_lo: torch.Tensor,
    code_hi: torch.Tensor,
    group_map: torch.Tensor,
) -> bool:
    """Check per-group code bounds one bounded output-row tile at a time."""

    rows, columns = codes.shape
    tile_rows = max(
        1, _AWQ_AFFINE_TILE_ELEMENTS // max(int(columns), 1)
    )
    inside = torch.ones((), dtype=torch.bool, device=codes.device)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rows_slice = slice(start, end)
        tile_codes = codes[rows_slice]
        lo = code_lo[rows_slice].index_select(1, group_map)
        hi = code_hi[rows_slice].index_select(1, group_map)
        outside = (tile_codes < lo) | (tile_codes > hi)
        torch.logical_and(inside, ~outside.any(), out=inside)
    return bool(inside)


def _awq_codes_round_trip(
    weight: torch.Tensor,
    codes: torch.Tensor,
    stored_scales: torch.Tensor,
    zeros_logical: torch.Tensor,
    group_index: int,
    max_code: int,
) -> bool:
    """Check ``awq_affine_codes(weight) == codes`` in bounded row tiles."""

    rows, columns = weight.shape
    tile_rows = max(
        1, _AWQ_AFFINE_TILE_ELEMENTS // max(int(columns), 1)
    )
    matched = torch.ones((), dtype=torch.bool, device=weight.device)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rows_slice = slice(start, end)
        recovered = awq_affine_codes(
            weight[rows_slice],
            stored_scales[rows_slice],
            zeros_logical[rows_slice],
            group_index,
            max_code,
        )
        equal = (
            recovered.to(dtype=torch.int64)
            == codes[rows_slice].to(dtype=torch.int64)
        )
        torch.logical_and(matched, equal.all(), out=matched)
    return bool(matched)


def _awq_gather_rows(
    parts: List[torch.Tensor], indices: torch.Tensor
) -> torch.Tensor:
    """Gather rows named by concatenated-part ``indices`` without a full cat."""

    if not parts:
        return indices.new_empty((0, 0))
    width = int(parts[0].shape[1])
    dtype = parts[0].dtype
    device = parts[0].device
    if int(indices.numel()) == 0:
        return torch.empty((0, width), dtype=dtype, device=device)
    selected = torch.empty(
        (int(indices.numel()), width), dtype=dtype, device=device
    )
    start = 0
    for part in parts:
        count = int(part.shape[0])
        if count <= 0:
            continue
        end = start + count
        mask = (indices >= start) & (indices < end)
        if bool(mask.any()):
            local = indices[mask] - start
            selected[mask] = part.index_select(0, local)
        start = end
    return selected


def _awq_w_wq_diff(
    source_weight: torch.Tensor, wq: torch.Tensor, *, fp16_diff: bool
) -> torch.Tensor:
    """Return the EoRA weight delta in the checkpoint's requested precision.

    The FP32 branch previously widened both operands into two full FP32
    planes before subtracting into a third.  When the source already is FP32
    the subtraction result is the only plane; otherwise the source is widened
    once into the result plane and the quantized weight is subtracted into it.
    """

    if fp16_diff:
        return source_weight - wq
    if source_weight.dtype == torch.float32 and wq.dtype != torch.float64:
        return source_weight - wq
    if wq.dtype in (torch.float16, torch.bfloat16, torch.float32):
        diff = source_weight.to(dtype=torch.float32)
        diff.sub_(wq)
        return diff
    return (
        source_weight.to(dtype=torch.float32)
        - wq.to(dtype=torch.float32)
    )


def _awq_symmetric_bound_flags(
    entries: List[Optional[Tuple[torch.Tensor, torch.dtype]]],
    candidate_abs: Optional[torch.Tensor],
    *,
    margin: float = 0.99,
) -> List[bool]:
    """Check whether every candidate keeps each linear inside its decode dtype.

    A scaled column maximum well inside the decode range guarantees that the
    symmetric staging guards have nothing to repair. The margin absorbs
    rounding in the staged product and scale store.
    """

    flags = [False] * len(entries)
    if candidate_abs is None or not candidate_abs.numel():
        return flags

    pending_by_device: Dict[
        torch.device, List[Tuple[int, torch.Tensor, torch.dtype]]
    ] = {}
    for index, entry in enumerate(entries):
        if entry is None:
            continue
        master, decode_dtype = entry
        if not master.numel():
            continue
        pending_by_device.setdefault(master.device, []).append(
            (index, master, decode_dtype)
        )

    for device, pending in pending_by_device.items():
        candidates = candidate_abs.to(device=device)
        scaled_maxima = []
        for _, master, _ in pending:
            column_max = _awq_abs_amax_dim0(master)
            scaled_maxima.append((column_max.unsqueeze(0) * candidates).amax())

        # Transfer one vector per device and compare in Python float precision.
        # A tensor comparison can round the limit up to the product's dtype.
        host_maxima = torch.stack(scaled_maxima).cpu().tolist()
        for (index, _, decode_dtype), scaled_max in zip(pending, host_maxima, strict=True):
            limit = float(torch.finfo(decode_dtype).max) * margin
            flags[index] = math.isfinite(scaled_max) and scaled_max <= limit
    return flags


def _awq_stage_symmetric_rows(
    src_view: torch.Tensor,
    dst_view: torch.Tensor,
    *,
    abs_max: Optional[torch.Tensor],
    bits: int,
    decode_dtype: torch.dtype,
    skip_symmetric_bounds: bool,
    scales_out: Optional[torch.Tensor] = None,
) -> None:
    """Stage a symmetric candidate grid into ``dst_view`` one row tile at a time.

    The previous staging path materialized the full ``abs()`` magnitude plane
    and a full FP32/FP64 quotient plane for every candidate. Each row of the
    flattened group view is independent, so processing whole rows in bounded
    tiles keeps the transient planes bounded while preserving the exact
    elementwise arithmetic, row maxima, guard repairs and clamp order. When
    ``src_view`` and ``dst_view`` alias the live weight, each tile computes its
    quotient before copying into the same rows, so the source is read before it
    is overwritten. An optional ``scales_out`` receives each row's repaired
    scale for callers that return it alongside the staged values.
    """

    rows, row_elements = src_view.shape
    tile_rows = max(
        1, _AWQ_SYMMETRIC_TILE_ELEMENTS // max(row_elements, 1)
    )
    max_int = 2 ** (bits - 1) - 1
    floor = scale_storage_floor(decode_dtype)
    abs_max_rows = (
        abs_max.reshape(rows, 1) if abs_max is not None else None
    )
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rows_slice = slice(start, end)
        src_tile = src_view[rows_slice]
        dst_tile = dst_view[rows_slice]
        if abs_max_rows is None:
            max_val = src_tile.abs().amax(dim=1, keepdim=True)
        else:
            max_val = abs_max_rows[rows_slice]
        scales = (max_val / max_int).to(src_view.dtype).clamp_(min=floor)
        if not skip_symmetric_bounds:
            scales = _awq_repair_symmetric_scale(
                scales, max_val, max_int, decode_dtype
            )
        if scales_out is not None:
            scales_out[rows_slice].copy_(scales)
        dst_tile.copy_(_awq_round_quotient(src_tile, scales))
        if not skip_symmetric_bounds:
            bound = _awq_symmetric_code_bound(scales, max_int, decode_dtype)
            torch.clamp(dst_tile, -bound, bound, out=dst_tile)
        dst_tile.mul_(scales)


def _awq_stage_affine_rows(
    src_view: torch.Tensor,
    dst_view: torch.Tensor,
    *,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
    repair: bool,
    scaled_offset: bool,
    pack_out: Optional[torch.Tensor] = None,
    stored_scales: Optional[torch.Tensor] = None,
    offsets: Optional[torch.Tensor] = None,
) -> None:
    """Stage an asymmetric AWQ grid into ``dst_view`` in bounded row tiles.

    The previous asymmetric path materialized the full rounded code plane, the
    full FP32 pack plane and, for GEMV-fast/LLM-AWQ, a full FP32 replay plane
    beside its FP16 output.  Each flattened group row is independent, so the
    same arithmetic runs one row tile at a time.  When ``src_view`` and
    ``dst_view`` alias the live weight, each tile rounds its source rows before
    overwriting them.  ``pack_out`` optionally receives the exact FP32
    reconstruction the packer expects, written in place.
    """

    rows, row_elements = src_view.shape
    tile_rows = max(
        1, _AWQ_AFFINE_TILE_ELEMENTS // max(row_elements, 1)
    )
    max_code = (1 << int(bits)) - 1
    if scaled_offset:
        if stored_scales is None:
            stored_scales = scales.to(torch.float16)
        if offsets is None:
            offsets = scaled_zero_offset(
                stored_scales, zeros, validate=False
            )
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rows_slice = slice(start, end)
        src_tile = src_view[rows_slice]
        dst_tile = dst_view[rows_slice]
        scale_tile = scales[rows_slice]
        zero_tile = zeros[rows_slice]
        codes_tile = _awq_round_affine_codes(
            src_tile, scale_tile, zero_tile, max_code
        )
        if repair:
            _awq_bound_affine_into(
                codes_tile, zero_tile, scale_tile, max_code
            )
        if scaled_offset:
            stored_tile = stored_scales[rows_slice]
            offset_tile = offsets[rows_slice]
            # ``codes_tile.float()`` aliases the codes when they are already
            # FP32; copy so the in-place FMA below cannot mutate them before
            # the pack plane reads them.
            replay = codes_tile.to(dtype=torch.float32, copy=True)
            replay.mul_(stored_tile.float())
            replay.add_(offset_tile.float())
            replay = replay.to(torch.float16)
            dst_tile.copy_(replay)
            del replay
            if pack_out is not None:
                pack_tile = pack_out[rows_slice]
                pack_tile.copy_(codes_tile)
                pack_tile.sub_(zero_tile.float())
                pack_tile.mul_(stored_tile.float())
        else:
            dst_tile.copy_(codes_tile)
            dst_tile.sub_(zero_tile)
            dst_tile.mul_(scale_tile)
            if pack_out is not None:
                pack_tile = pack_out[rows_slice]
                pack_tile.copy_(codes_tile)
                pack_tile.sub_(zero_tile.float())
                pack_tile.mul_(scale_tile.float())


#: Sentinel for "the model's declared position limit has not been resolved yet".
#: A resolved `None` must be cached too: configs without a limit are common.
_POSITION_LIMIT_UNRESOLVED = object()


@dataclass(frozen=True)
class _RotaryReplayPlan:
    """The forward arguments a rotary needs beyond ``(x, position_ids)``."""

    parameters: Tuple[str, ...]
    required_extra: Tuple[str, ...]


@functools.lru_cache(maxsize=None)
def _cached_rotary_plan(forward: Callable) -> _RotaryReplayPlan:
    """Resolve one rotary forward implementation's replay plan, once."""

    try:
        signature = inspect.signature(forward)
    except (TypeError, ValueError):
        return _RotaryReplayPlan((), ())
    parameters = tuple(
        name for name in signature.parameters if name not in ("self", "cls")
    )
    positional = [
        signature.parameters[name]
        for name in parameters
        if signature.parameters[name].kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    consumed = {parameter.name for parameter in positional[:2]}
    required_extra = []
    for name in parameters:
        parameter = signature.parameters[name]
        if name in consumed:
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is not inspect.Parameter.empty:
            continue
        required_extra.append(name)
    return _RotaryReplayPlan(parameters, tuple(required_extra))


def _rotary_replay_plan(rotary: nn.Module) -> _RotaryReplayPlan:
    """The cached replay plan for ``rotary``'s forward implementation.

    ``_get_rotary_for_device`` deep-copies a rotary per device and AWQ prepares
    the replay scaffolding once per chunk, so resolving the plan from the
    underlying function keeps this off the per-batch path.
    """

    forward = getattr(rotary, "forward", None)
    if forward is None:
        return _RotaryReplayPlan((), ())
    return _cached_rotary_plan(getattr(forward, "__func__", forward))


def _rotary_sequence_length(position_ids, seq_len: Optional[int]) -> Optional[int]:
    """The sequence length a native decoder passes to its rotary embedding.

    DeepSeek-V2/VL2 call ``rotary(x, position_ids, seq_len)`` with
    ``seq_len = max(past + length, int(position_ids.max()) + 1)``. AWQ replays
    prefill activations without a cache prefix, so the equivalent is the
    activation length or one past the highest replayed position.
    """

    if not torch.is_tensor(position_ids) or int(position_ids.numel()) == 0:
        return None if seq_len is None else int(seq_len)
    try:
        highest = int(position_ids.max())
    except (RuntimeError, TypeError):
        # Meta tensors and other non-readable layouts keep the activation
        # length; only a real replay can expose a position beyond it.
        return None if seq_len is None else int(seq_len)
    if seq_len is None:
        return highest + 1
    return max(int(seq_len), highest + 1)


def _forward_accepts_var_kwargs(module: nn.Module) -> bool:
    """Whether ``module.forward`` collects unknown keywords into ``**kwargs``.

    A forward declared as ``(hidden_states, cache=None, **kwargs)``
    reads its real inputs out of the catch-all: Hymba's ``HymbaBlock`` takes
    ``attention_mask``, ``position_ids``, ``kv_last_layer`` and ``use_swa``
    that way (#4891). Every name-based signature filter therefore has to treat
    such a module as accepting every key, not as accepting none of them.

    This inspects the *declared* signature: ``inspect.signature`` follows
    ``__wrapped__``, so an instance-level forward wrapper that carries
    ``functools.wraps(original_forward)`` is reported with the signature of the
    forward it replaces. That distinction keeps this predicate from mistaking
    AWQ's all-experts replay wrapper for a real ``**kwargs`` block (#5095).
    """

    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _is_recurrent_attn_layer_type(layer_type: Optional[str]) -> bool:
    """Whether ``layer_type`` is a recurrent / convolution mixer, not attention.

    ``transformers`` 5 maps each declared layer type to the function that builds
    its mask (``LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING``). The ``linear_attention``
    and ``conv`` entries build the mask with ``create_recurrent_attn_mask``,
    which returns ``None`` for an unpadded batch and a planar ``[batch, seq]``
    keep mask otherwise. Those mixers apply it with
    ``hidden * attention_mask[:, :, None]``, so they can never consume the
    additive ``[1, 1, T, T]`` grid an attention layer takes (issue #4671).
    """

    if not layer_type:
        return False
    try:
        from gptqmodel.models.ports.runtime import (
            LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING,
            create_recurrent_attn_mask,
        )
    except ImportError:  # pragma: no cover - older transformers
        return False
    builder = LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING.get(layer_type)
    return builder is create_recurrent_attn_mask


# Portable Torch kernel that packs the *same* checkpoint layout as each AWQ
# format. A shape fallback must stay inside its format: `AwqTorchLinear` writes
# the GEMM layout, so using it for a GEMV/GEMV_FAST/LLM_AWQ module would put a
# GEMM-layout module into a checkpoint whose loader reads every module in the
# format's own layout.
_AWQ_PORTABLE_KERNEL_BY_FORMAT = {
    FORMAT.GEMM: AwqTorchLinear,
    FORMAT.GEMV: AwqGEMVTorchLinear,
    FORMAT.GEMV_FAST: AwqGEMVFastTorchLinear,
    FORMAT.LLM_AWQ: LLMAwqTorchLinear,
}


def _awq_module_features(module: nn.Module) -> Tuple[int, int]:
    if is_transformers_conv1d(module):
        return int(module.weight.shape[0]), int(module.weight.shape[1])
    return (
        int(getattr(module, "in_features", 0) or 0),
        int(getattr(module, "out_features", 0) or 0),
    )


def _kernel_shape_supported(
    kernel, in_features: int, out_features: int, group_size: Optional[int] = None
) -> bool:
    """Return whether ``kernel`` declares it can pack this module shape.

    Uses the kernel's own static shape contract
    (``CONSTRAINTS.in_features_divisible_by and CONSTRAINTS.out_features_divisible_by`` through
    ``_validate_shape_constraints``) plus, when the kernel has one, its static
    group-size/shape rule (``_validate_group_size_shape``), rather than the full
    ``validate``: the full check also probes runtime availability, and a shape
    decision must not depend on whether a JIT extension happens to be built.
    """

    check = getattr(kernel, "_validate_shape_constraints", None)
    if callable(check):
        try:
            ok, _ = check(in_features=in_features, out_features=out_features)
        except Exception:
            return False
        if not ok:
            return False
    group_check = getattr(kernel, "_validate_group_size_shape", None)
    if group_size is not None and callable(group_check):
        try:
            ok, _ = group_check(
                in_features=in_features,
                out_features=out_features,
                group_size=group_size,
            )
        except Exception:
            return False
        if not ok:
            return False
    return True


def _resolve_module_sym(qcfg, module_name: Optional[str], resolved_cfg=None) -> bool:
    """Resolve one module's symmetry mode from its dynamic rule.

    A real ``sym=False`` override is a legitimate value, so the resolution
    cannot go through ``dynamic_get`` (which also returns ``False`` for an
    excluded module). The rule snapshot distinguishes the two cases.
    """

    if not module_name:
        return bool(qcfg.sym)
    if resolved_cfg is None:
        resolved_cfg = qcfg.resolve_module_config(module_name)
    if resolved_cfg.excluded:
        return bool(qcfg.sym)
    override = resolved_cfg.get("sym", qcfg.sym)
    return bool(qcfg.sym if override is None else override)


class AWQProcessor(RotaryReplayMixin, LoopProcessor):
    """Captures activations and quantizes layers with the AWQ scaling workflow."""

    offloads_finalized_modules = True
    uses_awq_layer_modules = True

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
            activation_capture=True,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.PRIMARY,
    )

    @staticmethod
    def resolve_quant_source_module(named_module: NamedModule) -> nn.Module:
        """Return the dense module view AWQ should use for weight quantization."""

        quant_source = named_module.state.get("quant_source_module")
        if isinstance(quant_source, nn.Module):
            return quant_source
        return named_module.module

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        gptq_model,
        model,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
    ):
        """Initializes AWQ processing, layer tracking, and kernel selection."""

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )

        self.calculate_w_wq_diff = calculate_w_wq_diff
        # AWQ masks every capture itself in `_apply_active_keep_mask_to_feature`,
        # which also recognizes the `[B*S, H]` and MLA single-head layouts. Keep
        # the raw activation here so a routed-expert subset stays
        # distinguishable from a capture that was already filtered: a routed
        # subset can coincidentally have exactly `keep_mask.sum()` rows while
        # still carrying padding (#5360).
        self.preserve_batch_keep_mask = True
        self.avg_losses = []
        self.nsamples = 0
        self._nsamples_total = 0
        self._quant_batch_size = self.calibration.batch_size

        self._layer_states: Dict[int, _AWQLayerState] = {}
        self._layer_states_lock = threading.Lock()
        self._scale_context = threading.local()
        self.gptq_model = gptq_model

        model_kernel = getattr(self.gptq_model, "qlinear_kernel", None)
        self.format = resolve_quant_format(qcfg.format, qcfg.method)
        self.qlinear_kernel = model_kernel or self._select_qlinear_kernel_for_format(self.format)

        self.model = model
        # Whether to apply clipping to the model during quantization. Some models may perform better with this set to False.
        self.apply_clip = True
        # "The loss computation and per-channel mean is optimized into chunked computations."
        # " Adjust this parameter to increase or decrease memory usage for these computations."
        # " Default is 1GB (1024 * 1024 * 1024)."
        self.max_chunk_memory = 1024 * 1024 * 1024

        # Whether to scale using both w/x or just x.
        self.duo_scaling = True

        self._module_forward_kwargs: Dict[str, torch.Tensor] = {}
        self._feature_stats: Dict[str, Dict[str, Any]] = {}
        self._scale_feature_by_module: Dict[str, str] = {}
        self._feature_task_names: Set[str] = set()
        self._awq_feature_kwargs: Dict[str, Dict[str, Any]] = {}
        # Sibling projections (q/k/v, gate/up) are hooked separately but receive the
        # *same* source activation object in the same batch. Cache one host copy per
        # source tensor so the D2H transfer, the host allocation and the later
        # `torch.cat` are paid once per unique input instead of once per module.
        # Entries are keyed by (batch, id(source), source._version) and validated by
        # a weakref so a recycled id can never alias a different tensor.
        self._capture_host_cache: Dict[Tuple[Any, int, int], Tuple[Any, torch.Tensor]] = {}
        # The plan-sampled rows of each host copy, validated the same way: a
        # host copy can be freed mid-batch and its address handed to the next
        # module's copy, so the pointer key alone is not an identity.
        self._capture_sampled_cache: Dict[Any, Tuple[Tuple[Any, ...], torch.Tensor]] = {}
        self._token_row_plans: Dict[Tuple[int, Optional[int]], _TokenRowPlan] = {}
        self._reservoir_locks: Dict[str, threading.Lock] = {}
        self._token_row_owners: Dict[str, _AWQTokenRowOwner] = {}
        self._capture_host_batch: Any = None
        self._rotary_lock = threading.Lock()
        self._rotary_cache: Dict[str, nn.Module] = {}
        self._rotary_source_id: Optional[int] = None
        self._initialize_sample_counts()
        self._module_forward_kwargs.setdefault("attention_mask", None)
        # Preserve fallback preference so AWQ can optionally fall back when no calibration data or activations are available.
        self.fallback = qcfg.fallback
        self._ensure_group_size_divisibility()

    def set_calibration_dataset(self, calibration_dataset):
        """Rejects dataset replacement because AWQ capture is fixed at construction."""

        raise NotImplementedError("AWQProcessor's calibration_dataset cannot be modified")

    def _quant_device_is_npu(self) -> bool:
        """Return whether this processor is quantizing for an Ascend NPU runtime."""

        device = getattr(getattr(self.qcfg, "placement", None), "device", None)
        if isinstance(device, DEVICE):
            return device == DEVICE.NPU
        if isinstance(device, torch.device):
            return device.type == "npu"
        if isinstance(device, str):
            return device.split(":", 1)[0].lower() == "npu"
        return False

    def _select_qlinear_kernel_for_format(self, format_value: FORMAT):
        """Maps the resolved AWQ format to its concrete quantized linear kernel."""

        fmt = FORMAT(format_value) if not isinstance(format_value, FORMAT) else format_value
        if fmt == FORMAT.GEMM:
            if self._quant_device_is_npu():
                return AwqTorchLinear
            return AwqGEMMLinear
        if self._quant_device_is_npu():
            raise ValueError(
                "NPU AWQ quantization requires FORMAT.GEMM so the AwqTorchLinear runtime can run on NPU; "
                f"actual format is `{fmt}`."
            )
        if fmt == FORMAT.GEMV:
            return AwqGEMVLinear
        if fmt == FORMAT.GEMV_FAST:
            return AwqGEMVFastLinear
        if fmt == FORMAT.LLM_AWQ:
            return LLMAwqLinear
        # We do not allow saving to marlin format
        # if fmt == FORMAT.MARLIN:
        #     return AwqMarlinLinear
        raise ValueError(f"METHOD.AWQ does not support this FORMAT: {format_value}")

    def _resolve_qlinear_kernel(
        self,
        module_name: Optional[str] = None,
        *,
        resolved_cfg=None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ):
        """Resolves the AWQ kernel after applying any dynamic format override.

        ``in_features``/``out_features`` are optional because a few callers only
        know the module name. When they are given, the candidate is checked
        against the kernel's own packing contract and a kernel that cannot pack
        the shape falls back to the portable torch kernel of the same checkpoint
        format (issue #4567).
        """

        target_format = self._module_format(module_name, resolved_cfg=resolved_cfg)
        group_size = self._module_group_size(module_name, resolved_cfg=resolved_cfg)
        # RCO can allocate a different width per module. The CUDA GEMM/GEMV
        # kernels unpack 4-bit codes only, so a non-4-bit module must use the
        # portable torch kernel, which packs and runs 2-8 bits.
        if target_format == FORMAT.GEMM:
            if (
                self._module_bits(module_name, resolved_cfg=resolved_cfg) != 4
                or group_size not in AwqGEMMLinear.CONSTRAINTS.group_sizes
            ):
                return AwqTorchLinear
        if target_format == self.format:
            model_kernel = getattr(self.gptq_model, "qlinear_kernel", None)
            if model_kernel is not None:
                return self._portable_kernel_for_shape(
                    model_kernel,
                    module_name,
                    in_features=in_features,
                    out_features=out_features,
                    group_size=group_size,
                    resolved_cfg=resolved_cfg,
                    target_format=target_format,
                )
        # The format-only selection above cannot see the module shape, and a
        # per-channel GEMM module only packs when `out_features` is a multiple
        # of `in_features` (#5391). Apply the same shape fallback here so a GQA
        # `k_proj`/`v_proj`/`down_proj` does not reach `create_quant_module`.
        return self._portable_kernel_for_shape(
            self._select_qlinear_kernel_for_format(target_format),
            module_name,
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
            resolved_cfg=resolved_cfg,
            target_format=target_format,
        )

    def _portable_kernel_for_shape(
        self,
        kernel,
        module_name: Optional[str],
        *,
        in_features: Optional[int],
        out_features: Optional[int],
        group_size: Optional[int] = None,
        resolved_cfg=None,
        target_format: Optional[FORMAT] = None,
    ):
        """Fall back to the format's portable kernel when ``kernel`` rejects the shape.

        A model-wide kernel is selected once, before any module shape is known,
        but the CUDA GEMM/GEMV kernels only pack some output widths
        (``AwqGEMMLinear`` needs ``out_features % 64 == 0``). Without this check
        a shape the format itself supports (FalconMamba/Mamba ``x_proj``
        8192->288) fails inside ``create_quant_module`` after the whole
        calibration has run. ``AwqTorchLinear`` packs the same ``FORMAT.GEMM``
        checkpoint layout for every shape the format admits, and AUTO already
        selects a compatible kernel per layer at load, so the saved checkpoint
        stays loadable.

        Only the portable kernel of ``target_format`` is used as a fallback.
        ``AwqTorchLinear`` writes the GEMM layout only, so a GEMV, GEMV_FAST or
        LLM_AWQ module falls back to that format's own Torch kernel, never to
        ``AwqTorchLinear``: the loader reads every module of a checkpoint in the
        checkpoint's format. When the portable kernel also rejects the shape,
        the original kernel is returned so the real, module-specific error
        still surfaces.
        """

        portable = _AWQ_PORTABLE_KERNEL_BY_FORMAT.get(
            target_format if target_format is not None else self.format,
            AwqTorchLinear,
        )
        if kernel is portable or in_features is None or out_features is None:
            return kernel
        if _kernel_shape_supported(kernel, in_features, out_features, group_size):
            return kernel
        if not _kernel_shape_supported(portable, in_features, out_features, group_size):
            # Neither kernel packs the shape: keep the requested one so the
            # module-specific error still names it.
            return kernel
        log.warning(
            "AWQ: `%s` cannot pack `%s` (%d->%d); using the portable `%s` kernel "
            "for this module instead of failing at pack time.",
            getattr(kernel, "__name__", kernel),
            module_name or "<model-wide>",
            in_features,
            out_features,
            portable.__name__,
        )
        return portable

    def _module_bits(self, module_name: Optional[str], *, resolved_cfg=None) -> int:
        """Resolve the AWQ width this module is staged and packed at.

        AWQ stages affine codes in :meth:`pseudo_quantize_tensor` and packs them
        later in :meth:`pack_module`. ``create_quant_module`` already applies the
        per-module ``dynamic`` override, so both staging and packing must resolve
        the same width here -- reading the global ``qcfg.bits`` for a 3-bit
        module would pack 4-bit codes into a 3-bit container and silently corrupt
        the layer.
        """
        if not module_name:
            return int(self.qcfg.runtime_bits)
        override = resolved_cfg.get("bits", self.qcfg.runtime_bits) if resolved_cfg is not None else (
            self.qcfg.dynamic_get(module_name, "bits", self.qcfg.runtime_bits)
        )
        # `dynamic_get` returns the raw override, which is `False` for an excluded
        # module and may be `None` when a rule only sets another key. Neither is a
        # width, so fall back to the global default instead of coercing to 0.
        if override is False or override is None:
            return int(self.qcfg.runtime_bits)
        return int(override)

    def _module_group_size(self, module_name: Optional[str], *, resolved_cfg=None) -> int:
        """Resolve the group size this module is staged and packed with."""
        if not module_name:
            return int(self.qcfg.group_size)
        override = resolved_cfg.get("group_size", self.qcfg.group_size) if resolved_cfg is not None else (
            self.qcfg.dynamic_get(module_name, "group_size", self.qcfg.group_size)
        )
        if override is False or override is None:
            return int(self.qcfg.group_size)
        return int(override)

    def _module_format(self, module_name: Optional[str], *, resolved_cfg=None) -> FORMAT:
        """Resolve the packing format this module is staged and packed with."""
        if not module_name:
            return resolve_quant_format(self.qcfg.format, self.qcfg.method)
        override = resolved_cfg.get("format", self.qcfg.format) if resolved_cfg is not None else (
            self.qcfg.dynamic_get(module_name, "format", self.qcfg.format)
        )
        if override is False or override is None:
            override = self.qcfg.format
        return resolve_quant_format(override, self.qcfg.method)

    def _module_sym(self, module_name: Optional[str], *, resolved_cfg=None) -> bool:
        """Resolve the symmetric/affine mode this module is staged and packed with.

        The packing layer already receives the per-module ``sym`` from
        ``create_quant_module``; staging and the clip search must use the same
        mode or an affine module is packed with symmetric zeros (and the other
        way around).
        """
        return _resolve_module_sym(self.qcfg, module_name, resolved_cfg)

    def _module_drq(self, module: NamedModule, resolved_cfg=None) -> Optional[DRQConfig]:
        if resolved_cfg is None:
            resolved_cfg = get_resolved_module_config(module)
        if resolved_cfg is None:
            resolver = getattr(self.qcfg, "resolve_module_config", None)
            resolved_cfg = resolver(module.full_name) if resolver is not None else {}
        return _normalize_drq(resolved_cfg.get("drq", getattr(self.qcfg, "drq", None)))

    def _module_osaq(self, module: NamedModule, resolved_cfg=None) -> Optional[OSAQConfig]:
        """Resolve the effective OSAQ configuration for one AWQ module."""
        if resolved_cfg is None:
            resolved_cfg = get_resolved_module_config(module)
        if resolved_cfg is None:
            resolver = getattr(self.qcfg, "resolve_module_config", None)
            resolved_cfg = resolver(module.full_name) if resolver is not None else {}
        return _normalize_osaq(
            resolved_cfg.get("osaq", getattr(self.qcfg, "osaq", None))
        )

    def _fallback_for_module(self, resolved_cfg=None, module_name: Optional[str] = None) -> Optional[Fallback]:
        """Resolve the fallback policy that applies to one module.

        A ``dynamic`` fallback override outranks the processor-level fallback,
        matching GPTQ's module-config resolution. Selection must read this
        merged policy too: resolving it only when ``apply_quant`` already knows
        the module falls back made a per-module threshold unreachable, because
        the coverage and replay-error gates only saw the run-wide object
        (#5820).
        """

        fallback = self.fallback or self.qcfg.fallback
        override = resolved_cfg.get("fallback", None) if resolved_cfg is not None else None
        if override is None and resolved_cfg is None and module_name:
            override = self.qcfg.dynamic_get(module_name, "fallback", None)
        if override is not None:
            fallback = normalize_fallback(override, fallback)
        return fallback

    def _fallback_for_member(
        self, name: str, named_childs: Optional[Dict[str, NamedModule]] = None
    ) -> Optional[Fallback]:
        """Resolve one scaling-group member's fallback from its bound config."""

        named = (named_childs or {}).get(name)
        if named is None:
            return self._fallback_for_module()
        return self._fallback_for_module(
            get_resolved_module_config(named),
            getattr(named, "full_name", None) or name,
        )

    def _group_has_fallback(
        self, layer_names: List[str], named_childs: Optional[Dict[str, NamedModule]] = None
    ) -> bool:
        """Whether any member of a scaling group may fall back."""

        return any(self._fallback_for_member(name, named_childs) is not None for name in layer_names)

    def _fallback_strategy_for_module(self, resolved_cfg=None, module_name: Optional[str] = None) -> FallbackStrategy:
        """Resolve the fallback strategy that applies to one fallback module.

        The strategy is honoured on every plain-quantization path, including
        AWQ's own failure fallbacks; an unset strategy still resolves to RTN.
        """

        return resolve_fallback_strategy(self._fallback_for_module(resolved_cfg, module_name))

    def _full_module_name(self, layer_module: Optional[nn.Module], module: nn.Module) -> Optional[str]:
        """Build a model-level module name from a layer and one of its children."""
        try:
            layer_name = get_op_name(self.model, layer_module) if layer_module is not None else ""
            relative = get_op_name(layer_module, module) if layer_module is not None else ""
        except Exception:
            return None
        if not layer_name:
            return relative or None
        return f"{layer_name}.{relative}" if relative else layer_name

    def _bits_for(self, layer_module: Optional[nn.Module], module: nn.Module) -> int:
        """Resolve the resolved width of one layer child."""
        return self._module_bits(self._full_module_name(layer_module, module))

    def _group_size_for(
        self, layer_module: Optional[nn.Module], module: nn.Module
    ) -> int:
        """Resolve the resolved group size of one layer child."""
        return self._module_group_size(
            self._full_module_name(layer_module, module)
        )

    def _resolve_module_kernel(
        self,
        module_name: Optional[str],
        resolved_cfg=None,
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ):
        """Resolve the packing kernel for one module, falling back to the default."""

        try:
            return self._resolve_qlinear_kernel(
                module_name,
                resolved_cfg=resolved_cfg,
                in_features=in_features,
                out_features=out_features,
            )
        except Exception:
            return self.qlinear_kernel

    def _kernel_group_size_supported(
        self,
        kernel,
        module_name: Optional[str],
        in_features: int,
        out_features: int,
        group_size: int,
        *,
        dtype: Optional[torch.dtype] = None,
        resolved_cfg=None,
    ) -> bool:
        """Ask the resolved kernel whether it can pack this shape at ``group_size``.

        The kernel owns the packing contract. ``AwqGEMMLinear`` requires both
        ``in_features`` and ``out_features`` to be multiples of the group size,
        so checking only the input axis let ``gate_proj``/``up_proj`` with
        ``out_features=448`` reach ``create_quant_module`` and raise there.
        Re-running the kernel's own ``validate`` keeps this retune decision and
        the packing gate in lockstep instead of duplicating a partial predicate.

        ``dtype`` and ``device`` are left to ``create_quant_module`` when they
        are not known yet: this runs from the processor constructor, before the
        final per-module placement is resolved.
        """

        validate = getattr(kernel, "validate", None)
        if not callable(validate):
            return in_features % group_size == 0
        try:
            ok, _ = validate(
                bits=self._module_bits(module_name, resolved_cfg=resolved_cfg),
                group_size=group_size,
                desc_act=self.qcfg.desc_act,
                sym=_resolve_module_sym(self.qcfg, module_name, resolved_cfg),
                in_features=in_features,
                out_features=out_features,
                pack_dtype=self.qcfg.pack_dtype,
                dtype=dtype,
            )
        except Exception:
            return False
        return bool(ok)

    def _largest_supported_group_divisor(
        self,
        module_name: Optional[str],
        in_features: int,
        out_features: int,
        configured_group_size: int,
        *,
        dtype: Optional[torch.dtype] = None,
        resolved_cfg=None,
    ) -> int:
        """Pick the largest group size the kernel can pack this module with.

        Returns ``-1`` (per-channel) when no positive supported group size
        passes the kernel's own packing validation but per-channel does;
        ``BaseQuantLinear`` normalizes ``-1`` to ``in_features``, so every AWQ
        stage sees one full-width group. When even per-channel does not pack
        the shape, the configured size is returned unchanged so the caller does
        not record an override for a module the kernel cannot quantize (for
        example a non-quantized MoE router).
        """

        kernel = self._resolve_module_kernel(
            module_name,
            resolved_cfg=resolved_cfg,
            in_features=in_features,
            out_features=out_features,
        )
        supported = {
            int(size)
            for size in getattr(getattr(kernel, "CONSTRAINTS", None), "group_sizes", ()) or ()
            if isinstance(size, int) and size > 0
        }
        for size in sorted(supported, reverse=True):
            if size <= configured_group_size and self._kernel_group_size_supported(
                kernel,
                module_name,
                in_features,
                out_features,
                size,
                dtype=dtype,
                resolved_cfg=resolved_cfg,
            ):
                return size
        if self._kernel_group_size_supported(
            kernel,
            module_name,
            in_features,
            out_features,
            -1,
            dtype=dtype,
            resolved_cfg=resolved_cfg,
        ):
            return -1
        return configured_group_size

    def _ensure_group_size_divisibility(self) -> None:
        """Retune AWQ modules whose shape the kernel cannot pack as configured.

        AWQ's weight-mean, clip search, pseudo-quantization and packing all
        reshape the weight matrix into fixed-size groups, so a module whose
        ``in_features`` *or* ``out_features`` is not a multiple of the
        configured ``group_size`` cannot be quantized as-is. The failure
        previously surfaced only after the whole calibration pass (or, for the
        output axis, not until ``create_quant_module`` packing). Resolve a
        supported group size up front and record it as a per-module ``dynamic``
        override so staging, packing, saving and reload all resolve the same
        value.
        """

        if self.model is None:
            return
        try:
            modules = find_modules(self.model)
        except Exception:
            return

        lm_head_name = getattr(self.gptq_model, "lm_head", None)
        lm_head_quantized = bool(getattr(self.qcfg, "lm_head", False))
        adjusted: List[Tuple[str, int, int, Dict[str, Any]]] = []
        for name, module in modules.items():
            if not isinstance(module, nn.Linear):
                continue
            if name == lm_head_name and not lm_head_quantized:
                continue
            resolved_cfg = self.qcfg.resolve_module_config(name)
            if resolved_cfg.excluded:
                continue
            in_features = int(getattr(module, "in_features", 0) or 0)
            if in_features <= 0:
                continue
            out_features = int(getattr(module, "out_features", 0) or 0)
            if out_features <= 0:
                continue
            configured = self._module_group_size(name, resolved_cfg=resolved_cfg)
            if configured <= 0:
                continue
            weight = getattr(module, "weight", None)
            dtype = weight.dtype if isinstance(weight, torch.Tensor) else None
            kernel = self._resolve_module_kernel(
                name,
                resolved_cfg=resolved_cfg,
                in_features=in_features,
                out_features=out_features,
            )
            if self._kernel_group_size_supported(
                kernel,
                name,
                in_features,
                out_features,
                configured,
                dtype=dtype,
                resolved_cfg=resolved_cfg,
            ):
                continue
            chosen = self._largest_supported_group_divisor(
                name,
                in_features,
                out_features,
                configured,
                dtype=dtype,
                resolved_cfg=resolved_cfg,
            )
            if chosen == configured:
                continue
            adjusted.append((name, configured, chosen, resolved_cfg.overrides))

        if not adjusted:
            return

        overrides = {}
        for name, _, chosen, resolved_overrides in adjusted:
            payload = dict(resolved_overrides)
            payload["group_size"] = chosen
            overrides[f"+:^{pcre.escape(name)}$"] = payload
        dynamic = dict(self.qcfg.dynamic or {})
        merged = dict(overrides)
        for pattern, value in dynamic.items():
            merged.setdefault(pattern, value)
        self.qcfg.dynamic = merged

        examples = ", ".join(
            f"{name}: {configured}->{chosen}" for name, configured, chosen, _ in adjusted[:4]
        )
        suffix = "" if len(adjusted) <= 4 else f", ... ({len(adjusted)} modules)"
        log.warning(
            "AWQ: group_size is not supported by the packing kernel for %s%s; "
            "using a supported per-module group size so calibration can proceed.",
            examples,
            suffix,
        )

    def _format_for(
        self, layer_module: Optional[nn.Module], module: nn.Module
    ) -> FORMAT:
        """Resolve the resolved packing format of one layer child."""
        return self._module_format(
            self._full_module_name(layer_module, module)
        )

    def _sym_for(
        self, layer_module: Optional[nn.Module], module: nn.Module
    ) -> bool:
        """Resolve the resolved symmetry mode of one layer child."""
        return self._module_sym(
            self._full_module_name(layer_module, module)
        )

    def _get_layer_state(self, layer_index: int) -> _AWQLayerState:
        """Returns the mutable tracking state for a specific transformer layer."""

        with self._layer_states_lock:
            state = self._layer_states.get(layer_index)
            if state is None:
                state = _AWQLayerState()
                self._layer_states[layer_index] = state
        return state

    def continuation_state_dict(self):
        state = super().continuation_state_dict()
        state["awq"] = {
            "avg_losses": self.avg_losses,
            "nsamples": self.nsamples,
            "nsamples_total": self._nsamples_total,
            "quant_batch_size": self._quant_batch_size,
        }
        return state

    def load_continuation_state_dict(self, state):
        super().load_continuation_state_dict(state)
        self.avg_losses = state["awq"]["avg_losses"]
        self.nsamples = state["awq"]["nsamples"]
        self._nsamples_total = state["awq"]["nsamples_total"]
        self._quant_batch_size = state["awq"]["quant_batch_size"]

    def _initialize_sample_counts(self) -> None:
        """Computes sample and token totals from the calibration dataset."""

        total = 0
        dataset = getattr(self, "calibration_dataset", None)
        if dataset is None:
            self._nsamples_total = 0
            self.nsamples = 0
            return

        for row in dataset:
            if not isinstance(row, dict):
                continue
            input_ids = row.get("input_ids")
            if input_ids is None:
                continue
            if isinstance(input_ids, torch.Tensor):
                if input_ids.dim() <= 1:
                    total += 1
                else:
                    total += input_ids.shape[0]
            else:
                try:
                    total += len(input_ids)
                except TypeError:
                    total += 1

        total_tokens = getattr(self, "total_calibration_tokens", 0) or total
        self._nsamples_total = total_tokens
        self.nsamples = total_tokens

    def _feature_aggregation_policy(self, module_name: str) -> Optional[Dict[str, Any]]:
        """Return an optional model-specific activation aggregation policy.

        The selector is a pure function of the model class and the module name,
        but the default implementation rebuilds the model's ``ModulePlan`` on
        every call. ``_record_input_feature`` asks for it once per captured
        module per batch -- 51k times on a 2-layer MoE run, 3.4 s of pure plan
        rebuilding (#5284) -- so the resolved policy is memoized per
        ``(class, module_name)``. The memo keeps a strong reference to the model
        it was resolved for, so a reused processor cannot answer for a
        different model through a recycled ``id``.
        """

        selector = getattr(self.gptq_model, "awq_input_feature_aggregation", None)
        if not callable(selector):
            return None
        memo = getattr(self, "_feature_aggregation_policies", None)
        if memo is None:
            memo = {}
            self._feature_aggregation_policies = memo
        # The selector's own identity is part of the key, so a monkeypatched or
        # otherwise replaced selector is never answered from another one's cache.
        selector_function = getattr(selector, "__func__", selector)
        try:
            key = (type(self.gptq_model), selector_function, module_name)
            hash(key)
        except TypeError:
            key = None
        cached = memo.get(key) if key is not None else None
        if cached is not None and cached[0] is self.gptq_model:
            policy = cached[1]
        else:
            policy = selector(module_name)
            if policy is not None and not isinstance(policy, Mapping):
                raise TypeError(
                    "awq_input_feature_aggregation must return a mapping or None "
                    f"for {module_name!r}, got {type(policy).__name__}."
                )
            policy = None if policy is None else dict(policy)
            if key is not None:
                memo[key] = (self.gptq_model, policy)
        # Callers may keep or mutate the mapping; hand out a fresh copy so the
        # memoized value cannot be changed from outside.
        return None if policy is None else dict(policy)

    def _record_input_feature(
        self,
        module_name: str,
        feature: torch.Tensor,
        *,
        dedupe_batch: bool = False,
    ) -> None:
        """Caches one captured input feature tensor for a named module."""

        batch_index = self.current_batch_index()
        reserved_batch_index = False
        if dedupe_batch and batch_index is not None:
            # Reserve before the potentially large GPU -> CPU transfer. MoE roots
            # can replay the same input once per expert subset; checking after the
            # transfer would discard the duplicate but still copy a full hidden
            # state tensor for every layer.
            with self.lock:
                entry = self.tasks.get(module_name)
                if entry is None:
                    entry = {"inputs": [], "batch_indices": []}
                    self.tasks[module_name] = entry
                seen_batch_indices = entry.setdefault("seen_batch_indices", set())
                if batch_index in seen_batch_indices:
                    return
                seen_batch_indices.add(batch_index)
                reserved_batch_index = True

        policy = self._feature_aggregation_policy(module_name)
        aggregation_mode = (policy or {}).get("mode")
        is_token_rows = aggregation_mode == "token_rows"

        try:
            feature = self._materialize_host_feature(feature)
        except Exception:
            if reserved_batch_index:
                with self.lock:
                    entry = self.tasks.get(module_name)
                    if entry is not None:
                        entry.get("seen_batch_indices", set()).discard(batch_index)
            raise

        if not is_token_rows:
            with self.lock:
                entry = self.tasks.get(module_name)
                if entry is None:
                    entry = {"inputs": [], "batch_indices": []}
                    self.tasks[module_name] = entry
                if dedupe_batch and batch_index is not None and not reserved_batch_index:
                    seen_batch_indices = entry.setdefault("seen_batch_indices", set())
                    if batch_index in seen_batch_indices:
                        return
                    seen_batch_indices.add(batch_index)
                inputs_list = entry.setdefault("inputs", [])
                inputs_list.append(feature)
                entry.setdefault("batch_indices", []).append(batch_index)
            return

        hidden = max(int(feature.shape[-1]), 1)
        length = int(feature.numel() // hidden)
        if length == 0:
            # A zero-row capture contributes no token rows, so it must not book
            # a capture slot.  `_AWQTokenRowOwner.submit` is the only place that
            # keeps `batch_indices` aligned with `batch_row_counts`; appending
            # only an index here shifted every following capture's provenance
            # onto this empty batch (#6264).
            with self.lock:
                self.tasks.setdefault(module_name, {"inputs": [], "batch_indices": []})
            return

        configured_max_tokens = (policy or {}).get("max_tokens")
        plan = self._token_row_plan_for_module(module_name, hidden, configured_max_tokens)

        # Plan match: Dense modules, MoE roots, and experts under ExpertsRoutingOverride
        if (
            plan is not None
            and batch_index is not None
            and 0 <= batch_index < len(plan.lengths)
            and length == plan.lengths[batch_index]
        ):
            quota = plan.quotas[batch_index]
            local_idx = plan.local_indices.get(batch_index)

            share_key = self._capture_share_key(feature)
            sampled_cache = getattr(self, "_capture_sampled_cache", None)
            if sampled_cache is None:
                sampled_cache = {}
                self._capture_sampled_cache = sampled_cache

            # The host pointer in ``share_key`` is only an identity while that
            # host copy lives. A routed expert's host copy dies as soon as the
            # next expert's capture replaces it in the host cache, and the
            # allocator can give the following expert's copy the same address,
            # so a bare key hit replayed another expert's rows. Require the
            # entry to name this live host tensor, as the sibling caches do.
            sampled_key = None
            sampled = None
            if share_key is not None:
                with self.lock:
                    sampled_key, sampled = self._sibling_capture_get(
                        sampled_cache, [feature], extra=(share_key, quota)
                    )

            if sampled is None:
                if quota <= 0 or local_idx is None or len(local_idx) == 0:
                    sampled = feature.new_empty((1, 0, hidden))
                elif quota == length:
                    sampled = feature.reshape(1, length, hidden)
                else:
                    sampled = feature.reshape(-1, hidden).index_select(0, local_idx).unsqueeze(0)
                if sampled_key is not None and sampled is not None:
                    with self.lock:
                        self._sibling_capture_put(
                            sampled_cache, sampled_key, [feature], sampled
                        )

            if quota > 0 and local_idx is not None and len(local_idx) > 0:
                row_indices = (
                    torch.arange(length, dtype=torch.int64)
                    if quota == length
                    else local_idx.to(dtype=torch.int64)
                )
            else:
                row_indices = torch.empty(0, dtype=torch.int64)

            with self.lock:
                entry = self.tasks.get(module_name)
                if entry is None:
                    entry = {"inputs": [], "batch_indices": []}
                    self.tasks[module_name] = entry
            owner = self._token_row_owner_for(module_name, entry)
            # The owner decides append-vs-merge under the module lock, so a
            # plan-matched batch that arrives after the reservoir exists is
            # merged instead of being overwritten by the next capture (#5264).
            owner.submit(
                sampled,
                row_indices=row_indices,
                batch_index=batch_index,
                length=length,
                planned=True,
                configured_max_tokens=configured_max_tokens,
                plan=plan,
                dedupe_batch=dedupe_batch,
                reserved_batch_index=reserved_batch_index,
            )
            return

        # Dynamic / streaming reservoir: routed MoE experts or cache-less runs.
        #
        # A routed expert keeps a different number of rows per batch, so the
        # precomputed plan never matches. Bound the capture with a uniform
        # priority reservoir instead: every captured row gets a deterministic
        # priority and only the ``budget_cap`` lowest priorities survive.
        #
        # Resampling the kept buffer evenly together with each new batch (the
        # previous behaviour) is *not* a reservoir: once the buffer is full, the
        # ``budget_cap`` kept rows -- which stand for every earlier batch --
        # weigh the same as the fresh batch, so each new batch replaces about
        # ``L / (cap + L)`` of the sample and the surviving share decays
        # geometrically. On a 128-document calibration set that put 70-87% of
        # every routed expert's rows in the last quarter of the batches (#5204).
        #
        # Keeping the rows with the lowest uniform priority is the deterministic
        # equivalent of Algorithm R: it is a uniform sample of every row seen, so
        # a batch keeps a share proportional to its length regardless of where it
        # falls in the stream, and the memory stays O(cap).
        with self.lock:
            entry = self.tasks.get(module_name)
            if entry is None:
                entry = {"inputs": [], "batch_indices": []}
                self.tasks[module_name] = entry
        owner = self._token_row_owner_for(module_name, entry)
        owner.submit(
            feature,
            row_indices=torch.arange(length, dtype=torch.int64),
            batch_index=batch_index,
            length=length,
            planned=False,
            configured_max_tokens=configured_max_tokens,
            plan=plan,
            dedupe_batch=dedupe_batch,
            reserved_batch_index=reserved_batch_index,
        )

    def _reservoir_lock_for(self, module_name: str) -> threading.Lock:
        """Return the per-module lock that serializes reservoir mutations."""

        with self.lock:
            reservoir_locks = getattr(self, "_reservoir_locks", None)
            if reservoir_locks is None:
                reservoir_locks = {}
                self._reservoir_locks = reservoir_locks
            module_lock = reservoir_locks.get(module_name)
            if module_lock is None:
                module_lock = threading.Lock()
                reservoir_locks[module_name] = module_lock
            return module_lock

    def _token_row_owner_for(self, module_name: str, entry: Dict[str, Any]) -> _AWQTokenRowOwner:
        """Return the one owner of a module's retained token rows.

        The owner is bound to one task entry.  Tests and a few callers create
        or replace entries directly, so a replaced entry gets a fresh owner
        rather than inheriting another capture history.
        """

        module_lock = self._reservoir_lock_for(module_name)
        with self.lock:
            owners = getattr(self, "_token_row_owners", None)
            if owners is None:
                owners = {}
                self._token_row_owners = owners
            owner = owners.get(module_name)
            if owner is None or owner.entry is not entry:
                owner = _AWQTokenRowOwner(self, module_name, entry, module_lock)
                owners[module_name] = owner
            return owner

    def _enable_reservoir_candidates(
        self,
        entry: Dict[str, Any],
        configured_max_tokens,
        plan,
    ) -> None:
        """Start retaining rows a growing budget may still admit (#5384).

        A routed expert's budget grows with the captures it has seen, so a row
        evicted under a smaller cap can belong in the final sample. Keep those
        rows as candidates and fold them back in when the layer materializes.
        A configured ``max_tokens`` is fixed, so that reservoir is already
        exact and needs no candidates.

        ``plan.max_tokens`` bounds the final per-expert budget: no capture is
        larger than one layer batch and no expert sees more captures than the
        layer has batches. Pruning the pool to that bound therefore never drops
        a row the final sample could contain. Without a plan the budget is
        unbounded and every candidate is kept.
        """

        if configured_max_tokens is not None or "reservoir_candidates" in entry:
            return
        entry["reservoir_candidates"] = []
        candidate_cap = int(plan.max_tokens) if plan is not None else 0
        entry["reservoir_candidate_cap"] = candidate_cap if candidate_cap > 0 else None

    def _remember_reservoir_candidates(
        self,
        entry: Dict[str, Any],
        rows: torch.Tensor,
        priorities: torch.Tensor,
        sources: torch.Tensor,
        row_indices: torch.Tensor,
    ) -> None:
        """Keep rows evicted before the reservoir budget is final (#5384)."""

        candidates = entry.get("reservoir_candidates")
        if candidates is None or int(rows.shape[0]) == 0:
            return
        candidates.append((rows, priorities, sources, row_indices))
        candidate_cap = entry.get("reservoir_candidate_cap")
        if candidate_cap is None:
            return
        cap = int(candidate_cap)
        if sum(int(part[0].shape[0]) for part in candidates) <= 2 * cap:
            return
        # Only the lowest ``cap`` candidates can ever reach the final sample:
        # the final budget never exceeds this bound, so a candidate ranked
        # beyond it already has ``cap`` lower-priority candidates ahead of it.
        priorities = torch.cat([part[1] for part in candidates])
        sources = torch.cat([part[2] for part in candidates])
        row_indices = torch.cat([part[3] for part in candidates])
        keep = torch.topk(priorities, cap, largest=False).indices
        rows = _awq_gather_rows([part[0] for part in candidates], keep)
        candidates.clear()
        candidates.append(
            (
                rows,
                priorities.index_select(0, keep),
                sources.index_select(0, keep),
                row_indices.index_select(0, keep),
            )
        )

    def _reservoir_budget_cap(self, configured_max_tokens, plan, entry=None) -> int:
        """Resolve the routed-expert reservoir size for one capture.

        A configured ``max_tokens`` wins. Otherwise a routed expert sizes its
        reservoir from its own captures -- the largest capture, raised to one
        row per capture, exactly the pre-#5175 per-expert budget -- instead of
        the layer-wide plan budget. A layer-wide cap for every expert made the
        clip search (and the replay forward) run on ~5x the rows on OLMoE
        (#5284), while the reservoir still samples the same stream uniformly.
        The budget only grows (a larger capture, or more captures), and a
        growing buffer keeps every row it already held.
        """

        if configured_max_tokens is not None:
            budget_cap = self._cap_token_rows(int(configured_max_tokens))
        else:
            budget_cap = 0
            if entry is not None:
                budget_cap = self._token_row_budget_for_counts(
                    entry.get("batch_row_counts") or []
                )
                budget_cap = self._cap_token_rows(int(budget_cap))
            if budget_cap <= 0:
                budget_cap = self._cap_token_rows(plan.budget if plan is not None else 906)
        return budget_cap if budget_cap > 0 else 906

    @staticmethod
    def _reservoir_priority_key(source_index: int, batch_index: Optional[int]) -> int:
        """Return the deterministic priority seed for one capture.

        The calibration batch index is the only capture identifier that does
        not depend on arrival order: data-parallel capture replays batches on
        replicas and the hooks fire in whatever order they finish (#5432). Fall
        back to the capture slot when no batch index is known, which is what
        cache-less runs used before the seed was tied to the batch.
        """

        if batch_index is None:
            return int(source_index)
        return int(batch_index)

    @staticmethod
    def _reservoir_priorities(seed_key: int, count: int) -> torch.Tensor:
        """Return one deterministic uniform priority per captured row.

        A per-batch seed keeps the priorities independent and identically
        uniform across batches, which is what makes the lowest-priority
        survivors a uniform sample of the whole stream. The seed is derived from
        the calibration batch index (see ``_reservoir_priority_key``), so the
        same calibration batches always keep the same rows regardless of the
        order their captures arrive in.
        """

        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            (0x9E3779B97F4A7C15 * (int(seed_key) + 1) + 0x165667B19E3779F9)
            & 0x7FFFFFFFFFFFFFFF
        )
        return torch.rand(count, generator=generator, dtype=torch.float64)

    def _merge_reservoir_rows(
        self,
        entry: Dict[str, Any],
        rows: torch.Tensor,
        priorities: torch.Tensor,
        *,
        source_index: int,
        budget_cap: int,
        row_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Merge one capture into the module's priority reservoir.

        The buffer holds exactly ``budget_cap`` slots and is deliberately not
        kept in capture order: every surviving row carries its
        ``(source_index, row)`` provenance, which ``_layer_input_features``
        materializes once per layer. A capture therefore copies only the new
        rows that displace kept rows instead of concatenating, re-sorting and
        re-listing the whole buffer under the processor-wide lock (#5233).

        ``row_indices`` names each row's index inside its calibration batch.
        The dynamic path captures every row of the batch, so it defaults to
        ``arange(count)``; the token-row plan path keeps only the sampled
        ``local_indices`` and must pass them so replay kwargs stay aligned.

        The budget only grows, but two captures of one module can compute
        their caps under the processor lock and then merge under the module
        lock in the opposite order. A merge with an older, smaller cap must
        therefore never resize the buffer down: that would keep only the
        ``budget_cap`` lowest priorities of the rows already merged and drop
        the rest for good. Raising the cap to the buffer's high-water mark
        keeps a stale merge from evicting rows a larger capture already
        merged (#5333).

        A row the drop set evicts is not necessarily lost: a later capture can
        raise the budget, and the row may belong in the final sample. Such rows
        go to ``reservoir_candidates`` while the budget can still grow, and
        ``_materialize_reservoir_provenance`` keeps the final budget's lowest
        priorities over the whole stream (#5384).
        """

        buffer = entry.get("reservoir_buffer")
        if buffer is not None:
            budget_cap = max(int(budget_cap), int(buffer.shape[0]))
            entry["max_tokens"] = budget_cap
        if (
            buffer is None
            or buffer.shape[0] != budget_cap
            or buffer.shape[1] != rows.shape[1]
        ):
            # The per-expert budget only grows (a larger capture, or more
            # captures), so a resize must keep every row the reservoir already
            # held; rebuilding from ``inputs`` cannot, because the provenance
            # list is materialized only at replay (#5284).
            previous_buffer = None
            previous_used = 0
            previous_priorities = None
            previous_sources = None
            previous_rows = None
            if buffer is not None and buffer.shape[1] == rows.shape[1]:
                previous_used = int(entry.get("reservoir_used", 0))
                if previous_used > 0:
                    previous_buffer = buffer
                    previous_priorities = entry["reservoir_priorities"]
                    previous_sources = entry["reservoir_sources"]
                    previous_rows = entry["reservoir_rows"]
            buffer = rows.new_empty((budget_cap, rows.shape[1]))
            priority_buffer = torch.empty((budget_cap,), dtype=torch.float64)
            source_buffer = torch.empty((budget_cap,), dtype=torch.int64)
            row_buffer = torch.empty((budget_cap,), dtype=torch.int64)
            entry["reservoir_buffer"] = buffer
            entry["reservoir_priorities"] = priority_buffer
            entry["reservoir_sources"] = source_buffer
            entry["reservoir_rows"] = row_buffer
            entry["reservoir_used"] = 0
            if previous_buffer is not None and previous_used > 0:
                if previous_used > budget_cap:
                    order = torch.topk(
                        previous_priorities[:previous_used],
                        budget_cap,
                        largest=False,
                    ).indices
                    order, _ = torch.sort(order, stable=True)
                    carried_used = int(order.numel())
                    torch.index_select(
                        previous_buffer, 0, order,
                        out=buffer[:carried_used],
                    )
                    torch.index_select(
                        previous_priorities[:previous_used], 0, order,
                        out=priority_buffer[:carried_used],
                    )
                    torch.index_select(
                        previous_sources[:previous_used], 0, order,
                        out=source_buffer[:carried_used],
                    )
                    torch.index_select(
                        previous_rows[:previous_used], 0, order,
                        out=row_buffer[:carried_used],
                    )
                else:
                    carried_used = previous_used
                    buffer[:carried_used] = previous_buffer[:carried_used]
                    priority_buffer[:carried_used] = previous_priorities[:carried_used]
                    source_buffer[:carried_used] = previous_sources[:carried_used]
                    row_buffer[:carried_used] = previous_rows[:carried_used]
                entry["reservoir_used"] = carried_used
            else:
                # A module can capture a plan-matched batch first and fall out
                # of the plan later (for example a row shorter than the planned
                # length). Keep those rows instead of starting from empty.
                self._seed_reservoir_from_captures(entry, budget_cap)

        priority_buffer = entry["reservoir_priorities"]
        source_buffer = entry["reservoir_sources"]
        row_buffer = entry["reservoir_rows"]
        used = int(entry.get("reservoir_used", 0))
        count = int(rows.shape[0])
        if row_indices is None:
            row_indices = torch.arange(count, dtype=torch.int64)
        elif int(row_indices.numel()) != count:
            raise ValueError(
                "reservoir row indices must match the captured rows: "
                f"{int(row_indices.numel())} != {count}"
            )

        if used + count <= budget_cap:
            buffer[used:used + count] = rows
            priority_buffer[used:used + count] = priorities
            source_buffer[used:used + count] = source_index
            row_buffer[used:used + count] = row_indices
            used += count
        else:
            # A full reservoir usually rejects the whole capture: a routed
            # expert sees one batch per expert per layer, so most merges offer
            # rows that all lose to the kept ones. Comparing the capture's best
            # priority with the worst kept priority is O(cap) on host floats and
            # skips the drop-set search below (#5284). The condition is strict
            # so ties keep the slow path and the kept set is unchanged for
            # every capture this short-circuits.
            if used >= budget_cap and count and bool(
                (priorities > priority_buffer[:used].max()).all()
            ):
                self._remember_reservoir_candidates(
                    entry,
                    rows,
                    priorities,
                    torch.full((count,), int(source_index), dtype=torch.int64),
                    row_indices,
                )
                entry["reservoir_used"] = used
                entry["inputs"] = [buffer[:used].unsqueeze(0)]
                entry.pop("provenance", None)
                return
            # The kept set is the ``budget_cap`` lowest priorities of old + new,
            # so ``overflow`` rows are dropped and only the ``overflow`` largest
            # old rows can be among them (any other old row already has
            # ``overflow`` old rows at or above it). Selecting the drop set from
            # those plus the capture moves only the rows that survive, instead
            # of writing every surviving row of the capture into a slot
            # (#5284).
            overflow = used + count - budget_cap
            old_probe = min(overflow, used)
            old_largest = (
                torch.topk(priority_buffer[:used], old_probe, largest=True)
                if old_probe
                else None
            )
            union_values = (
                torch.cat([old_largest.values, priorities]) if old_probe else priorities
            )
            drop = torch.topk(union_values, overflow, largest=True).indices
            new_drop = drop[drop >= old_probe] - old_probe
            old_drop = drop[drop < old_probe]
            keep_new = torch.ones((count,), dtype=torch.bool)
            keep_new[new_drop] = False
            kept_new = keep_new.nonzero(as_tuple=False).flatten()
            slots = torch.cat(
                [
                    old_largest.indices[old_drop] if old_probe else kept_new.new_empty(0),
                    torch.arange(used, budget_cap),
                ]
            )
            # A row evicted here can belong in the final sample once a later
            # capture raises the budget, so keep it until materialization
            # (#5384). Copy the kept-out rows before the survivors overwrite
            # their slots.
            if int(new_drop.numel()):
                self._remember_reservoir_candidates(
                    entry,
                    rows.index_select(0, new_drop),
                    priorities.index_select(0, new_drop),
                    torch.full(
                        (int(new_drop.numel()),), int(source_index), dtype=torch.int64
                    ),
                    row_indices.index_select(0, new_drop),
                )
            if old_probe and int(old_drop.numel()):
                evicted = old_largest.indices.index_select(0, old_drop)
                self._remember_reservoir_candidates(
                    entry,
                    buffer.index_select(0, evicted),
                    priority_buffer.index_select(0, evicted),
                    source_buffer.index_select(0, evicted),
                    row_buffer.index_select(0, evicted),
                )
            buffer[slots] = rows.index_select(0, kept_new)
            priority_buffer[slots] = priorities.index_select(0, kept_new)
            source_buffer[slots] = source_index
            row_buffer[slots] = row_indices.index_select(0, kept_new)
            used = budget_cap

        entry["reservoir_used"] = used
        # ``inputs`` stays a cheap view of the live buffer so capture-time
        # coverage checks see the rows; provenance is materialized at replay.
        entry["inputs"] = [buffer[:used].unsqueeze(0)]
        entry.pop("provenance", None)

    def _seed_reservoir_from_captures(self, entry: Dict[str, Any], budget_cap: int) -> None:
        """Fold rows captured before the module switched to the reservoir.

        Dense modules and MoE roots use the precomputed token-row plan; a batch
        that does not match it falls through to the reservoir. Seeding keeps
        the plan rows instead of silently dropping the earlier batches.
        """

        inputs = entry.get("inputs") or []
        provenance = entry.get("provenance") or []
        if not inputs or not provenance:
            return
        row_parts = [t.reshape(-1, t.shape[-1]) for t in inputs]
        total_rows = sum(int(part.shape[0]) for part in row_parts)
        if total_rows != len(provenance):
            # Unaligned capture state cannot be relabelled safely; drop it.
            entry["inputs"] = []
            entry.pop("provenance", None)
            return

        counts = entry.get("batch_row_counts") or []
        keys = entry.get("priority_keys") or []
        priorities = torch.empty((total_rows,), dtype=torch.float64)
        per_source: Dict[int, torch.Tensor] = {}
        for index, (source, row) in enumerate(provenance):
            source = int(source)
            row = int(row)
            if source not in per_source:
                count = int(counts[source]) if source < len(counts) else row + 1
                # Use the seed this capture recorded at merge time; the slot is
                # only a fallback for entries written before it was tracked.
                seed_key = int(keys[source]) if source < len(keys) else source
                per_source[source] = self._reservoir_priorities(seed_key, max(count, row + 1))
            priorities[index] = per_source[source][row]

        if total_rows > budget_cap:
            keep = torch.topk(priorities, budget_cap, largest=False).indices
            dropped = torch.ones((total_rows,), dtype=torch.bool)
            dropped[keep] = False
            dropped = dropped.nonzero(as_tuple=False).flatten()
            dropped_rows = _awq_gather_rows(row_parts, dropped)
            self._remember_reservoir_candidates(
                entry,
                dropped_rows,
                priorities.index_select(0, dropped),
                torch.tensor(
                    [int(provenance[int(index)][0]) for index in dropped.tolist()],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [int(provenance[int(index)][1]) for index in dropped.tolist()],
                    dtype=torch.int64,
                ),
            )
            del dropped_rows
            selected = _awq_gather_rows(row_parts, keep)
            used = int(selected.shape[0])
            entry["reservoir_buffer"][:used] = selected
            del selected
            priorities = priorities[keep]
            provenance = [provenance[int(index)] for index in keep.tolist()]
        else:
            used = total_rows
            buffer = entry["reservoir_buffer"]
            offset = 0
            for part in row_parts:
                count = int(part.shape[0])
                if count > 0:
                    buffer[offset:offset + count] = part
                offset += count
        entry["reservoir_priorities"][:used] = priorities
        entry["reservoir_sources"][:used] = torch.tensor(
            [int(source) for source, _row in provenance], dtype=torch.int64
        )
        entry["reservoir_rows"][:used] = torch.tensor(
            [int(row) for _source, row in provenance], dtype=torch.int64
        )
        entry["reservoir_used"] = used

    def _materialize_reservoir_provenance(self, entry: Dict[str, Any]) -> None:
        """Expose the reservoir's rows and provenance in the replay layout."""

        buffer = entry.get("reservoir_buffer")
        if buffer is None:
            return
        used = int(entry.get("reservoir_used", 0))
        candidates = entry.pop("reservoir_candidates", None)
        if candidates:
            # The budget grew while capturing, so rows evicted under a smaller
            # cap may belong in the final sample. The budget is final now:
            # keep its lowest priorities over the whole capture stream (#5384).
            budget_cap = int(buffer.shape[0])
            priorities = torch.cat(
                [entry["reservoir_priorities"][:used]] + [part[1] for part in candidates]
            )
            sources = torch.cat(
                [entry["reservoir_sources"][:used]] + [part[2] for part in candidates]
            )
            row_indices = torch.cat(
                [entry["reservoir_rows"][:used]] + [part[3] for part in candidates]
            )
            keep = torch.topk(
                priorities, min(budget_cap, int(priorities.numel())), largest=False
            ).indices
            old_used = used
            used = int(keep.numel())
            rows = _awq_gather_rows(
                [buffer[:old_used]] + [part[0] for part in candidates], keep
            )
            buffer[:used] = rows
            del rows
            entry["reservoir_priorities"][:used] = priorities.index_select(0, keep)
            entry["reservoir_sources"][:used] = sources.index_select(0, keep)
            entry["reservoir_rows"][:used] = row_indices.index_select(0, keep)
            entry["reservoir_used"] = used
        entry["inputs"] = [buffer[:used].unsqueeze(0)]
        entry["provenance"] = list(
            zip(
                entry["reservoir_sources"][:used].tolist(),
                entry["reservoir_rows"][:used].tolist(),
            )
        )
        for key in (
            "reservoir_buffer",
            "reservoir_priorities",
            "reservoir_sources",
            "reservoir_rows",
            "reservoir_used",
            "reservoir_worst_priority",
            "reservoir_candidate_cap",
        ):
            entry.pop(key, None)
        # The entry now holds the replay layout, not live reservoir slots.  A
        # later capture must reopen a reservoir instead of appending to this
        # packed view, and finalization can publish it without re-packing.
        entry["reservoir_materialized"] = True

    def _capture_share_key(self, feature: torch.Tensor) -> Optional[Tuple[Any, ...]]:
        """Identity of one captured source tensor, or ``None`` when it cannot be shared.

        A masked capture is shared too: the cached host copy is the masked
        result, and the key carries the identity of the active keep-mask, which
        the looper binds once per calibration batch. Before
        ``SinkTokenPolicy.exclude`` only padded batches had a
        mask; with it every batch does, and refusing to share would copy each
        q/k/v and gate/up activation once per sibling. Calibration runs under
        ``inference_mode``, so the captured tensor
        is usually an inference tensor and ``_version`` raises. Keying on the
        version alone therefore disabled sharing for every real calibration
        capture. Use the storage pointer plus shape/stride/dtype instead; the
        cached weakref still proves the hit is the same object, so a recycled
        pointer cannot alias a different tensor. A real version counter is kept
        when one exists so an in-place mutation still invalidates the host copy.
        """

        keep_mask = getattr(getattr(self, "_mask_tls", None), "value", None)
        if not torch.is_tensor(feature):
            return None
        try:
            data_ptr = feature.data_ptr()
        except Exception:
            return None
        try:
            version = int(feature._version)
        except Exception:
            # Inference tensors have no version counter and cannot be modified
            # in place outside inference mode.
            version = None
        return (
            self.current_batch_index(),
            data_ptr,
            tuple(feature.shape),
            tuple(feature.stride()),
            feature.dtype,
            version,
            None if keep_mask is None else id(keep_mask),
        )

    def _materialize_host_feature(self, feature: torch.Tensor) -> torch.Tensor:
        """Return the host copy of one captured input, reusing a sibling's copy.

        ``q_proj``/``k_proj``/``v_proj`` and ``gate_proj``/``up_proj`` are hooked
        separately but read the same activation object, so the D2H transfer and the
        host allocation are identical for every sibling. Copy once per unique
        source tensor instead of once per module.
        """

        batch_index = self.current_batch_index()
        if self._capture_host_batch != batch_index:
            # A capture cache only ever describes one calibration batch.
            with self.lock:
                self._capture_host_cache.clear()
                if hasattr(self, "_capture_sampled_cache"):
                    self._capture_sampled_cache.clear()
                self._capture_host_batch = batch_index

        key = self._capture_share_key(feature)
        if key is not None:
            cached = self._capture_host_cache.get(key)
            if cached is not None and cached[0]() is feature:
                return cached[1]

        source = feature
        host = self._apply_active_keep_mask_to_feature(
            self._drop_padding_only_rows(feature)
        )
        # Preserve a leading sample axis for flattened [seq, hidden] captures so later
        # concatenation produces [samples, seq, hidden] instead of collapsing into one giant sequence.
        if host.dim() <= 2:
            host = host.unsqueeze(0)
        if host.device.type != "cpu":
            host = host.detach().cpu()
        else:
            keep_mask = getattr(getattr(self, "_mask_tls", None), "value", None)
            if torch.is_tensor(keep_mask) and host.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
                # The all-kept fast path returns a view; an AWQ capture stored
                # in tasks must own its storage instead of pinning a live
                # activation.  GPU captures already copy at ``.cpu()``.
                host = host.detach().clone()
            else:
                host = host.detach()

        if key is not None:
            with self.lock:
                self._capture_host_cache[key] = (weakref.ref(feature), host)
        return host

    def _drop_padding_only_rows(self, feature: torch.Tensor) -> torch.Tensor:
        """Drop zeroed calibration-padding rows from a routed-expert capture (#5337).

        The MoE-root hook zeroes padding positions before routing (#4035), so a
        natively routed expert receives them as all-zero rows. Their count is
        unrelated to the keep mask, which is why the mask cannot filter them,
        and they used to count toward the expert's sample. Only drop when the
        batch actually has padding: an all-zero row can be a real activation.
        """

        if not torch.is_tensor(feature) or feature.dim() != 2:
            return feature

        tls = getattr(self, "_mask_tls", None)
        keep_mask = getattr(tls, "value", None)
        if not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return feature
        # A `[B * S, H]` capture is filtered by the mask itself in
        # `_apply_active_keep_mask_to_feature`. Anything else is a routed subset
        # (pads routed to this expert, real rows elsewhere), whose row count is
        # unrelated to the mask: it can even equal `keep_mask.sum()` while still
        # containing padding, so the count is only used to recognize the full
        # grid (#5360). A real activation can be all-zero, so the zero check
        # alone cannot decide either.
        if int(feature.shape[0]) == int(keep_mask.numel()):
            return feature

        padding_present = getattr(tls, "mask_has_padding", None)
        if padding_present is None:
            padding_present = not bool(keep_mask.all())
        if not padding_present:
            return feature

        # ``torch.any`` reduces directly on the rows instead of first
        # materializing a full ``feature != 0`` boolean plane.
        keep_rows = torch.any(feature, dim=-1)
        if bool(keep_rows.all()):
            return feature
        return feature[keep_rows].contiguous()

    def _apply_active_keep_mask_to_feature(self, feature: torch.Tensor) -> torch.Tensor:
        """Remove padded rows from an activation captured by the current worker.

        Regular module hooks normally receive ``[B, S, H]`` inputs, while the
        all-expert calibration path flattens the same input to ``[B * S, H]``.
        Handle both layouts so root and expert statistics exclude the same
        padding rows. Inputs that cannot be matched unambiguously to the active
        mask retain their existing behavior.
        """

        tls = getattr(self, "_mask_tls", None)
        keep_mask = getattr(tls, "value", None)
        if not torch.is_tensor(feature) or not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return feature

        feature = align_single_head_capture(feature, keep_mask)
        all_kept = getattr(tls, "all_kept", None)
        if all_kept is None:
            all_kept = bool(keep_mask.all())
        keep_mask = keep_mask.to(device=feature.device, dtype=torch.bool)
        if feature.dim() >= 3 and tuple(feature.shape[:2]) == tuple(keep_mask.shape):
            flattened = feature.reshape(-1, *feature.shape[2:])
            if all_kept:
                return flattened
            return flattened[keep_mask.reshape(-1)].contiguous()

        if feature.dim() == 2 and feature.shape[0] == keep_mask.numel():
            if all_kept:
                return feature
            return feature[keep_mask.reshape(-1)].contiguous()

        return feature

    def record_moe_root_input_feature(self, module_name: str, feature: torch.Tensor) -> None:
        """Capture one pointwise MoE-root input per calibration batch when requested.

        MoE layers are normally hooked only at expert projections.  Model-specific
        AWQ scale groups may instead need the shared pre-router input.  The policy
        gate keeps this opt-in so sequence-sensitive models retain their existing
        replay contract.
        """

        if getattr(self, "coverage_only", False):
            return

        policy = self._feature_aggregation_policy(module_name)
        if not policy or not policy.get("capture_root", False):
            return
        # Capture only while at least one routed projection under this root has
        # an active AWQ task. Replay-only passes after task cleanup must not
        # repopulate the root cache.
        task_prefix = f"{module_name}."
        with self.lock:
            if not any(name.startswith(task_prefix) for name in self.tasks):
                return
        self._record_input_feature(module_name, feature, dedupe_batch=True)

    def register_moe_root_capture_hook(
        self,
        moe_block: Module,
        moe_block_name: str,
        handles: List[Any],
    ) -> bool:
        """Register AWQ's shared MoE-root capture before the block executes.

        AWQ is the only lifecycle that consumes this shared pointwise feature.
        Keep the activation-capture and model-policy gates here, alongside the
        recorder they protect, so the generic subset executor remains unaware
        of AWQ-specific state and math.
        """

        if not self.forward.activation_capture:
            return False

        def zero_padded_rows(_module, args, kwargs):
            # Mirror the GPTQ MoE padding contract (#4035): zero the padded
            # positions of the block input so a natively routed expert receives
            # them as all-zero rows, which `_drop_padding_only_rows` then
            # removes from its capture (#5337). Hash routers select by input
            # id, so zeroing does not change their routing. A BOS sink is a
            # real token and is kept: only the padding mask is applied.
            keep_mask = active_padding_mask(self)
            if not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
                return None

            tls = getattr(self, "_mask_tls", None)
            padding_present = getattr(tls, "mask_has_padding", None)
            if padding_present is None:
                padding_present = not bool(keep_mask.all())
            if not padding_present:
                return None

            hidden_states = kwargs.get("hidden_states") if kwargs else None
            from_kwargs = hidden_states is not None
            if hidden_states is None:
                if not args or not torch.is_tensor(args[0]):
                    return None
                hidden_states = args[0]
            if hidden_states.dim() != 3 or tuple(hidden_states.shape[:2]) != tuple(keep_mask.shape):
                return None

            row_mask = keep_mask.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            ).unsqueeze(-1)
            masked = hidden_states * row_mask
            if from_kwargs:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = masked
                return args, kwargs
            return (masked,) + tuple(args[1:]), kwargs

        root_policy = self._feature_aggregation_policy(moe_block_name)
        capture_root = bool(root_policy and root_policy.get("capture_root", False))
        if capture_root:

            def capture_moe_root_input(_module, inputs):
                if inputs:
                    self.record_moe_root_input_feature(moe_block_name, inputs[0])

            handles.append(moe_block.register_forward_pre_hook(capture_moe_root_input))

        # Registered after the capture hook so `handles[0]` stays the capture;
        # the capture sees the padded input and drops those rows itself.
        handles.append(
            moe_block.register_forward_pre_hook(zero_padded_rows, with_kwargs=True)
        )
        return capture_root

    @staticmethod
    def _can_concat_batch_tensors(tensors: List[torch.Tensor]) -> bool:
        """Return whether cached tensors share the same non-batch shape."""

        if not tensors:
            return False

        first = tensors[0]
        return all(
            tensor.dim() == first.dim() and tensor.shape[1:] == first.shape[1:]
            for tensor in tensors
        )

    def _position_limit(self) -> Optional[int]:
        """Return the declared sequence limit of the model being quantized."""

        cached = getattr(self, "_cached_position_limit", _POSITION_LIMIT_UNRESOLVED)
        if cached is not _POSITION_LIMIT_UNRESOLVED:
            return cached
        limit = None
        for source in (
            getattr(self.gptq_model, "model", None),
            getattr(self, "model", None),
        ):
            limit = resolve_position_limit(getattr(source, "config", None))
            if limit is not None:
                break
        self._cached_position_limit = limit
        return limit

    def _cap_token_rows(self, budget: int) -> int:
        """Clamp a token-row budget to the model's declared sequence limit."""

        limit = self._position_limit()
        if limit is None or budget <= 0:
            return budget
        return min(int(budget), int(limit))

    def _extract_cache_batch_lengths(self) -> Optional[List[int]]:
        """Return the unpadded token count for each batch in inputs_cache."""
        cache = getattr(self, "inputs_cache", None)
        if cache is None:
            return None
        layer_inputs = getattr(cache, "layer_inputs", None)
        if not layer_inputs:
            return None
        # ``_record_input_feature`` asks for this once per captured module per
        # batch, so recomputing the full batch scan each time is quadratic in
        # the calibration batch count. The layer's input list is replaced as a
        # whole when the looper advances, so memoize on its identity and keep a
        # strong reference to rule out ``id`` reuse.
        memo = getattr(self, "_token_row_lengths_cache", None)
        if memo is None:
            memo = {}
            self._token_row_lengths_cache = memo
        memo_key = id(layer_inputs)
        cached = memo.get(memo_key)
        if cached is not None and cached[0] is layer_inputs:
            return cached[1]
        masks = getattr(cache, "attention_masks", None) or []
        exclude_sinks = bool(
            getattr(getattr(self, "calibration", None), "has_attn_sink_exclusion", False)
        )
        lengths = []
        for b, batch_inputs in enumerate(layer_inputs):
            mask = masks[b] if b < len(masks) else None
            sink_positions = self.attn_sink_positions_for_batch(b)
            if torch.is_tensor(mask):
                form = self._captured_mask_form(mask)
                m = mask.detach().to(device="cpu")
                if m.dim() == 4:
                    m = m[:, 0]
                if m.dim() == 3 and m.shape[-1] == m.shape[-2] and m.shape[0] > 0:
                    if m.dtype == torch.bool:
                        allowed_grid = m if form == self._MASK_FORM_BOOL_KEEP else ~m
                    elif form == self._MASK_FORM_POSITIVE_KEEP:
                        allowed_grid = m > 0
                    else:
                        allowed_grid = m >= 0
                    keep = allowed_grid.diagonal(dim1=-2, dim2=-1)
                else:
                    try:
                        keep = normalize_seq_mask(m)
                    except ValueError:
                        keep = None
                if keep is not None:
                    if exclude_sinks:
                        keep = exclude_attn_sinks(keep, sink_positions)
                    lengths.append(int(keep.sum().item()))
                    continue
            if batch_inputs:
                t = batch_inputs[0] if isinstance(batch_inputs, (list, tuple)) else batch_inputs
                h = max(int(t.shape[-1]), 1)
                raw_len = int(t.numel() // h)
                if exclude_sinks and torch.is_tensor(sink_positions):
                    # ``sink_positions`` is the ``[B, S]`` BOS mask, not a list
                    # of positions: subtracting ``numel()`` drops the whole
                    # batch and zeroes every planned length (#5275). The masked
                    # branch above already subtracts the excluded positions.
                    raw_len = max(0, raw_len - int(sink_positions.sum().item()))
                lengths.append(raw_len)
            else:
                lengths.append(0)
        with self.lock:
            memo.clear()
            memo[memo_key] = (layer_inputs, lengths)
        return lengths

    def _token_row_plan_for_module(
        self,
        module_name: str,
        hidden: int,
        configured_max_tokens: Optional[int] = None,
    ) -> Optional[_TokenRowPlan]:
        """Compute or retrieve a cached token-row sampling plan for the current layer."""
        cache = getattr(self, "inputs_cache", None)
        if cache is None:
            return None
        lengths = self._extract_cache_batch_lengths()
        if not lengths:
            return None

        cache_plans = getattr(self, "_token_row_plans", None)
        if cache_plans is None:
            cache_plans = {}
            self._token_row_plans = cache_plans

        cache_key = (id(cache), configured_max_tokens)
        with self.lock:
            plan = cache_plans.get(cache_key)
            if plan is not None:
                return plan

        raw_tokens = sum(lengths)
        largest_batch = max(lengths)
        contributing_batches = len([l for l in lengths if l > 0])
        budget = min(raw_tokens, max(largest_batch, contributing_batches))
        max_tokens = (
            self._cap_token_rows(int(configured_max_tokens))
            if configured_max_tokens is not None
            else self._cap_token_rows(budget)
        )
        quotas, local_indices = self._compute_token_row_quotas(lengths, max_tokens)
        plan = _TokenRowPlan(
            lengths=lengths,
            budget=budget,
            max_tokens=max_tokens,
            quotas=quotas,
            local_indices=local_indices,
        )
        with self.lock:
            cache_plans[cache_key] = plan
        return plan

    @staticmethod
    def _token_row_budget_for_counts(row_counts: List[int]) -> int:
        """Derive token-row budget directly from a list of batch row counts."""
        valid_counts = [int(c) for c in row_counts if int(c) > 0]
        if not valid_counts:
            return 0
        raw_tokens = sum(valid_counts)
        largest_batch = max(valid_counts)
        contributing_batches = len(valid_counts)
        return min(raw_tokens, max(largest_batch, contributing_batches))

    @staticmethod
    def _token_row_budget(tensors: List[torch.Tensor]) -> int:
        """Derive a pointwise sample budget from observed calibration batches.

        Use one largest-batch equivalent, raised to the number of non-empty
        batches so every contributing batch can retain at least one row. This
        adapts to actual batch size, sequence lengths, and expert occupancy
        while limiting any increase beyond the largest observed activation
        batch to the minimum needed for one-row-per-batch coverage.

        Callers that own the model must still bound the result to its declared
        sequence limit (``AWQProcessor._cap_token_rows``): packed rows are
        replayed as one sequence, so a ``batch_size > 1`` batch, or a corpus
        with more batches than the limit, can otherwise ask a module to attend
        over more positions than the model declares (#5085).
        """

        row_counts = []
        for tensor in tensors:
            if tensor.dim() < 2:
                continue
            hidden = int(tensor.shape[-1])
            if hidden <= 0:
                continue
            rows = int(tensor.numel() // hidden)
            if rows > 0:
                row_counts.append(rows)

        return AWQProcessor._token_row_budget_for_counts(row_counts)

    #: One in this many quotas keeps the batch's first position.
    #:
    #: Both extremes are bad. Keeping every quota at row 0 collapsed the sample
    #: onto the BOS/attention-sink activation, identical for every document
    #: (#5265: Llama-3.2-1B PPL 21.8 -> 91.7). Keeping none removes the sink
    #: rows entirely, and the scale search then never sees the outlier channels
    #: those positions carry (#5310: Qwen2.5-0.5B PPL 28.0, worse than RTN's
    #: 24.8). A 1/8 share is close to the sink share of the ``batch_size=4``
    #: sample that #4176 accepted. Multi-row quotas follow the same share
    #: (#6155: keeping row 0 in every multi-row batch made 28% of a default
    #: short-document sample the sink row, and AWQ ended up worse than RTN).
    SINGLE_ROW_SINK_PERIOD = 8

    @staticmethod
    def _single_token_row(length: int, ordinal: int) -> torch.Tensor:
        """Row a batch contributes when its quota is exactly one.

        ``ordinal`` counts the single-row quotas in batch order, so the sink
        rows are spread deterministically over the calibration set instead of
        clustering in its first eighth.
        """

        if ordinal % AWQProcessor.SINGLE_ROW_SINK_PERIOD == 1:
            return torch.zeros(1, dtype=torch.int64)
        return AWQProcessor._stratified_token_row(1, int(length))

    @staticmethod
    def _stratified_token_row(quota: int, length: int) -> torch.Tensor:
        """Rows at the centre of ``quota`` equal-width bins over one batch.

        Used for every quota above one, and for the non-sink single-row quotas
        (see ``_single_token_row``): a batch that contributes one row must not
        pin position 0 every time, because the hidden state there is the
        BOS/attention-sink activation, identical for every document (#5265).
        """
        index = torch.arange(int(quota), dtype=torch.int64)
        return ((2 * index + 1) * int(length)) // (2 * int(quota))

    @staticmethod
    def _compute_token_row_quotas(
        lengths: List[int],
        max_tokens: int,
    ) -> Tuple[List[int], Dict[int, torch.Tensor]]:
        """Compute per-batch token row quotas and deterministic local indices.

        Returns (quotas, local_indices_by_batch) where local_indices_by_batch[b]
        is a 1D int64 tensor of row indices within batch b to retain.

        Empty batches are excluded from the quota allocation, matching
        ``_pack_token_rows``: they contribute no rows, so counting them would
        steal budget (or select a zero-row batch) and break equivalence.

        A batch that contributes one row keeps the centre of the batch, not
        row 0, which is the BOS/attention-sink position (#5265). A batch that
        contributes more rows keeps bin centres, plus row 0 for one quota in
        ``SINGLE_ROW_SINK_PERIOD`` (#6155).
        """
        quotas = [0] * len(lengths)
        local_indices: Dict[int, torch.Tensor] = {}
        active = [index for index, length in enumerate(lengths) if int(length) > 0]
        if not active:
            return quotas, local_indices
        active_lengths = [int(lengths[index]) for index in active]
        batch_count = len(active_lengths)
        total_tokens = sum(active_lengths)
        retained_tokens = min(total_tokens, max_tokens)
        if retained_tokens <= 0:
            return quotas, local_indices

        if retained_tokens < batch_count:
            if retained_tokens == 1:
                batch_ids = [0]
            else:
                batch_ids = [
                    int(i * (batch_count - 1) // (retained_tokens - 1))
                    for i in range(retained_tokens)
                ]
            batch_ids = list(dict.fromkeys(batch_ids))
            for ordinal, active_index in enumerate(batch_ids, start=1):
                batch_index = active[active_index]
                quotas[batch_index] = 1
                local_indices[batch_index] = AWQProcessor._single_token_row(
                    active_lengths[active_index], ordinal
                )
            return quotas, local_indices

        local_quotas = [1] * batch_count
        remaining = retained_tokens - batch_count
        if remaining > 0:
            exact = [length * remaining / total_tokens for length in active_lengths]
            floors = [int(share) for share in exact]
            for index, floor_share in enumerate(floors):
                local_quotas[index] += floor_share
            leftover = retained_tokens - sum(local_quotas)
            order = sorted(
                range(batch_count),
                key=lambda index: (-(exact[index] - floors[index]), index),
            )
            while leftover > 0:
                distributed = False
                for index in order:
                    if leftover <= 0:
                        break
                    if local_quotas[index] < active_lengths[index]:
                        local_quotas[index] += 1
                        leftover -= 1
                        distributed = True
                if not distributed:
                    break

        single_row_ordinal = 0
        for active_index, batch_index in enumerate(active):
            length = active_lengths[active_index]
            quota = min(local_quotas[active_index], length)
            quotas[batch_index] = quota
            if quota <= 0:
                continue
            if quota == length:
                local_indices[batch_index] = torch.arange(length, dtype=torch.int64)
            elif quota == 1:
                # Row 0 for one quota in eight, the bin centre otherwise: both
                # an all-sink and a sink-free sample measure badly (#5265,
                # #5310).
                single_row_ordinal += 1
                local_indices[batch_index] = AWQProcessor._single_token_row(
                    length, single_row_ordinal
                )
            else:
                # Bin centres, plus row 0 for one quota in
                # ``SINGLE_ROW_SINK_PERIOD``: the same sink-share policy as
                # ``_single_token_row``, sharing its ordinal counter so the
                # choice stays deterministic across the calibration set.
                single_row_ordinal += 1
                rows = AWQProcessor._stratified_token_row(quota, length)
                if single_row_ordinal % AWQProcessor.SINGLE_ROW_SINK_PERIOD == 1:
                    rows[0] = 0
                local_indices[batch_index] = rows

        return quotas, local_indices

    @staticmethod
    def _reorder_token_row_capture(entry: Dict[str, Any], order: List[int]) -> None:
        """Follow the capture permutation for token-row provenance metadata.

        ``entry["inputs"]`` is replayed in calibration-batch order, but captures
        can complete out of order. ``batch_row_counts`` and ``provenance`` are
        recorded in arrival order, so both must be permuted with the tensors;
        otherwise the rebuilt mask and position ids describe a different batch
        than the rows they accompany.
        """

        counts = entry.get("batch_row_counts")
        provenance = entry.get("provenance")
        if not counts and not provenance:
            return
        if counts and len(counts) == len(order):
            entry["batch_row_counts"] = [counts[index] for index in order]
        if provenance:
            # Provenance rows are stored in capture order, which is the row
            # order of the unreordered ``inputs`` list. Re-emit whole source
            # groups in the new tensor order and renumber each group's source
            # slot so packed rows and rebuilt kwargs stay aligned.
            grouped: Dict[int, List[int]] = {}
            for source, row in provenance:
                grouped.setdefault(int(source), []).append(int(row))
            entry["provenance"] = [
                (new_source, row)
                for new_source, old_source in enumerate(order)
                for row in grouped.get(int(old_source), [])
            ]

    @staticmethod
    def _pack_token_rows(
        tensors: List[torch.Tensor],
        *,
        max_tokens: int,
        with_provenance: bool = False,
    ) -> Tuple[torch.Tensor, int] | Tuple[torch.Tensor, int, List[Tuple[int, int]]]:
        """Pack ragged pointwise activations into deterministic bounded token rows.

        The returned tensor always has shape ``[1, retained_tokens, hidden]``.
        Whenever ``max_tokens`` is at least the number of non-empty cached
        batches, every non-empty calibration batch contributes at least one
        row; the remaining budget is distributed proportionally to batch length
        (largest remainder, ties broken by batch order) and rows are sampled
        evenly inside each batch.
        This avoids the previous latest-batch-only bias without allocating a
        full concatenated activation tensor first. When ``max_tokens`` is
        smaller than the batch count, one row is taken from each of
        ``max_tokens`` evenly spaced batches instead.

        ``with_provenance`` additionally returns ``(source_batch, row)`` for
        every retained row, so a replay can rebuild a per-document attention
        mask and the original position ids for the packed sequence.
        """

        if not tensors:
            empty = torch.empty(0)
            return (empty, 0, []) if with_provenance else (empty, 0)
        if max_tokens <= 0:
            raise ValueError(f"AWQ token-row max_tokens must be positive, got {max_tokens}.")

        hidden = int(tensors[0].shape[-1])
        rows = []
        row_sources: List[int] = []
        total_tokens = 0
        for source_index, tensor in enumerate(tensors):
            if tensor.dim() < 2 or int(tensor.shape[-1]) != hidden:
                raise ValueError(
                    "AWQ token-row aggregation requires tensors with one common "
                    f"hidden dimension ({hidden}); got shape={tuple(tensor.shape)}."
                )
            flattened = tensor.reshape(-1, hidden)
            total_tokens += int(flattened.shape[0])
            if flattened.shape[0] > 0:
                rows.append(flattened)
                row_sources.append(source_index)

        if total_tokens == 0:
            empty = tensors[0].new_empty((1, 0, hidden))
            return (empty, 0, []) if with_provenance else (empty, 0)

        retained_tokens = min(total_tokens, max_tokens)
        if retained_tokens == total_tokens:
            packed = torch.cat(rows, dim=0).unsqueeze(0)
            if not with_provenance:
                return packed, total_tokens
            provenance = [
                (row_sources[batch_index], row_index)
                for batch_index, tensor_rows in enumerate(rows)
                for row_index in range(int(tensor_rows.shape[0]))
            ]
            return packed, total_tokens, provenance

        lengths = [int(tensor_rows.shape[0]) for tensor_rows in rows]
        quotas, local_indices_by_batch = AWQProcessor._compute_token_row_quotas(lengths, retained_tokens)

        selected = []
        provenance: List[Tuple[int, int]] = []
        for batch_index, (tensor_rows, length) in enumerate(zip(rows, lengths)):
            quota = quotas[batch_index]
            if quota <= 0:
                continue
            local_indices = local_indices_by_batch.get(batch_index)
            if local_indices is None:
                continue
            if quota == length:
                selected.append(tensor_rows)
            else:
                selected.append(tensor_rows.index_select(0, local_indices))
            if with_provenance:
                source_index = row_sources[batch_index]
                provenance.extend(
                    (source_index, int(row_index)) for row_index in local_indices.tolist()
                )
        packed = torch.cat(selected, dim=0).unsqueeze(0)
        if not with_provenance:
            return packed, total_tokens
        return packed, total_tokens, provenance

    @staticmethod
    def _concat_batch_metadata(values: List[Any]) -> Any:
        """Merge cached per-batch metadata while preserving feature alignment.

        When every tensor has the same trailing shape, we concatenate on dim 0
        so the metadata still lines up with a concatenated feature tensor.

        When sequence lengths differ across batches, the cached metadata no
        longer shares a common shape. Real AWQ repros hit cases like
        `attention_mask` `[1, 1, 423, 423]` plus `[1, 1, 36, 36]` and
        `position_ids` `[1, 423]` plus `[1, 36]`. Those values cannot be
        concatenated into one batch-aligned tensor, so we return the most
        recent non-None value. `_layer_input_features()` makes the same choice
        for the corresponding feature tensor by keeping `tensors[-1]`.
        """

        non_none = [value for value in values if value is not None]
        if not non_none:
            return None

        first = non_none[0]
        if torch.is_tensor(first):
            tensors = [value for value in values if torch.is_tensor(value)]
            if len(tensors) != len(non_none):
                return non_none[-1]
            if AWQProcessor._can_concat_batch_tensors(tensors):
                return torch.cat(tensors, dim=0)
            return non_none[-1]

        return non_none[-1]

    def _feature_kwargs_from_batch_indices(self, batch_indices: List[Optional[int]]) -> Dict[str, Any]:
        """Build kwargs aligned to the captured feature batches.

        This helper mirrors how `_layer_input_features()` collapses cached
        activations. If all selected metadata tensors share the same trailing
        dimensions we concatenate them. If sequence lengths differ across
        batches, we keep the most recent metadata entry so it stays aligned
        with the most recent feature tensor fallback.
        """

        feature_kwargs: Dict[str, Any] = dict(getattr(self, "_module_forward_kwargs", {}))
        cache = getattr(self, "inputs_cache", None)
        if cache is None:
            return feature_kwargs

        valid_indices = [int(idx) for idx in batch_indices if idx is not None and idx >= 0]
        if not valid_indices:
            return feature_kwargs

        attention_masks = getattr(cache, "attention_masks", None) or []
        if attention_masks:
            selected_masks = [
                attention_masks[idx]
                for idx in valid_indices
                if idx < len(attention_masks)
            ]
            merged_mask = self._concat_batch_metadata(selected_masks)
            if merged_mask is not None:
                feature_kwargs["attention_mask"] = merged_mask

        position_ids = getattr(cache, "position_ids", None) or []
        if position_ids:
            selected_pos = [
                position_ids[idx]
                for idx in valid_indices
                if idx < len(position_ids)
            ]
            merged_pos = self._concat_batch_metadata(selected_pos)
            if merged_pos is not None:
                feature_kwargs["position_ids"] = merged_pos
                feature_kwargs[_AWQ_ROTARY_POSITION_IDS] = merged_pos

        input_kwargs = getattr(cache, "layer_input_kwargs", None) or []
        if input_kwargs:
            selected_kwargs = [
                input_kwargs[idx]
                for idx in valid_indices
                if idx < len(input_kwargs)
            ]
            if selected_kwargs:
                merged_input_kwargs: Dict[str, Any] = {}
                all_keys = {
                    key
                    for kwargs in selected_kwargs
                    for key in kwargs.keys()
                }
                for key in all_keys:
                    merged_value = self._concat_batch_metadata(
                        [kwargs.get(key) for kwargs in selected_kwargs]
                    )
                    if merged_value is not None:
                        merged_input_kwargs[key] = merged_value
                feature_kwargs.update(merged_input_kwargs)

        return feature_kwargs

    @staticmethod
    def _pack_kept_token_rows(batch_tensor: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        """Pack per-batch row tensors into one kept-token row tensor."""

        batch = keep_mask.shape[0]
        source = batch_tensor
        if source.shape[0] == 1 and batch > 1:
            source = source.expand(batch, *source.shape[1:])
        rows, columns = torch.nonzero(keep_mask, as_tuple=True)
        return source[rows, columns].unsqueeze(0)

    @staticmethod
    def _pack_square_token_blocks(batch_tensor: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        """Pack per-batch square token tensors into one block-diagonal tensor."""

        batch = keep_mask.shape[0]
        if batch == 1:
            lengths = [int(keep_mask[0].sum().item())]
        else:
            # One reduction and one host transfer instead of one per batch row.
            lengths = keep_mask.sum(dim=1).tolist()
        total_kept = sum(lengths)
        fill_value = torch.finfo(batch_tensor.dtype).min if batch_tensor.is_floating_point() else 0
        packed = torch.full(
            (1, *batch_tensor.shape[1:-2], total_kept, total_kept),
            fill_value=fill_value,
            dtype=batch_tensor.dtype,
            device=batch_tensor.device,
        )
        offset = 0
        for batch_index, length in enumerate(lengths):
            if length <= 0:
                continue
            keep = keep_mask[batch_index].to(device=batch_tensor.device, dtype=torch.bool)
            block = batch_tensor[batch_index:batch_index + 1][..., keep, :]
            block = block[..., keep]
            packed[..., offset:offset + length, offset:offset + length] = block
            offset += length
        return packed

    @staticmethod
    def _pack_attn_mask_for_feature(
        attention_mask: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pack a per-sample mask to match a flattened kept-token feature tensor."""

        batch = keep_mask.shape[0]

        if attention_mask.ndim in (3, 4) and attention_mask.shape[0] == batch:
            return AWQProcessor._pack_square_token_blocks(attention_mask, keep_mask)

        if attention_mask.ndim == 2 and attention_mask.shape[1] == keep_mask.shape[1]:
            return AWQProcessor._pack_kept_token_rows(attention_mask, keep_mask)

        return attention_mask

    @staticmethod
    def _pack_position_ids_for_feature(
        position_ids: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pack per-sample position ids to match flattened kept-token feature tensors."""

        batch = keep_mask.shape[0]
        if position_ids.ndim != 2 or position_ids.shape[1] != keep_mask.shape[1]:
            return position_ids

        if position_ids.shape[0] not in (1, batch):
            return position_ids

        return AWQProcessor._pack_kept_token_rows(position_ids, keep_mask)

    # Forms a captured attention mask can take. The packed replay must
    # reproduce the form the model's own attention consumes: an additive float
    # mask is summed into the logits, a `bool_keep` mask marks attended keys
    # (Hugging Face SDPA), and a `bool_masked` mask marks masked keys
    # (TeleChat2's `torch.ones(S, S).triu(1)` fed to `masked_fill`).
    _MASK_FORM_ADDITIVE = "additive"
    _MASK_FORM_BOOL_KEEP = "bool_keep"
    _MASK_FORM_BOOL_MASKED = "bool_masked"
    _MASK_FORM_POSITIVE_KEEP = "positive_keep"

    @staticmethod
    def _captured_mask_form(mask: Optional[torch.Tensor]) -> Optional[str]:
        """Classify a captured mask's form without materializing a new grid.

        Bool masks appear in both polarities. A real token always attends to
        itself, so the diagonal is True for Hugging Face's keep masks and False
        for a `masked_fill` mask such as TeleChat2's `triu(1)`.
        """

        if not torch.is_tensor(mask) or mask.dim() < 2:
            return None
        if mask.dtype == torch.bool:
            m = mask
            if m.dim() == 4:
                m = m[:, 0]
            if m.dim() == 3 and m.shape[-1] == m.shape[-2] and m.shape[0] > 0:
                if bool(m.diagonal(dim1=-2, dim2=-1).any()):
                    return AWQProcessor._MASK_FORM_BOOL_KEEP
                return AWQProcessor._MASK_FORM_BOOL_MASKED
            # A planar [batch, seq] mask is a keep mask by construction.
            return AWQProcessor._MASK_FORM_BOOL_KEEP
        if mask.dtype.is_floating_point:
            # Additive masks are summed into the floating-point logits.
            return AWQProcessor._MASK_FORM_ADDITIVE
        # Integer square grids are multiplicative 0/1 keep masks, not additive
        # masks (LLaDA2 expands the tokenizer mask with `tril * padding`).
        return AWQProcessor._MASK_FORM_POSITIVE_KEEP

    @staticmethod
    def _token_row_source_structure(
        mask: Optional[torch.Tensor],
        row_count: int,
        sink_positions: Optional[torch.Tensor] = None,
        exclude_sinks: bool = False,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[str]]]:
        """Map one capture batch's kept rows back onto its document grid.

        ``row_count`` is the number of kept rows the capture hook stored for
        this batch (padding already removed). Returns ``(documents, positions,
        allowed, form)`` where ``documents``/``positions`` index the original
        ``[batch, seq]`` grid for every kept row, ``allowed`` is the
        ``[row_count, row_count]`` attention relation among those rows (True =
        attended), and ``form`` is the captured mask's form. ``None`` means the
        cached mask does not describe exactly these rows.

        ``sink_positions`` turns on ``SinkTokenPolicy.exclude``
        handling: it is the batch's ``[B, S]`` BOS positions, and the kept set
        loses the same sink positions the capture hook dropped. Without a
        captured mask the batch is an unpadded ``[B, S]`` grid; it is rebuilt
        from that shape so retained rows keep their true positions, and
        ``form`` is ``None`` because there was no captured mask form to keep.
        """

        if row_count <= 0:
            return None
        if isinstance(mask, dict) and "sliding_attention" in mask:
            sliding = mask["sliding_attention"]
            mask = sliding if sliding is not None else normalize_seq_mask(mask)
        if mask is None and exclude_sinks:
            if not torch.is_tensor(sink_positions) or sink_positions.dim() != 2:
                return None
            batch, seq_len = int(sink_positions.shape[0]), int(sink_positions.shape[1])
            keep = exclude_attn_sinks(None, sink_positions, batch=batch, seq_len=seq_len, device="cpu")
            if keep is None or int(keep.sum().item()) != row_count:
                return None
            flat_index = torch.nonzero(keep.reshape(-1), as_tuple=False).reshape(-1)
            documents = torch.div(flat_index, seq_len, rounding_mode="floor")
            positions = flat_index % seq_len
            allowed = positions.unsqueeze(1) >= positions.unsqueeze(0)
            return documents, positions, allowed, None
        if mask is None or not torch.is_tensor(mask):
            return None

        form = AWQProcessor._captured_mask_form(mask)
        m = mask.detach().to(device="cpu")
        if m.dim() == 4:
            # [B, heads, S, S]; every head sees the same keep pattern.
            m = m[:, 0]

        allowed_grid = None
        if m.dim() == 3 and m.shape[-1] == m.shape[-2] and m.shape[0] > 0:
            # [B, S, S] attention grid. Normalize it to "True = attended" using
            # the captured form, then take the diagonal as the keep mask: a
            # real token always attends to itself, while a padding query row
            # of a real HF mask still sees the real keys (only padding *keys*
            # are masked), so `any(dim=-1)` would count pad rows as real
            # tokens and the structure would never be recovered.
            if m.dtype == torch.bool:
                allowed_grid = m if form == AWQProcessor._MASK_FORM_BOOL_KEEP else ~m
            elif form == AWQProcessor._MASK_FORM_POSITIVE_KEEP:
                # Multiplicative 0/1 keep grid: positive marks an attended key.
                allowed_grid = m > 0
            else:
                # An additive mask is summed into the logits: 0 is attended and
                # only negatives suppress, so an all-zero (unpadded) grid means
                # "everything attended". There is no positive-only additive
                # convention; bool, planar and 0/1 keep masks are classified
                # above.
                allowed_grid = m >= 0
            keep = allowed_grid.diagonal(dim1=-2, dim2=-1)
        else:
            try:
                keep = normalize_seq_mask(m)
            except ValueError:
                return None

        if keep is None or keep.dim() != 2:
            return None
        if exclude_sinks:
            keep = exclude_attn_sinks(keep, sink_positions)

        seq_len = int(keep.shape[-1])
        if seq_len <= 0:
            return None
        flat_keep = keep.reshape(-1)
        if int(flat_keep.sum().item()) != row_count:
            return None

        flat_index = torch.nonzero(flat_keep, as_tuple=False).reshape(-1)
        documents = torch.div(flat_index, seq_len, rounding_mode="floor")
        positions = flat_index % seq_len
        if allowed_grid is not None:
            allowed = allowed_grid[documents, positions][:, positions]
        else:
            allowed = positions.unsqueeze(1) >= positions.unsqueeze(0)
        return documents, positions, allowed, form

    def _token_row_layer_type_masks(
        self,
        cache,
        batch_indices: List[Optional[int]],
        layer: Optional[nn.Module],
    ) -> Tuple[Dict[int, Optional[torch.Tensor]], Optional[str]]:
        """Return each capture batch's mask for ``layer``'s attention type.

        ``transformers`` 5 builds one mask per declared layer type and the
        capture hook stores every type under
        ``_gptqmodel_layer_type_replay_kwargs``. Replay must select the entry
        that matches the layer being quantized; reusing layer 0's sliding mask
        for a full-attention layer hides every long-range pair.

        Also returns the resolved layer type so the replay can tell a recurrent
        mixer from an attention block: the former never accepts an attention
        grid (issue #4671).
        """

        if layer is None:
            return {}, None
        from ..models.base import _LAYER_TYPE_REPLAY_KWARGS_KEY

        resolver = getattr(self.gptq_model, "_resolve_layer_replay_type", None)
        if not callable(resolver):
            return {}, None
        layer_input_kwargs = getattr(cache, "layer_input_kwargs", None) or []
        masks: Dict[int, Optional[torch.Tensor]] = {}
        resolved_type: Optional[str] = None
        for batch_index in batch_indices:
            if batch_index is None:
                continue
            batch_index = int(batch_index)
            if not (0 <= batch_index < len(layer_input_kwargs)):
                continue
            entry = layer_input_kwargs[batch_index] or {}
            layer_type_kwargs = entry.get(_LAYER_TYPE_REPLAY_KWARGS_KEY)
            if not layer_type_kwargs:
                continue
            layer_types = layer_type_kwargs.get("layer_types") or ()
            by_type = layer_type_kwargs.get("by_type") or {}
            layer_type = resolver(layer, layer_types)
            if layer_type is None:
                continue
            if resolved_type is None:
                resolved_type = layer_type
            type_entry = by_type.get(layer_type) or {}
            if "attention_mask" in type_entry:
                masks[batch_index] = type_entry["attention_mask"]
        return masks, resolved_type

    def _kept_row_grid_positions(
        self,
        batch_index: int,
        row_count: int,
        mask_overrides: Optional[Dict[int, Optional[torch.Tensor]]] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Map one capture batch's kept rows onto its ``[batch, seq]`` grid.

        The capture hook removes padding (and excluded attention-sink) rows
        before storing a feature, so a provenance ``row_index`` counts *kept*
        rows. Returns ``(documents, positions)`` per kept row, or ``None`` when
        the cached mask does not describe exactly these rows.
        """

        cache = getattr(self, "inputs_cache", None)
        if cache is None:
            return None
        masks = getattr(cache, "attention_masks", None) or []
        mask_overrides = mask_overrides or {}
        mask = None
        if int(batch_index) in mask_overrides:
            mask = mask_overrides[int(batch_index)]
        elif 0 <= int(batch_index) < len(masks):
            mask = masks[int(batch_index)]
        positions = getattr(cache, "position_ids", None) or []
        if 0 <= batch_index < len(positions) and torch.is_tensor(positions[batch_index]):
            seq_len = positions[batch_index].shape[-1]
            if is_compression_count_mask(mask, seq_len):
                mask = normalize_seq_mask(mask, seq_len, allow_compression_counts=True)
        structure = self._token_row_source_structure(
            mask,
            row_count,
            self.attn_sink_positions_for_batch(batch_index),
            exclude_sinks=bool(
                getattr(getattr(self, "calibration", None), "has_attn_sink_exclusion", False)
            ),
        )
        if structure is None:
            return None
        documents, positions, _allowed, _form = structure
        return documents, positions

    def _pack_token_aligned_kwargs(
        self,
        provenance: List[Tuple[int, int]],
        batch_indices: List[Optional[int]],
        tensors: Optional[List[torch.Tensor]] = None,
        mask_overrides: Optional[Dict[int, Optional[torch.Tensor]]] = None,
        row_counts: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Pack per-token kwargs (for example ``input_ids``) with the replayed rows.

        ``token_rows`` keeps a bounded, evenly sampled subset of the captured
        rows. A token-aligned kwarg must be selected with the same provenance,
        or the module receives metadata for a different token count: DeepSeek-V4
        ``hash_moe`` routes with ``tid2eid[input_ids.reshape(-1)]`` and indexed
        the hidden states with a stale batch's ids (#4880).

        A provenance ``row_index`` counts *kept* rows, not grid positions: the
        capture hook strips padding (and excluded sinks) before storing the
        feature. Each index is therefore mapped back through the same
        ``_token_row_source_structure`` the mask and position replay uses, so a
        padded ``batch_size > 1`` calibration batch does not hand the router
        another document's id (#5015). The identity is used only when the
        capture kept every grid row.

        Values that cannot be aligned are skipped here; the replay guard in
        :meth:`_prepare_module_forward` turns the remaining mismatch into an
        ``_AWQScaleGroupError`` so the configured fallback applies instead of an
        unhandled ``IndexError``.
        """

        cache = getattr(self, "inputs_cache", None)
        layer_kwargs = getattr(cache, "layer_input_kwargs", None) or []
        if not provenance or not layer_kwargs:
            return {}

        packed: Dict[str, Any] = {}
        for key in _AWQ_TOKEN_ALIGNED_KWARGS:
            rows: List[torch.Tensor] = []
            usable = True
            structures: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {}
            for source_index, row_index in provenance:
                batch_index = (
                    batch_indices[source_index]
                    if source_index < len(batch_indices)
                    else None
                )
                if batch_index is None or not 0 <= int(batch_index) < len(layer_kwargs):
                    usable = False
                    break
                entry = layer_kwargs[int(batch_index)]
                value = entry.get(key) if isinstance(entry, Mapping) else None
                if not torch.is_tensor(value) or value.numel() == 0:
                    usable = False
                    break
                grid = value.detach().reshape(-1)
                if not 0 <= int(row_index) < int(grid.numel()):
                    usable = False
                    break
                if source_index not in structures:
                    row_count = None
                    if row_counts is not None and source_index < len(row_counts):
                        row_count = row_counts[source_index]
                    elif tensors is not None and source_index < len(tensors):
                        source = tensors[source_index]
                        hidden = max(int(source.shape[-1]), 1)
                        row_count = int(source.numel() // hidden)
                    mapping = None
                    if row_count is not None:
                        mapping = self._kept_row_grid_positions(
                            int(batch_index), row_count, mask_overrides,
                        )
                    structures[source_index] = mapping
                mapping = structures[source_index]
                if mapping is None:
                    # No structure: safe only when the capture kept every grid
                    # row, so the kept index is the grid index.
                    if int(row_index) >= int(grid.numel()):
                        usable = False
                        break
                    rows.append(grid[int(row_index)].reshape(1))
                    continue
                documents, positions = mapping
                if not 0 <= int(row_index) < int(documents.numel()):
                    usable = False
                    break
                document = int(documents[int(row_index)])
                position = int(positions[int(row_index)])
                seq_len = int(value.shape[-1]) if value.dim() >= 2 else int(grid.numel())
                if seq_len <= 0:
                    usable = False
                    break
                flat_index = document * seq_len + position
                if not 0 <= flat_index < int(grid.numel()):
                    usable = False
                    break
                rows.append(grid[flat_index].reshape(1))
            if not usable or len(rows) != len(provenance):
                continue
            packed[key] = torch.cat(rows, dim=0).unsqueeze(0)
        return packed

    def _token_row_replay_kwargs(
        self,
        tensors: List[torch.Tensor],
        batch_indices: List[Optional[int]],
        provenance: List[Tuple[int, int]],
        dtype: torch.dtype,
        mask_overrides: Optional[Dict[int, Optional[torch.Tensor]]] = None,
        recurrent: bool = False,
        row_counts: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Rebuild the attention mask and positions for packed ``token_rows``.

        ``token_rows`` concatenates rows sampled from several calibration
        documents into one ``[1, tokens, hidden]`` replay tensor. Replaying it
        with ``attention_mask=None`` gives the attention module a single causal
        mask across that synthetic sequence, so document A attends to document
        B, and models whose attention requires the mask argument raise instead
        (issue #4091). Keeping every retained row on its original document and
        position makes the replay attention block-diagonal per document, and
        rotary sees the original offsets instead of synthetic ones.

        The rebuilt mask keeps the captured mask's form and polarity
        (`_captured_mask_form`): an additive float grid stays additive, a bool
        keep grid stays bool with True = attended, and a `masked_fill` bool grid
        (TeleChat2) stays bool with True = masked. Converting a bool grid to an
        additive float one breaks consumers that call `masked_fill`.
        """

        cache = getattr(self, "inputs_cache", None)
        masks = getattr(cache, "attention_masks", None) or []
        mask_overrides = mask_overrides or {}
        token_aligned = self._pack_token_aligned_kwargs(
            provenance, batch_indices, tensors, mask_overrides, row_counts=row_counts,
        )
        if cache is None or not provenance or (not masks and not mask_overrides):
            # Without a captured mask there is no document structure to replay;
            # keep the previous kwargs rather than invent one. Token-aligned
            # kwargs are still packed: `hash_moe` routing needs them even when
            # the module's attention takes no mask (#4880).
            return token_aligned

        cached_position_ids = getattr(cache, "position_ids", None) or []

        packed_count = len(provenance)
        allowed = torch.zeros((packed_count, packed_count), dtype=torch.bool)
        positions = torch.zeros((packed_count,), dtype=torch.long)
        # A captured mask that described an [S, S] attention grid, as opposed
        # to a planar [batch, seq] keep mask.
        compression_documents = None
        sliding_compression = False
        grid_mask = False
        form = None
        mask_dtype = None

        grouped: Dict[int, List[Tuple[int, int]]] = {}
        for packed_index, (source_index, row_index) in enumerate(provenance):
            grouped.setdefault(int(source_index), []).append((packed_index, int(row_index)))

        for source_index, entries in grouped.items():
            if row_counts is not None and source_index < len(row_counts):
                row_count = row_counts[source_index]
            elif source_index < len(tensors):
                source = tensors[source_index]
                hidden = max(int(source.shape[-1]), 1)
                row_count = int(source.numel() // hidden)
            else:
                row_count = 0
            batch_index = (
                batch_indices[source_index] if source_index < len(batch_indices) else None
            )
            mask = None
            if batch_index is not None:
                if int(batch_index) in mask_overrides:
                    mask = mask_overrides[int(batch_index)]
                elif 0 <= int(batch_index) < len(masks):
                    mask = masks[int(batch_index)]
            source_length = None
            if batch_index is not None and 0 <= batch_index < len(cached_position_ids):
                cached_positions = cached_position_ids[batch_index]
                if torch.is_tensor(cached_positions):
                    source_length = cached_positions.shape[-1]
            sliding_compression = isinstance(mask, dict) and "sliding_attention" in mask
            if sliding_compression or is_compression_count_mask(mask, source_length):
                if compression_documents is None:
                    compression_documents = torch.zeros((packed_count, 2), dtype=torch.long)
                if sliding_compression:
                    sliding = mask["sliding_attention"]
                    if sliding is None:
                        grid_mask = True
                        form = self._MASK_FORM_ADDITIVE
                    mask = sliding if sliding is not None else normalize_seq_mask(mask)
                else:
                    mask = normalize_seq_mask(
                        mask, seq_len=source_length, allow_compression_counts=True
                    )
            if torch.is_tensor(mask):
                if mask.dim() >= 3:
                    grid_mask = True
                if form is None:
                    form = self._captured_mask_form(mask)
                if mask_dtype is None:
                    mask_dtype = mask.dtype

            packed_indices = torch.tensor([item[0] for item in entries], dtype=torch.long)
            local_rows = torch.tensor([item[1] for item in entries], dtype=torch.long)
            structure = self._token_row_source_structure(
                mask,
                row_count,
                self.attn_sink_positions_for_batch(batch_index),
                exclude_sinks=bool(
                    getattr(getattr(self, "calibration", None), "has_attn_sink_exclusion", False)
                ),
            )
            if structure is None:
                documents = torch.zeros_like(local_rows)
                source_positions = local_rows.clone()
                source_allowed = (
                    source_positions.unsqueeze(1) >= source_positions.unsqueeze(0)
                )
            else:
                source_documents, kept_positions, kept_allowed, structure_form = structure
                documents = source_documents[local_rows]
                source_positions = kept_positions[local_rows]
                source_allowed = kept_allowed[local_rows][:, local_rows]
                if form is None:
                    form = structure_form

            if compression_documents is not None:
                compression_documents[packed_indices, 0] = source_index
                compression_documents[packed_indices, 1] = documents
            same_document = documents.unsqueeze(1) == documents.unsqueeze(0)
            allowed[
                packed_indices.unsqueeze(1), packed_indices.unsqueeze(0)
            ] = source_allowed & same_document

            row_positions = source_positions
            if batch_index is not None and 0 <= int(batch_index) < len(cached_position_ids):
                cached = cached_position_ids[int(batch_index)]
                if torch.is_tensor(cached):
                    cached = cached.detach().to(device="cpu")
                    usable = (
                        cached.dim() == 2
                        and int(cached.shape[-1]) > int(source_positions.max())
                    )
                    if usable and int(cached.shape[0]) == 1:
                        row_positions = cached[0, source_positions]
                    elif usable and int(cached.shape[0]) > int(documents.max()):
                        row_positions = cached[documents, source_positions]

            positions[packed_indices] = row_positions.to(dtype=torch.long)

        if recurrent:
            # A recurrent / convolution mixer consumes a planar [batch, seq]
            # keep mask (`apply_mask_to_padding_states` multiplies
            # `hidden * attention_mask[:, :, None]`). The additive
            # [1, 1, T, T] grid is an attention-only contract and raises on the
            # first replay: `tensor a (768) must match tensor b (366)`. The
            # mixer applies its own causal convolution/scan, so the packed rows
            # need no explicit causal structure. `_pack_token_rows` emits rows
            # in source order, so each document stays contiguous and the
            # recurrent state crosses only at a document boundary -- the same
            # limitation the padded multi-row batch path already has.
            attention_mask = torch.ones((1, packed_count), dtype=torch.bool)
        elif not grid_mask and form is not None:
            # A captured planar [batch, seq] mask means the attention
            # implementation (for example FlashAttention) expects a keep mask
            # of that rank. Every packed row is a kept token, so a planar mask
            # cannot express per-document separation; FlashAttention then
            # applies one causal span across all packed documents. A family
            # whose attention accepts an explicit [1, 1, T, T] grid can keep
            # the block-diagonal structure instead.
            if getattr(self.gptq_model, "awq_replay_accepts_attention_grid", False):
                attention_mask = allowed.unsqueeze(0).unsqueeze(0)
            else:
                attention_mask = torch.ones((1, packed_count), dtype=torch.bool)
        elif form == self._MASK_FORM_BOOL_MASKED:
            # Preserve the captured polarity: True marks a masked key.
            attention_mask = (~allowed).unsqueeze(0).unsqueeze(0)
        elif form == self._MASK_FORM_BOOL_KEEP:
            # Preserve the captured polarity: True marks an attended key.
            attention_mask = allowed.unsqueeze(0).unsqueeze(0)
        elif form == self._MASK_FORM_POSITIVE_KEEP:
            # Preserve the captured multiplicative 0/1 keep grid (LLaDA2).
            attention_mask = allowed.to(
                dtype=mask_dtype if mask_dtype is not None else torch.int64
            ).unsqueeze(0).unsqueeze(0)
        else:
            # Additive block-diagonal form. This is also the fallback when no
            # mask was captured: the module then relied on its internal causal
            # path, and an explicit causal mask is the equivalent replay.
            if not dtype.is_floating_point:
                dtype = torch.float32
            additive = torch.zeros((packed_count, packed_count), dtype=dtype)
            additive.masked_fill_(~allowed, torch.finfo(dtype).min)
            attention_mask = additive.unsqueeze(0).unsqueeze(0)
        if compression_documents is not None:
            # A compression group cannot span two calibration documents. Preserve
            # their boundaries so each compressor sees only its own packed rows.
            _, lengths = compression_documents.unique_consecutive(dim=0, return_counts=True)
            replay_mask = {"awq_document_lengths": lengths.tolist()}
            if sliding_compression:
                replay_mask["sliding_attention"] = attention_mask
            attention_mask = replay_mask
        return {
            **token_aligned,
            "attention_mask": attention_mask,
            "position_ids": positions.unsqueeze(0),
            _AWQ_ROTARY_POSITION_IDS: positions.unsqueeze(0),
        }

    def _align_module_kwargs_to_input(
        self,
        inp: torch.Tensor,
        module_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Align masks and positions to packed feature tensors used during AWQ replay.

        AWQ capture hooks can flatten kept tokens from multiple batch rows into
        one replay tensor shaped like `[1, kept_tokens, hidden]`. The original
        cached kwargs still describe the pre-packed batch layout, for example an
        attention mask shaped `[B, 1, S, S]` or position ids shaped `[B, S]`.
        Passing those batched kwargs to replay produces shape mismatches in
        attention because the replay activations no longer have the original
        batch and sequence structure.

        When the packed token count matches the keep-mask derived from the
        cached attention mask, we rebuild `attention_mask` and `position_ids`
        to match the packed layout. If the counts do not match, we drop those
        kwargs rather than pass incompatible shapes into attention replay.
        """

        aligned_kwargs = dict(module_kwargs)
        attention_mask = aligned_kwargs.get("attention_mask")
        if not torch.is_tensor(inp) or inp.dim() < 2 or not torch.is_tensor(attention_mask):
            return aligned_kwargs

        # `_iter_module_forward_outputs` promotes [tokens, hidden] captures to
        # [1, tokens, hidden] for attention modules after this helper runs.
        # Treat that 2-D form as a single batch here so expanded HF masks do
        # not bypass alignment and fail during replay.
        input_batch = int(inp.shape[0]) if inp.dim() >= 3 else 1
        input_seq = int(inp.shape[1]) if inp.dim() >= 3 else int(inp.shape[0])
        if input_batch != 1 or attention_mask.ndim < 2:
            return aligned_kwargs

        # A mask that already matches the packed replay length needs no
        # repacking. Repacking re-derives a keep mask with Hugging Face's bool
        # convention, which misreads a `masked_fill` mask (True = masked) and
        # would drop the mask entirely.
        if (
            attention_mask.shape[0] == 1
            and attention_mask.shape[-1] == input_seq
            and (attention_mask.ndim < 3 or attention_mask.shape[-2] in (1, input_seq))
        ):
            return aligned_kwargs

        try:
            keep_mask = normalize_seq_mask(attention_mask)
        except Exception:
            return aligned_kwargs

        if keep_mask is None or keep_mask.ndim != 2:
            return aligned_kwargs

        total_kept = int(keep_mask.to(dtype=torch.int64).sum().item())
        # Multi-row masks are intentionally packed below. Only a single-row
        # mask can be an expanded max-cache mask that needs sequence cropping.
        mask_seq_matches = attention_mask.shape[0] != 1 or (
            attention_mask.shape[-1] == input_seq
            and (attention_mask.ndim < 3 or attention_mask.shape[-2] in (1, input_seq))
        )
        if total_kept != input_seq or not mask_seq_matches:
            # Transformers may hand a layer a max-cache causal mask (for
            # example [1, 1, 2048, 2048]) while the captured replay input is
            # only 232 tokens. Crop the metadata to the actual sequence so
            # attention remains causal without padding activations to 2048.
            # For unsupported/batched layouts retain the defensive drop used
            # by the original path rather than passing an incompatible mask.
            cropped_mask = attention_mask
            if attention_mask.shape[0] == 1:
                if attention_mask.ndim == 2 and attention_mask.shape[-1] >= input_seq:
                    cropped_mask = attention_mask[..., :input_seq]
                elif attention_mask.ndim == 3 and attention_mask.shape[-1] >= input_seq:
                    if attention_mask.shape[-2] == 1 or attention_mask.shape[-2] >= input_seq:
                        cropped_mask = attention_mask[..., :input_seq, :input_seq]
                elif attention_mask.ndim == 4 and attention_mask.shape[-1] >= input_seq:
                    if attention_mask.shape[-2] == 1:
                        cropped_mask = attention_mask[..., :1, :input_seq]
                    elif attention_mask.shape[-2] >= input_seq:
                        cropped_mask = attention_mask[..., :input_seq, :input_seq]

            if cropped_mask is attention_mask:
                aligned_kwargs.pop("attention_mask", None)
                aligned_kwargs.pop("position_ids", None)
                return aligned_kwargs

            aligned_kwargs["attention_mask"] = cropped_mask
            position_ids = aligned_kwargs.get("position_ids")
            if torch.is_tensor(position_ids) and position_ids.ndim >= 2 and position_ids.shape[-1] >= input_seq:
                aligned_kwargs["position_ids"] = position_ids[..., :input_seq]
            return aligned_kwargs

        aligned_kwargs["attention_mask"] = self._pack_attn_mask_for_feature(attention_mask, keep_mask)

        position_ids = aligned_kwargs.get("position_ids")
        if torch.is_tensor(position_ids):
            aligned_kwargs["position_ids"] = self._pack_position_ids_for_feature(position_ids, keep_mask)

        return aligned_kwargs

    def _capture_previous_subset_scale(self, previous_subset: Optional[Dict[str, NamedModule]]) -> Optional[float]:
        """Estimates the average weight scale of the previous subset for reuse heuristics."""

        if not previous_subset:
            return None

        values: List[torch.Tensor] = []
        for named_module in previous_subset.values():
            weight = getattr(named_module.module, "weight", None)
            if weight is None:
                continue
            with torch.no_grad():
                values.append(weight.detach().abs().mean())

        if not values:
            return None

        if len({value.device for value in values}) != 1:
            return float(sum(float(value.item()) for value in values) / len(values))
        return float(sum(torch.stack(values).tolist()) / len(values))

    def _previous_subset_scale(
        self,
        state: _AWQLayerState,
        previous_subset: Optional[Dict[str, NamedModule]],
    ) -> Optional[float]:
        """Returns the cached previous-subset weight scale for one stage."""

        if not previous_subset:
            return None
        if state.previous_weight_scale_source is not previous_subset:
            state.previous_weight_scale = self._capture_previous_subset_scale(previous_subset)
            # The mapping is alive for the whole stage and is replaced by the
            # next subset, so this reference does not extend module lifetimes
            # beyond the stage. ``_finalize_quantized_layer`` drops it early.
            state.previous_weight_scale_source = previous_subset
        return state.previous_weight_scale

    @staticmethod
    def _sibling_capture_get(
        cache: Dict[Any, Tuple[Tuple[Any, ...], Any]],
        tensors: List[torch.Tensor],
        extra: Any = None,
    ) -> Tuple[Any, Any]:
        """Return the payload cached for exactly these captured tensors.

        Sibling projections are hooked separately but read one activation
        object, so the identity of their cached capture tensors names the
        shared row set (and the replay kwargs derived from it). ``id()`` is
        only stable while the object lives, and a routed-expert reservoir
        materializes a fresh ``buffer[:used].unsqueeze(0)`` view per module
        (#5236): the loop drops the previous module's view when it rebinds
        ``tensors``, so CPython can hand the same id to the next module's
        view. A dead weak reference proves that id was free to be reused, so
        it must not match; a live one must be the same object. Keeping only
        weak references also avoids retaining every reservoir buffer for the
        rest of the layer (#5267).

        ``extra`` names the source mapping a token-row payload was built from.
        Two modules can share one activation object but retain different
        batches or rows; their replay kwargs are only interchangeable when the
        mapping agrees too.
        """

        cache_key = (tuple(id(tensor) for tensor in tensors), extra)
        cached = cache.get(cache_key)
        if cached is None:
            return cache_key, None
        refs, payload = cached
        if len(refs) != len(tensors) or any(
            ref() is not tensor for ref, tensor in zip(refs, tensors)
        ):
            # Either an entry whose tensors were freed (its id may now belong
            # to this capture) or a corrupt entry: recompute the payload.
            return cache_key, None
        return cache_key, payload

    @staticmethod
    def _sibling_capture_put(
        cache: Dict[Any, Tuple[Tuple[Any, ...], Any]],
        cache_key: Any,
        tensors: List[torch.Tensor],
        payload: Any,
    ) -> None:
        """Cache one shared capture payload without owning the capture tensors."""

        cache[cache_key] = (tuple(weakref.ref(tensor) for tensor in tensors), payload)

    @staticmethod
    def _token_row_mapping_key(
        provenance: List[Tuple[int, int]],
        batch_indices: List[Optional[int]],
        row_counts: List[int],
    ) -> Tuple[Any, ...]:
        """Identity of the mapping a token-row replay payload was built from."""

        return (
            tuple((int(source), int(row)) for source, row in provenance),
            tuple(None if index is None else int(index) for index in batch_indices),
            tuple(int(count) for count in row_counts),
        )

    def _layer_input_features(self, state: _AWQLayerState) -> Dict[str, torch.Tensor]:
        """Collapse cached per-batch inputs into one replay tensor per module.

        Model-specific pointwise policies pack variable-length batches into
        bounded token rows, so every calibration batch contributes to AWQ scale
        statistics. Generic sequence-sensitive modules retain the legacy
        behavior: concatenate equal shapes, otherwise keep the latest feature
        and aligned kwargs.
        """

        features: Dict[str, torch.Tensor] = {}
        feature_kwargs: Dict[str, Dict[str, Any]] = {}
        feature_stats: Dict[str, Dict[str, Any]] = {}
        feature_names = list(state.modules)
        roots = {name.split(".", 1)[0] for name in feature_names}
        for root in sorted(roots):
            if root in self.tasks and root not in feature_names:
                policy = self._feature_aggregation_policy(root)
                if policy and policy.get("capture_root", False):
                    feature_names.append(root)

        self._feature_task_names = set(feature_names)
        # Sibling modules can share one host tensor per batch, so their cached
        # input lists are the same objects in the same order. Concatenate that
        # identical list once and hand every sibling the same result.
        cat_cache: Dict[Tuple[int, ...], Tuple[Tuple[Any, ...], torch.Tensor]] = {}
        # Sibling projections share one captured input list, so their packed
        # replay mask and position ids are identical too. Build the (bounded,
        # but quadratic) block-diagonal mask once per unique capture list.
        token_row_kwargs_cache: Dict[Tuple[int, ...], Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
        # Iterate over a snapshot since quantization may mutate state.modules concurrently
        for name in feature_names:
            entry = self.tasks.get(name) or {}
            tensors: List[torch.Tensor] = entry.get("inputs", [])  # type: ignore[arg-type]
            batch_indices: List[Optional[int]] = entry.get("batch_indices", [])  # type: ignore[arg-type]
            if not tensors:
                features[name] = torch.empty(0)
                feature_kwargs[name] = {}
                feature_stats[name] = {
                    "mode": "empty",
                    "raw_tokens": 0,
                    "retained_tokens": 0,
                    "batches": 0,
                }
                continue

            policy = self._feature_aggregation_policy(name)
            aggregation_mode = (policy or {}).get("mode")
            if aggregation_mode != "token_rows" and (
                len(batch_indices) == len(tensors)
                and all(index is not None and index >= 0 for index in batch_indices)
            ):
                # Capture hooks can complete in device/runtime order, not
                # necessarily calibration-batch order.  Restore the serial
                # replay order so activation statistics and their cached
                # kwargs stay aligned with the calibration corpus.  Token-row
                # captures are ordered by their owner's finalized view.
                order = sorted(
                    range(len(tensors)), key=lambda index: int(batch_indices[index])
                )
                batch_indices = [batch_indices[index] for index in order]
                tensors = [tensors[index] for index in order]
                self._reorder_token_row_capture(entry, order)
            if aggregation_mode == "token_rows":
                configured_max_tokens = (policy or {}).get("max_tokens")
                max_tokens = (
                    self._cap_token_rows(int(configured_max_tokens))
                    if configured_max_tokens is not None
                    else self._cap_token_rows(self._token_row_budget(tensors))
                )
                owner = self._token_row_owner_for(name, entry)
                view = owner.finalize(max_tokens=max_tokens)
                if view is None:
                    features[name] = torch.empty(0)
                    feature_kwargs[name] = {}
                    feature_stats[name] = {
                        "mode": "empty",
                        "raw_tokens": 0,
                        "retained_tokens": 0,
                        "batches": 0,
                    }
                    continue
                mapping_key = self._token_row_mapping_key(
                    view.provenance, view.batch_indices, view.row_counts
                )
                cat_key, cat_tensor = self._sibling_capture_get(
                    cat_cache, view.source_tensors, extra=mapping_key
                )
                if cat_tensor is None:
                    cat_tensor = view.rows
                    self._sibling_capture_put(
                        cat_cache, cat_key, view.source_tensors, cat_tensor
                    )
                features[name] = cat_tensor
                retained_tokens = int(cat_tensor.shape[-2])

                kwargs_key, replay_kwargs = self._sibling_capture_get(
                    token_row_kwargs_cache, view.source_tensors, extra=mapping_key
                )
                if replay_kwargs is None:
                    type_masks, replay_layer_type = self._token_row_layer_type_masks(
                        getattr(self, "inputs_cache", None),
                        view.batch_indices,
                        state.layer_module,
                    )
                    replay_kwargs = self._token_row_replay_kwargs(
                        view.source_tensors,
                        view.batch_indices,
                        view.provenance,
                        cat_tensor.dtype,
                        mask_overrides=type_masks,
                        recurrent=_is_recurrent_attn_layer_type(replay_layer_type),
                        row_counts=view.row_counts,
                    )
                    self._sibling_capture_put(
                        token_row_kwargs_cache,
                        kwargs_key,
                        view.source_tensors,
                        replay_kwargs,
                    )
                feature_kwargs[name] = replay_kwargs
                entry["inputs"] = [cat_tensor]
                feature_stats[name] = {
                    "mode": "token_rows",
                    "raw_tokens": view.raw_tokens,
                    "retained_tokens": retained_tokens,
                    "batches": len(view.row_counts) or len(view.source_tensors),
                    "max_tokens": view.max_tokens,
                }
            elif aggregation_mode not in (None, "batch"):
                raise ValueError(
                    f"Unsupported AWQ feature aggregation mode {aggregation_mode!r} "
                    f"for {name!r}."
                )
            elif self._can_concat_batch_tensors(tensors):
                cat_key, cat_tensor = self._sibling_capture_get(cat_cache, tensors)
                if cat_tensor is None:
                    cat_tensor = torch.cat(tensors, dim=0)
                    self._sibling_capture_put(cat_cache, cat_key, tensors, cat_tensor)
                features[name] = cat_tensor
                feature_kwargs[name] = self._feature_kwargs_from_batch_indices(batch_indices)
                entry["inputs"] = [features[name]]
                entry["batch_indices"] = [None]
                hidden = max(int(features[name].shape[-1]), 1)
                tokens = int(features[name].numel() // hidden)
                feature_stats[name] = {
                    "mode": "batch",
                    "raw_tokens": tokens,
                    "retained_tokens": tokens,
                    "batches": len(tensors),
                }
            else:
                # Variable-length captures such as `[1, 423, H]` and `[1, 36, H]`
                # cannot be concatenated on dim 0. Keep the latest capture and
                # reuse metadata from the same batch index so replay stays aligned.
                features[name] = tensors[-1]
                last_batch_index = batch_indices[-1] if batch_indices else None
                feature_kwargs[name] = self._feature_kwargs_from_batch_indices([last_batch_index])
                entry["inputs"] = [features[name]]
                entry["batch_indices"] = [last_batch_index]
                hidden = max(int(features[name].shape[-1]), 1)
                raw_tokens = sum(int(tensor.numel() // hidden) for tensor in tensors)
                retained_tokens = int(features[name].numel() // hidden)
                feature_stats[name] = {
                    "mode": "latest_batch",
                    "raw_tokens": raw_tokens,
                    "retained_tokens": retained_tokens,
                    "batches": len(tensors),
                }
            if features[name] is not None and features[name].numel() > 0:
                pass  # previously logged input feature shapes
                # log.info(
                #     "AWQProcessor: input feature `%s` shape=%s",
                #     name,
                #     tuple(features[name].shape),
                # )

        self._awq_feature_kwargs = feature_kwargs
        self._feature_stats = feature_stats
        return features

    def _feature_nsamples_for_log(self, feature_stat: Mapping[str, Any]) -> int:
        """Return the sample count exposed through the legacy quantization log."""

        if feature_stat.get("mode") == "token_rows":
            retained_tokens = int(feature_stat.get("retained_tokens", 0))
            if retained_tokens > 0:
                return retained_tokens
        return self._nsamples_total

    def _finalize_quantized_layer(
        self,
        state: _AWQLayerState,
        fallback_task_names: Optional[Set[str]] = None,
    ) -> None:
        """Release all per-layer AWQ state after a successful completion."""

        state.quantized = True
        state.modules.clear()
        state.pending_modules.clear()
        state.layer_module = None
        state.processed_subsets.clear()
        state.subset_total = None
        state.previous_weight_scale = None
        state.previous_weight_scale_source = None

        task_names = self._feature_task_names or (fallback_task_names or set())
        with self.lock:
            for name in task_names:
                task_entry = self.tasks.pop(name, None)
                if task_entry and "inputs" in task_entry:
                    task_entry["inputs"].clear()
                getattr(self, "_reservoir_locks", {}).pop(name, None)
                getattr(self, "_token_row_owners", {}).pop(name, None)

        self._feature_task_names = set()
        self._feature_stats = {}
        self._scale_feature_by_module = {}
        self._awq_feature_kwargs = {}
        with self.lock:
            self._capture_host_cache.clear()
            if hasattr(self, "_capture_sampled_cache"):
                self._capture_sampled_cache.clear()
            if hasattr(self, "_token_row_plans"):
                self._token_row_plans.clear()
            if hasattr(self, "_token_row_lengths_cache"):
                self._token_row_lengths_cache.clear()
            self._capture_host_batch = None

        if hasattr(self._scale_context, "layer_index"):
            delattr(self._scale_context, "layer_index")
        if hasattr(self._scale_context, "prev_scale"):
            delattr(self._scale_context, "prev_scale")

    def _quantize_layer_fallback(
        self,
        layer_index: int,
        state: _AWQLayerState,
        reason: str,
        input_feat: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Falls back to direct quantization when AWQ scaling cannot proceed safely."""

        def unwrap(mod):
            """Returns the underlying module when wrapped in `NamedModule`."""

            return mod.module if isinstance(mod, NamedModule) else mod

        named_childs = {
            name: module
            for name, module in state.modules.items()
            if isinstance(unwrap(module), tuple(SUPPORTS_MODULE_TYPES))
        }

        if input_feat is None and any(
            self._module_drq(module) is not None or self._module_osaq(module) is not None
            for module in named_childs.values()
        ):
            input_feat = self._layer_input_features(state)

        log.warning(
            "AWQProcessor: layer %s using fallback quantization (%s).",
            layer_index,
            reason,
        )

        if named_childs:
            self._apply_quant_with_features(named_childs, [], input_feat)
        else:
            log.warning("AWQProcessor: layer %s had no supported modules to quantize.", layer_index)

        self._finalize_quantized_layer(state, fallback_task_names=set(named_childs))

    def _refresh_forward_kwargs_from_cache(self) -> None:
        """Refreshes cached kwargs such as masks and rotary embeddings for AWQ search."""

        cache = getattr(self, "inputs_cache", None)
        if cache is None:
            return

        refreshed: Dict[str, torch.Tensor] = {}

        if getattr(cache, "attention_masks", None):
            mask = cache.attention_masks[-1]
            refreshed["attention_mask"] = mask
        else:
            refreshed["attention_mask"] = None

        rotary = self._get_root_rotary()
        pos_ids_cache = cache.position_ids[-1] if getattr(cache, "position_ids", None) else None
        hidden_cache = None
        if getattr(cache, "layer_inputs", None):
            last_inputs = cache.layer_inputs[-1]
            if last_inputs:
                hidden_cache = last_inputs[0]

        if rotary is not None and hidden_cache is not None:
            x_for_rotary = hidden_cache
            if x_for_rotary.dim() == 2:
                x_for_rotary = x_for_rotary.unsqueeze(0)
            seq_len = x_for_rotary.shape[1] if x_for_rotary.dim() >= 2 else x_for_rotary.shape[0]
            batch = x_for_rotary.shape[0] if x_for_rotary.dim() >= 2 else 1

            rotary = self._get_rotary_for_device(x_for_rotary.device)
            target_device = self._get_rotary_device(rotary, x_for_rotary.device)
            if target_device is not None and x_for_rotary.device != target_device:
                x_for_rotary = x_for_rotary.to(target_device)

            if pos_ids_cache is not None and pos_ids_cache.shape[-1] == seq_len:
                pos_for_rotary = pos_ids_cache.to(x_for_rotary.device)
            else:
                pos_for_rotary = torch.arange(seq_len, device=x_for_rotary.device, dtype=torch.long)
                pos_for_rotary = pos_for_rotary.unsqueeze(0).expand(batch, -1)

            refreshed["position_ids"] = pos_for_rotary
            if rotary is not None:
                try:
                    pe = self._build_position_embeddings(
                        rotary,
                        x_for_rotary,
                        pos_for_rotary,
                        {},
                        None,
                        seq_len,
                    )
                    if pe is not None:
                        refreshed["position_embeddings"] = pe
                except Exception as exc:
                    # Cache refresh can proceed without precomputed rotary embeddings; log for debugging.
                    log.debug(
                        "AWQProcessor: failed to refresh rotary position_embeddings "
                        "(seq_len=%s, device=%s): %s",
                        seq_len,
                        x_for_rotary.device,
                        exc,
                    )
        elif pos_ids_cache is not None:
            refreshed["position_ids"] = pos_ids_cache

        if getattr(cache, "layer_input_kwargs", None):
            latest_kwargs = cache.layer_input_kwargs[-1] or {}
            for key, value in latest_kwargs.items():
                refreshed[key] = value

        self._module_forward_kwargs = refreshed

    def _starved_group_members(
        self,
        layer_names: List[str],
        input_feat: Dict[str, torch.Tensor],
        named_childs: Optional[Dict[str, NamedModule]] = None,
    ) -> List[str]:
        """Returns the scaling-group members that lack enough activations.

        Coverage is evaluated per layer. Summing retained tokens over the
        group's siblings let q/k/v (3x) and gate/up (2x) pass a percentage
        threshold while a lone down_proj fell below it and silently became
        RTN (#4063).

        The members are returned instead of a single verdict because a group
        does not always have to be all-or-nothing. ``_search_best_scale`` reads
        one captured input per group, and a member's own captured rows only
        reach the objective through the replayed block. A member with no (or
        too few) rows therefore contributes nothing to the scale search, yet
        the norm it reads is still divided by ``s``, so its weights must still
        be multiplied by ``s``. Callers fold the scale into these members and
        quantize them with the fallback strategy while the well-covered
        members keep AWQ (#4675).

        Each member's merged fallback policy (a ``dynamic`` override outranks
        the processor-level one) decides its own coverage, so a per-module
        threshold can select the fallback grid (#5820).
        """

        from ..utils.fallback import should_use_fallback

        expected_tokens = getattr(self, "total_calibration_tokens", None) or self._nsamples_total
        expected = float(expected_tokens) if expected_tokens else None
        starved = []
        for name in layer_names:
            feat = input_feat.get(name)
            if feat is None or feat.numel() == 0:
                starved.append(name)
                continue
            fallback = self._fallback_for_member(name, named_childs)
            if should_use_fallback(fallback, float(self._captured_tokens(name, feat)), expected):
                starved.append(name)

        return starved

    def _captured_tokens(self, name: str, feat: torch.Tensor) -> int:
        """Rows of calibration data the scale search would see for one module."""

        feature_stat = self._feature_stats.get(name, {})
        if feature_stat.get("mode") == "token_rows" and "raw_tokens" in feature_stat:
            # Fallback asks "did enough of the calibration corpus route to
            # this module", so compare the raw routed token count against
            # the expected corpus total. Token-row retention is a deliberate
            # sampling bound and must not trigger low-coverage fallback.
            return int(feature_stat["raw_tokens"])
        if "retained_tokens" in feature_stat:
            # Other modes must measure the rows that scale search actually
            # receives. In particular, latest-batch aggregation discards
            # earlier variable-length captures.
            return int(feature_stat["retained_tokens"])
        hidden = feat.shape[-1] if feat.dim() >= 1 else 1
        return feat.numel() // max(hidden, 1)

    def _group_coverage_is_sufficient(
        self,
        layer_names: List[str],
        input_feat: Dict[str, torch.Tensor],
        named_childs: Optional[Dict[str, NamedModule]] = None,
    ) -> bool:
        """Whether the group as a whole has enough routed rows to search with.

        Each member of a routed-expert gate/up group can fall below the
        per-module threshold while the layer still has thousands of routed
        tokens. Only a group with no usable data at all has to fall back
        wholesale (#4675).
        """

        from ..utils.fallback import should_use_fallback

        expected_tokens = getattr(self, "total_calibration_tokens", None) or self._nsamples_total
        expected = float(expected_tokens) if expected_tokens else None
        total = 0.0
        for name in layer_names:
            feat = input_feat.get(name)
            if feat is None or feat.numel() == 0:
                continue
            total += float(self._captured_tokens(name, feat))
        if total <= 0:
            return False
        # Every member's merged policy must accept the group total: a dynamic
        # override that raises one member's threshold also raises this bar.
        return not any(
            should_use_fallback(self._fallback_for_member(name, named_childs), total, expected) for name in layer_names
        )

    def _should_fallback_group(
        self,
        layer_names: List[str],
        input_feat: Dict[str, torch.Tensor],
        named_childs: Optional[Dict[str, NamedModule]] = None,
    ) -> bool:
        """Returns whether any layer in a scaling group lacks enough activations.

        A group shares one scale vector, so a starved member always has to fall
        back. Callers that can fold the scale into the starved member and keep
        AWQ for its siblings use ``_starved_group_members`` instead (#4675).
        """

        return bool(self._starved_group_members(layer_names, input_feat, named_childs))

    def _quantize_layer(self, layer_index: int, state: _AWQLayerState) -> None:
        """Runs the AWQ scaling, clipping, and quantization flow for one layer."""

        if state.quantized:
            return

        layer_module = state.layer_module
        if layer_module is None and state.modules:
            sample_module = next(iter(state.modules.values()))
            layer_path = sample_module.full_name.rsplit(".", 1)[0]
            layer_module, _ = get_module_by_name_prefix(self.gptq_model.model, layer_path)
            state.layer_module = layer_module

        layer_module_ref = state.layer_module

        if layer_module_ref is None:
            raise RuntimeError(f"AWQProcessor: unable to resolve layer module for layer index {layer_index}")

        log.info(
            "AWQProcessor: layer %s tracking %s modules before quantization (subsets processed=%s/%s); first modules=%s",
            layer_index,
            len(state.modules),
            len(state.processed_subsets),
            state.subset_total,
            list(state.modules.keys())[:8],
        )

        input_feat = self._layer_input_features(state)
        self._scale_feature_by_module = {}

        # Filtering MLP modules like Qwen3MoeSparseMoeBlock
        def unwrap(m):
            """Returns the underlying module when wrapped in `NamedModule`."""

            return m.module if isinstance(m, NamedModule) else m

        named_childs = {
            name: module
            for name, module in state.modules.items()
            if isinstance(unwrap(module), tuple(SUPPORTS_MODULE_TYPES))
        }

        missing = [name for name, tensor in input_feat.items() if tensor.numel() == 0]
        if missing:
            # A dynamic override may enable the fallback for exactly the module
            # whose rows are missing; only a module with no fallback policy at
            # all has to abort the layer (#5820).
            unfallbackable = [name for name in missing if self._fallback_for_member(name, named_childs) is None]
            if unfallbackable:
                raise RuntimeError(
                    f"AWQProcessor error: missing activation features for modules {unfallbackable} "
                    f"with fallback disabled."
                )

        module_kwargs_global = dict(self._module_forward_kwargs)
        module_kwargs_global["_awq_feature_kwargs"] = dict(
            getattr(self, "_awq_feature_kwargs", {})
        )

        setattr(self._scale_context, "layer_index", layer_index)
        setattr(self._scale_context, "prev_scale", state.previous_weight_scale)

        module_config = self.gptq_model.awq_get_modules_for_scaling(
            layer_module_ref,
            input_feat,
            module_kwargs_global,
        )

        if not module_config:
            log.warning(
                "AWQProcessor: %s produced no scaling groups for layer %s. "
                "AWQ scale search is disabled for this layer; using plain quantization.",
                type(self.gptq_model).__name__,
                layer_index,
            )
            self._quantize_layer_fallback(
                layer_index,
                state,
                "no AWQ scaling groups were generated",
                input_feat=input_feat,
            )
            return

        sanitized_module_config: List[Dict] = []
        for entry in module_config:
            entry = dict(entry)
            inspect_module = entry.get("module2inspect") or layer_module_ref
            entry_kwargs = entry.get("kwargs") or module_kwargs_global
            entry["kwargs"] = self._sanitize_kwargs(entry_kwargs, inspect_module)
            sanitized_module_config.append(entry)

        verdicts = check_layer(layer_module_ref, sanitized_module_config)
        if verdicts[0].kind == RAISE:
            raise _AWQScaleGroupError(verdicts[0].reason)
        filtered_module_config: List[Dict] = []
        skipped_groups: List[Tuple[List[str], List[str]]] = []
        fallback_names = set()
        for cfg, verdict in zip(sanitized_module_config, verdicts):
            layers_sample = cfg.get("layers") or []

            layer_names = [
                get_op_name(layer_module_ref, layer) if isinstance(layer, torch.nn.Module) else str(layer)
                for layer in layers_sample
            ]
            search_layer_names = layer_names
            # The split below is only sound when the search reads a captured
            # input that is not one of the group's members: routed-expert
            # gate/up groups replay the MoE root capture, and native routing may
            # leave a member unexecuted without the group being broken.
            shared_search_input = cfg.get("_input_feature_name") not in layer_names
            if shared_search_input:
                cfg["_awq_allow_partial_replay"] = True
            if self._group_has_fallback(layer_names, named_childs) and self._should_fallback_group(
                layer_names, input_feat, named_childs
            ):
                starved_names = self._starved_group_members(layer_names, input_feat, named_childs)
                covered_names = [name for name in layer_names if name not in starved_names]
                if not shared_search_input or not starved_names:
                    # A caller-level veto or a dense group: the whole group
                    # still falls back.
                    fallback_names.update(layer_names)
                    continue
                if covered_names:
                    # One starved expert must not send its whole MoE gate/up
                    # group to RTN (#4675). The starved members contribute no
                    # rows to the scale search, but the norm they read is still
                    # divided by the folded scale, so keep them in the fold and
                    # quantize them with the fallback strategy after it.
                    search_layer_names = covered_names
                    fallback_names.update(starved_names)
                    log.warning(
                        "AWQProcessor: layer %s keeps AWQ for %d of %d members of a scaling group; "
                        "%d starved member(s) are scale-folded then plain-quantized: %s",
                        layer_index,
                        len(covered_names),
                        len(layer_names),
                        len(starved_names),
                        starved_names[:6],
                    )
                elif self._group_coverage_is_sufficient(layer_names, input_feat, named_childs):
                    # Every member is individually below the threshold, but the
                    # group as a whole has routed data: search the members that
                    # the replay executes and fold the rest.
                    log.warning(
                        "AWQProcessor: layer %s has no individually-covered member in a "
                        "scaling group, but the group's routed tokens pass the threshold; "
                        "searching the executed members instead of falling back the group",
                        layer_index,
                    )
                else:
                    fallback_names.update(layer_names)
                    continue

            if verdict.kind == DROP:
                log.debug("AWQProcessor: layer %s skipping scaling group due to %s", layer_index, verdict.reason)
                continue

            missing_layers = [name for name in search_layer_names if name not in input_feat]
            if missing_layers:
                skipped_groups.append((layer_names, missing_layers))
                continue
            if search_layer_names is not layer_names:
                covered = set(search_layer_names)
                cfg["_awq_search_layers"] = [
                    layer
                    for layer in layers_sample
                    if (
                        get_op_name(layer_module_ref, layer)
                        if isinstance(layer, nn.Module)
                        else str(layer)
                    ) in covered
                ]
            filtered_module_config.append(cfg)

        if skipped_groups:
            log.debug(
                "AWQProcessor: layer %s skipping %d scaling groups due to missing features (sample=%s)",
                layer_index,
                len(skipped_groups),
                skipped_groups[:3],
            )

        sanitized_module_config = filtered_module_config
        # Siblings such as q/k/v can share one host tensor object, so several names
        # may map to the same id. Keep the first (declaration order) for the
        # telemetry column instead of letting dict order pick one arbitrarily.
        feature_name_by_id: Dict[int, str] = {}
        for name, tensor in input_feat.items():
            feature_name_by_id.setdefault(id(tensor), name)
        for cfg in sanitized_module_config:
            feature_name = cfg.pop("_input_feature_name", None)
            if feature_name not in input_feat:
                feature_name = feature_name_by_id.get(id(cfg.get("inp")))
            if feature_name is None:
                continue
            for layer in cfg.get("layers") or []:
                layer_name = (
                    get_op_name(layer_module_ref, layer)
                    if isinstance(layer, torch.nn.Module)
                    else str(layer)
                )
                self._scale_feature_by_module[layer_name] = feature_name
        if not sanitized_module_config and not fallback_names:
            log.warning(
                "AWQProcessor: no valid scaling groups for layer %s after filtering; falling back to plain quantization.",
                layer_index,
            )
            self._quantize_layer_fallback(
                layer_index,
                state,
                "no scaling group survived filtering",
                input_feat=input_feat,
            )
            return

        sample_groups = []
        for cfg in sanitized_module_config[:3]:
            layers_sample = cfg.get("layers") or []
            layers_names = [get_op_name(layer_module_ref, layer) if isinstance(layer, torch.nn.Module) else str(layer) for layer in layers_sample[:4]]
            sample_groups.append(layers_names)

        log.info(
            "AWQProcessor: layer %s sanitized %d scaling groups; sample=%s",
            layer_index,
            len(sanitized_module_config),
            sample_groups,
        )

        # Non-quantized consumers of a folded norm (MoE router, qwen2
        # `shared_expert_gate`) must receive the same scale, or their output -
        # and therefore the routing - changes. Collect them per fold source.
        consumer_map: Dict[str, List[str]] = {}
        scale_consumers_by_group: List[Optional[List[str]]] = []
        for cfg in sanitized_module_config:
            consumer_names = cfg.pop("_scale_consumers", None)
            scale_consumers_by_group.append(consumer_names)
            if not consumer_names:
                continue
            try:
                prev_op_name = get_op_name(layer_module_ref, cfg.get("prev_op"))
            except ValueError:
                continue
            consumer_map.setdefault(prev_op_name, [])
            for consumer_name in consumer_names:
                if consumer_name not in consumer_map[prev_op_name]:
                    consumer_map[prev_op_name].append(consumer_name)

        scales_list = []
        for layer, scale_consumers in zip(sanitized_module_config, scale_consumers_by_group):
            search_layers = layer.pop("_awq_search_layers", None)
            allow_partial_replay = bool(layer.pop("_awq_allow_partial_replay", False))
            allow_outside_fold = bool(layer.pop("_awq_allow_outside_fold", False))
            call_kwargs = dict(layer)
            if search_layers is not None:
                # Search with the covered members only; fold into every member.
                call_kwargs["fold_layers"] = layer["layers"]
                call_kwargs["layers"] = search_layers
            try:
                scales_list.append(self._search_best_scale(
                    layer_module_ref,
                    named_childs=named_childs,
                    scale_consumers=scale_consumers,
                    allow_partial_replay=allow_partial_replay,
                    allow_outside_fold=allow_outside_fold,
                    **call_kwargs,
                ))
            except _AWQScaleGroupError as exc:
                layer_names = [get_op_name(layer_module_ref, target) for target in layer["layers"]]
                if not self._group_has_fallback(layer_names, named_childs):
                    raise
                fallback_names.update(layer_names)
                log.warning(
                    "AWQProcessor: layer %s using configured plain-quantization fallback for %s: %s",
                    layer_index, layer_names, exc,
                )

        try:
            apply_scale(
                layer_module_ref,
                scales_list,
                input_feat_dict=input_feat,
                consumer_map=consumer_map,
            )
        except RuntimeError as exc:
            debug_entries = []
            for prev_op_name, layer_names, scales, _loss in scales_list:
                entry = {"prev": prev_op_name, "prev_shape": None, "layer_shapes": [], "scale_elems": None}
                try:
                    prev_module = get_op_by_name(layer_module_ref, prev_op_name)
                except Exception:
                    prev_module = None
                weight = getattr(prev_module, "weight", None) if prev_module is not None else None
                if isinstance(weight, torch.Tensor):
                    entry["prev_shape"] = tuple(weight.shape)
                elif prev_module is None:
                    entry["prev_shape"] = "missing"
                else:
                    entry["prev_shape"] = f"{type(prev_module).__name__} (no weight)"

                layer_shapes = []
                for lname in layer_names:
                    try:
                        layer_module = get_op_by_name(layer_module_ref, lname)
                    except Exception:
                        layer_shapes.append((lname, "missing"))
                        continue
                    weight = getattr(layer_module, "weight", None)
                    if isinstance(weight, torch.Tensor):
                        layer_shapes.append((lname, tuple(weight.shape)))
                    else:
                        layer_shapes.append((lname, f"{type(layer_module).__name__} (no weight)"))
                entry["layer_shapes"] = layer_shapes
                if hasattr(scales, "numel"):
                    try:
                        entry["scale_elems"] = int(scales.numel())
                    except Exception:
                        entry["scale_elems"] = "unknown"
                debug_entries.append(entry)

            log.error(
                "AWQProcessor: apply_scale failed at layer %s with %s. Shape summary (first 5 groups): %s",
                layer_index,
                exc,
                debug_entries[:5],
            )
            raise
        scales_list = append_str_prefix(
            scales_list,
            get_op_name(self.model, layer_module_ref) + ".",
        )

        staged_teacher = None
        staged_gsq = getattr(self.qcfg, "gsq_training", None)
        if staged_gsq is not None and staged_gsq.enabled:
            from .gsq_training_awq import capture_awq_staged_teacher

            plan = _model_module_plan(self.gptq_model)
            projections = tuple(
                name for name, named in named_childs.items()
                if plan is None or plan.roles(name)
            )
            staged_teacher = capture_awq_staged_teacher(
                self, layer_module_ref, named_childs, fallback_names, projections=projections,
            )

        if self.apply_clip:
            clip_list = self._search_best_clip(
                layer_module_ref,
                {name: named for name, named in named_childs.items() if name not in fallback_names},
                input_feat,
            )
            apply_clip(layer_module_ref, clip_list)
            clip_list = append_str_prefix(
                clip_list,
                get_op_name(self.model, layer_module_ref) + ".",
            )

        fallback_named_childs = {
            n: named_childs[n]
            for n in fallback_names
            if n in named_childs
        }

        # A projection with no captured rows still quantizes plainly; the clip
        # search skips it because it has no calibration row to clip against.
        named_childs = {name: named for name, named in named_childs.items() if name not in fallback_names}

        self._apply_quant_with_features(named_childs, scales_list, input_feat)

        if staged_teacher is not None:
            from .gsq_training_awq import refine_awq_staged_layer

            refine_awq_staged_layer(self, staged_teacher, named_childs, layer_index=layer_index)

        if fallback_named_childs:
            log.warning(
                "AWQProcessor: layer %s fallback quant %d modules: %s",
                layer_index,
                len(fallback_named_childs),
                list(fallback_named_childs)[:6],
            )
            self._apply_quant_with_features(fallback_named_childs, [], input_feat)

        self._finalize_quantized_layer(state, fallback_task_names=set(named_childs))

    def _replay_moe_routing_override(self) -> Optional[int]:
        """Resolve the MoE top-k override that produced the captured features.

        Calibration forwards run through ``ForwardExecutor``, which applies
        ``ModuleLooper.MoERoutingOverrideContext`` when the user configured
        ``MoEConfig(routing=ExpertsRoutingOverride(...))``. AWQ then replays
        ``module2inspect`` directly instead of going through the forward
        executor. Without re-entering the same override the replay routes with
        the model's native top-k, so experts that only ran because of the
        override are missing from the reference output and the coverage guard
        rejects the complete group (#4151).

        The resolution mirrors ``ModuleLooper``: an override only applies to
        models that declare ``dynamic_expert_index`` and a scalar expert count.
        """

        gptq_model = getattr(self, "gptq_model", None)
        if gptq_model is None or not getattr(gptq_model, "dynamic_expert_index", None):
            return None
        get_num_experts = getattr(gptq_model, "get_num_experts", None)
        model_config = getattr(getattr(gptq_model, "model", None), "config", None)
        resolver = getattr(self.qcfg, "moe_routing_override", None)
        if not callable(get_num_experts) or model_config is None or not callable(resolver):
            return None
        num_experts = get_num_experts(model_config)
        if num_experts is None:
            return None
        return resolver(num_experts)

    @contextmanager
    def _moe_replay_routing(
            self,
            module: nn.Module,
            module2inspect: Optional[nn.Module] = None,
            replay_targets=(),
            all_experts: bool = True,
    ):
        """Run a replay with the same MoE routing that captured its features.

        ``all_experts`` re-enters the bypass lifecycle so the reference pass can
        observe every member of a routed scale group (#4223). Candidate scale
        replays do not read that observation and discard the wrapper's output,
        so they pass ``False`` and keep native routing plus the top-k override
        instead of running every expert on all tokens for every candidate.
        """

        with ExitStack() as stack:
            override = self._replay_moe_routing_override()
            if override:
                state = set_moe_topk(module, override)
                stack.callback(restore_moe_topk, state)

            if all_experts:
                bypass = self._moe_bypass_replay(module, module2inspect)
                if bypass is not None:
                    hooks, moe_block, experts_module = bypass
                    stack.enter_context(
                        self._all_experts_replay_forward(
                            hooks, moe_block, experts_module, replay_targets,
                        )
                    )
            yield

    def _moe_bypass_replay(self, module: nn.Module, module2inspect: Optional[nn.Module]):
        """Resolve the all-experts replay scaffolding for a bypass-mode MoE layer.

        ``MoEConfig(routing=ExpertsRoutingBypass())`` makes ``ForwardExecutor``
        enter ``ModuleLooper.MoELifecycleContext``, which feeds the block input
        to every expert before the routed forward. AWQ replays ``module2inspect``
        directly, so without re-entering that lifecycle only the natively routed
        experts execute and the coverage guard rejects the whole group (#4223).
        """

        if module2inspect is None or module2inspect is module:
            return None
        routing_bypass = getattr(self.qcfg, "moe_routing_bypass", None)
        if not callable(routing_bypass) or not routing_bypass():
            return None
        gptq_model = getattr(self, "gptq_model", None)
        if gptq_model is None:
            return None
        hooks = getattr(gptq_model, "moe_lifecycle_hooks", None)
        if hooks is None:
            return None
        try:
            moe_block = hooks.get_moe_block_for_subset(module, gptq_model)
        except Exception:
            return None
        if moe_block is None:
            return None
        # The replay boundary must contain the MoE block that owns the experts.
        if not any(child is moe_block for child in module2inspect.modules()):
            return None
        experts_module = hooks.get_experts_module(moe_block, gptq_model)
        if experts_module is None or not hasattr(experts_module, "__iter__"):
            return None
        return hooks, moe_block, experts_module

    @contextmanager
    def _all_experts_replay_forward(
            self,
            hooks,
            moe_block: nn.Module,
            experts_module,
            replay_targets,
    ):
        """Feed every replayed expert the block input, like the bypass lifecycle.

        The wrapper mirrors ``ExpertProjectionMoELifecycleHooks.forward_to_all_experts``:
        each expert in the scale group runs on the block input, then the original
        (natively routed) forward produces the output the loss compares against.
        """

        targets = {id(target) for _name, target in replay_targets}
        gate_name = getattr(hooks, "gate_proj_name", None)
        up_name = getattr(hooks, "up_proj_name", None)
        down_name = getattr(hooks, "down_proj_name", None)
        if not targets or not gate_name or not up_name:
            yield
            return

        experts = []
        for expert in experts_module:
            gate = getattr(expert, gate_name, None)
            up = getattr(expert, up_name, None)
            down = getattr(expert, down_name, None) if down_name else None
            if (
                id(gate) in targets
                or id(up) in targets
                or (down is not None and id(down) in targets)
            ):
                experts.append((expert, gate, up, down))
        if not experts:
            yield
            return

        original_forward = moe_block.forward
        # Same lifecycle rule as `MoELifecycleContext` (#5520): only write an instance
        # attribute back if the block had one. Restoring an inherited `forward` with a
        # bound method leaves moe_block -> __dict__ -> bound method -> moe_block behind.
        forward_was_instance_attr = "forward" in vars(moe_block)

        # Keep the block's real signature visible. `inspect.signature` follows
        # `__wrapped__`, so the replay machinery still sees e.g.
        # `OlmoeSparseMoeBlock.forward(hidden_states)` instead of this
        # catch-all. Without it, `_forward_accepts_var_kwargs` classifies the
        # MoE block like Hymba's real `**kwargs` block and `_sanitize_kwargs` /
        # `_prepare_module_forward` hand it layer kwargs it never accepted
        # (#5095).
        @functools.wraps(original_forward)
        def all_experts_forward(hidden_states, **kwargs):
            if hidden_states.dim() == 3:
                hidden_states_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            else:
                hidden_states_2d = hidden_states
            for expert, gate, up, down in experts:
                gate_ref = gate if gate is not None and id(gate) in targets else None
                up_ref = up if up is not None and id(up) in targets else None
                down_ref = down if down is not None and id(down) in targets else None
                if gate_ref is None and up_ref is None and down_ref is None:
                    continue
                anchor = gate_ref if gate_ref is not None else up_ref
                if anchor is None:
                    anchor = down_ref if down_ref is not None else expert
                expert_device = get_device(anchor)
                expert_input = move_to(hidden_states_2d, expert_device)
                gate_out = gate_ref(expert_input) if gate_ref is not None else None
                up_out = up_ref(expert_input) if up_ref is not None else None
                if down_ref is not None:
                    if gate_out is None and gate is not None:
                        gate_out = gate(expert_input)
                    if up_out is None and up is not None:
                        up_out = up(expert_input)
                    if gate_out is not None and up_out is not None:
                        intermediate = hooks.apply_expert_activation(
                            experts_module=experts_module,
                            expert=expert,
                            gate_out=gate_out,
                            up_out=up_out,
                        )
                        down_ref(intermediate)
                        del intermediate
                del gate_out, up_out, expert_input
            # The wrapper's `**kwargs` exists only to stay call-compatible with
            # the replay caller; it must not widen the original block's
            # contract. Forward just the keywords that block declares.
            return safe_kwargs_call(original_forward, hidden_states, kwargs=kwargs)

        moe_block.forward = all_experts_forward
        try:
            yield
        finally:
            if forward_was_instance_attr:
                moe_block.forward = original_forward
            else:
                vars(moe_block).pop("forward", None)

    @torch.inference_mode()
    def _search_best_scale(
            self,
            module,
            prev_op,
            layers: List[nn.Linear],
            inp: torch.Tensor,
            module2inspect=None,
            kwargs={},
            bits: Optional[int] = None,
            scale_consumers: Optional[List[str]] = None,
            fold_layers: Optional[List[nn.Linear]] = None,
            allow_partial_replay: bool = False,
            allow_outside_fold: bool = False,
            named_childs: Optional[Dict[str, NamedModule]] = None,
    ):
        """Searches the best per-channel AWQ scale for a module group.

        Unless explicitly overridden by ``bits``, evaluate each member at its
        own configured width, even though the group shares one channel scale.
        ``scale_consumers`` names the non-quantized modules that read the same
        normed input (MoE router, ``shared_expert_gate``). Search replays the
        original input with ``Q(W * s) / s`` weights, so these consumers stay
        unchanged until the final fold compensates the scaled source.

        ``fold_layers`` names every member that must receive the folded scale
        even though only ``layers`` is scored. Starved members of a MoE gate/up
        group are folded but excluded from the search (#4675): they have no
        rows in the objective, yet the norm they read is still divided by
        ``s``, so their weights must still be multiplied by it.

        ``allow_partial_replay`` permits a member to be missing from the
        reference replay. Routed-expert groups set it because native routing
        only executes the experts it selects; a dense group keeps failing
        closed, since a member that does not run there is a broken replay.
        """

        if module2inspect is None:
            assert len(layers) == 1
            module2inspect = layers[0]

        # Every member that must receive the folded scale, including members the
        # search drops below. Defaults to the searched members themselves.
        fold_layers = list(fold_layers) if fold_layers is not None else list(layers)
        verdict, replay_targets = check_replay(
            module, prev_op, layers, inp, module2inspect, scale_consumers,
            fold_layers=fold_layers, span_roots=allow_outside_fold,
        )
        if verdict.kind != OK:
            raise _AWQScaleGroupError(verdict.reason)
        kwargs = dict(kwargs)
        if "use_cache" in kwargs:
            kwargs.pop("use_cache")

        # Keep AWQ scale search on the low-memory path by default. Disabling this
        # restores the legacy eager behavior that materializes full activations on
        # the module device before loss evaluation.
        use_chunked_scale_search = getattr(self.qcfg, "scale_search_chunked_activations", True)

        # [STEP 1]: Compute per-channel mean of normalised weights
        # Stream across each Linear instead of concatenating all weights at once. This mirrors the
        # previous cat()+view pipeline while keeping peak memory low: for every group we normalise
        # |w| by its per-group max so the values land on a [0, 1] scale, then accumulate the totals
        # per output channel so the mean can be computed without allocating the combined tensor.
        #
        # The layer's named-child map already carries every member's model-level
        # name. Resolve one snapshot per member here instead of asking the
        # identity lookup for the name four times; that lookup walked the whole
        # model tree and the layer subtree for each option (#5792).
        full_names = {
            id(named.module if isinstance(named, NamedModule) else named): (
                getattr(named, "full_name", None) or name
            )
            for name, named in (named_childs or {}).items()
        }

        def member_name(member):
            return full_names.get(id(member)) or self._full_module_name(module, member)

        def resolve_members(members):
            names = [member_name(member) for member in members]
            resolved = [
                self.qcfg.resolve_module_config(name) if name is not None else None
                for name in names
            ]
            sizes = [
                self._module_group_size(name, resolved_cfg=cfg)
                for name, cfg in zip(names, resolved)
            ]
            member_formats = [
                self._module_format(name, resolved_cfg=cfg)
                for name, cfg in zip(names, resolved)
            ]
            return names, resolved, sizes, member_formats

        member_names, resolved_cfgs, group_sizes, formats = resolve_members(layers)
        default_format = self._module_format(None)
        w_mean = weight_mean([layer.weight for layer in layers], group_sizes)

        # [STEP 2]: Compute per-channel mean of the input activation with chunking
        # Stream directly on the source device to avoid creating full CPU copies while still enforcing
        # a predictable memory bound derived from max_chunk_memory. Flatten the capture once (a view
        # when it is contiguous) and take the magnitude per chunk: an activation-sized ``abs()``
        # bound to this frame would stay live through the FP reference and every candidate replay
        # (#5765).
        num_channels = inp.shape[-1]
        # The chunk size follows the available memory budget (default 1 GiB);
        # the helper materializes the magnitude for one chunk at a time.
        chunk_rows = int(self.max_chunk_memory // (torch.float32.itemsize * num_channels))
        x_mean = activation_mean(inp, chunk_rows)

        # [STEP 3]: Compute output of module
        module_kwargs = self._sanitize_kwargs(kwargs, module2inspect)
        global_kwargs = getattr(self, "_module_forward_kwargs", {})
        global_allowed_kwargs = self._sanitize_kwargs(global_kwargs, module2inspect)
        for key, value in global_allowed_kwargs.items():
            module_kwargs.setdefault(key, value)
        module_kwargs = self._align_module_kwargs_to_input(inp, module_kwargs)
        replay_batch_size = self._scale_search_replay_batch_size(inp)
        prepared_forward = None

        observed = set()
        handles = []

        def record_target(target, _args):
            observed.add(id(target))

        # Both the reference and candidate replays must route like the capture
        # did. Otherwise an all-expert override captures every expert but the
        # replay executes native top-k only, and the coverage guard below
        # rejects the otherwise complete group (#4151).
        with self._moe_replay_routing(module, module2inspect, replay_targets):
            try:
                for _name, target in replay_targets:
                    handles.append(target.register_forward_pre_hook(record_target))
                if use_chunked_scale_search:
                    # Resolve the device placement and rotary scaffolding once. Both the FP
                    # reference and every candidate-scale replay reuse this prepared forward.
                    prepared_x, prepared_kwargs = self._prepare_module_forward(inp, module2inspect, module_kwargs)
                    prepared_forward = (prepared_x, prepared_kwargs)

                    fp16_output = self._build_chunked_reference_outputs(
                        prepared_x,
                        module2inspect,
                        prepared_kwargs,
                        replay_batch_size,
                    )
                else:
                    # Legacy path: run the full forward eagerly on the module device and keep
                    # the dense activation tensor for the later reconstruction-loss pass.
                    inp = inp.to(next(module2inspect.parameters()).device)
                    with ctx(torch.inference_mode()):
                        fp16_output = self._module_forward(inp, module2inspect, module_kwargs)
            except RuntimeError as exc:
                # A replay whose packed geometry does not fit the module (GPT-Neo's
                # fixed causal buffer, a stale mask, a squeezed batch) raises from
                # inside the block. Report it as a scale-group failure so the
                # configured fallback applies instead of aborting `quantize()`.
                if not _is_replay_geometry_error(exc):
                    raise
                raise _AWQScaleGroupError(
                    f"AWQ: replaying {type(module2inspect).__name__} with the packed "
                    f"token rows failed: {exc}"
                ) from exc
            finally:
                for handle in handles:
                    handle.remove()
            unobserved = [name for name, target in replay_targets if id(target) not in observed]
            if unobserved:
                # Native routing only executes the experts it routes to. The
                # replay input is one captured tensor, so an expert that the
                # corpus routed to can still be unrouted in this sample and
                # never run (#4675). Score the members that did run and keep the
                # rest in the fold: their weights are still multiplied by ``s``
                # because the norm they read is divided by it.
                if not allow_partial_replay:
                    raise _AWQScaleGroupError(
                        f"AWQ: reference replay did not execute targets {unobserved}; "
                        "the scale objective would not score the complete group."
                    )
                executed = {id(target) for _name, target in replay_targets if id(target) in observed}
                executed_layers = [layer for layer in layers if id(layer) in executed]
                if not executed_layers:
                    raise _AWQScaleGroupError(
                        f"AWQ: reference replay did not execute targets {unobserved}; "
                        "the scale objective would not score the complete group."
                    )
                log.warning(
                    "AWQProcessor: reference replay did not execute %d of %d scaling-group targets "
                    "(%s); scoring only the executed members. Every member still receives the folded "
                    "scale (#4675).",
                    len(unobserved),
                    len(layers),
                    unobserved[:6],
                )
                layers = executed_layers
                member_names, resolved_cfgs, group_sizes, formats = resolve_members(layers)
                w_mean = weight_mean([layer.weight for layer in layers], group_sizes)

        # [STEP 4]: Compute loss
        best_scale_kwargs = {
            "replay_batch_size": replay_batch_size,
            "prepared_forward": prepared_forward,
            "bits": (
                [
                    self._module_bits(name, resolved_cfg=cfg)
                    for name, cfg in zip(member_names, resolved_cfgs)
                ]
                if bits is None
                else bits
            ),
            "group_sizes": group_sizes,
            "syms": [
                self._module_sym(name, resolved_cfg=cfg)
                for name, cfg in zip(member_names, resolved_cfgs)
            ],
        }
        if any(module_format != default_format for module_format in formats):
            best_scale_kwargs["formats"] = formats

        # The candidate grid only reads the native routed output, so skip the
        # all-experts observation wrapper and keep the top-k override.
        with self._moe_replay_routing(
                module, module2inspect, replay_targets, all_experts=False,
        ):
            best_scales, loss = self._compute_best_scale(
                inp,
                w_mean,
                x_mean,
                module2inspect,
                layers,
                fp16_output,
                module_kwargs,
                **best_scale_kwargs,
            )

        return (
            get_op_name(module, prev_op),
            tuple([get_op_name(module, m) for m in (fold_layers or layers)]),
            best_scales,
            loss
        )

    @torch.inference_mode()
    def _search_best_clip(self, layer, named_linears, input_feat):
        """Searches per-layer clipping thresholds for AWQ-eligible linears."""

        clip_list = []
        plan = _model_module_plan(self.gptq_model)

        for name in named_linears:
            # due to qk bmm, it is hard to clip precisely
            if _clip_search_skips(name, plan):
                continue

            features = input_feat.get(name)
            if features is None or features.numel() == 0:
                # No calibration sample reached this projection: a subset
                # early-stop used to starve a sibling (#4679), and a
                # featureless layer or a dynamically excluded reader leaves
                # the key absent. Clip search needs at least one token row;
                # leave the module unclipped instead of reshaping an empty
                # tensor or raising for a missing key. The caller still
                # quantizes it, so this warning is the user-visible
                # low-coverage signal.
                log.warn(
                    "AWQ: module `%s` received no calibration samples; skipping clip search.",
                    name,
                )
                continue

            named = named_linears[name]
            linear = named.module if isinstance(named, NamedModule) else named
            original_device = get_device(linear)
            target_device = _resolve_module_exec_device(linear)
            move_to(linear, device=target_device)

            # The caller already knows each projection's model-level name
            # (``NamedModule.full_name``). Resolving it again walked the whole
            # model tree and the layer subtree for every option (#5792). Only
            # an unnamed caller falls back to the identity lookup.
            module_name = (
                getattr(named, "full_name", None)
                if isinstance(named, NamedModule)
                else None
            )
            if module_name is None:
                module_name = self._full_module_name(layer, linear)

            # The clip grid is sized from the resolved projection's MSE
            # snapshot, not the top-level default: a dynamic rule may lower
            # the workspace for one large projection (or raise it for a shape
            # where larger tiles are faster). ``_normalize_mse`` keeps the
            # inherited top-level budget when the rule omits it and preserves
            # an explicit zero override (#5791).
            resolved_cfg = (
                self.qcfg.resolve_module_config(module_name)
                if module_name is not None
                else None
            )
            mse = _normalize_mse(
                resolved_cfg.get("mse", None) if resolved_cfg is not None else None,
                base=self.qcfg.mse,
            )

            # One resolved snapshot feeds every option so a dynamic rule cannot
            # be matched at a different time for bits, group size, format, or
            # symmetry.
            max_val = self._compute_best_clip(
                linear.weight,
                features,
                bits=self._module_bits(module_name, resolved_cfg=resolved_cfg),
                group_size=self._module_group_size(module_name, resolved_cfg=resolved_cfg),
                format=self._module_format(module_name, resolved_cfg=resolved_cfg),
                sym=self._module_sym(module_name, resolved_cfg=resolved_cfg),
                clip_grid_budget=mse.clip_grid_budget,
            )
            clip_list.append((name, max_val))
            move_to(linear, device=original_device)

        return clip_list

    @torch.inference_mode()
    def _compute_best_clip(
            self,
            w: torch.Tensor,
            input_feat: torch.Tensor,
            n_grid=20,
            max_shrink=0.5,
            n_sample_token=512,
            bits: Optional[int] = None,
            group_size: Optional[int] = None,
            format: Optional[FORMAT] = None,
            sym: Optional[bool] = None,
            clip_grid_budget: Optional[Union[int, str]] = None,
    ):
        """Finds the clipping bound that minimizes reconstruction error for a weight tensor.

        ``bits`` is the width this module will be packed at; the clip grid must
        minimise the error of *that* quantizer, not of the global default.
        """

        if w.dim() != 2:
            raise ValueError(
                "AWQ clipping expects a 2-D weight tensor, "
                f"got shape {tuple(w.shape)}"
            )
        if input_feat.numel() == 0:
            raise ValueError(
                "AWQ clipping needs at least one calibration token row; "
                "this module received no calibration samples."
            )
        org_w_shape = w.shape
        # w           [co, ci]      -> [co, 1, n_group, group size]
        # input_feat  [n_token, ci] -> [1, n_token, n_group, group size]
        sym = self.qcfg.sym if sym is None else bool(sym)
        configured_group_size = (
            self.qcfg.group_size if group_size is None else group_size
        )
        group_size = (
            configured_group_size
            if configured_group_size > 0
            else org_w_shape[1]
        )
        input_feat = input_feat.view(-1, input_feat.shape[-1])
        input_feat = input_feat.reshape(1, input_feat.shape[0], -1, group_size)

        if n_sample_token <= 0:
            raise ValueError("AWQ clip search requires a positive token budget.")
        token_rows = input_feat.shape[1]
        step_size = max(1, token_rows // n_sample_token)
        if (token_rows + step_size - 1) // step_size <= n_sample_token:
            input_feat = input_feat[:, ::step_size]
        else:
            # The old stride exceeds the cap. Spread the exact sample across
            # the capture, including both endpoints when selecting multiple rows.
            indices = torch.arange(n_sample_token, device=input_feat.device)
            indices = indices * (token_rows - 1) // max(n_sample_token - 1, 1)
            input_feat = input_feat.index_select(1, indices)

        w = w.reshape(org_w_shape[0], 1, -1, group_size)

        # Clip search owns a tile size, not a second module-shape predicate. The
        # packer admits any width divisible by its own packing factor, so a
        # partial final tile must be searched instead of rejected (#4474).
        oc_batch_size = 256 if org_w_shape[0] % 256 == 0 else 64  # prevent OOM
        oc_batch_size = min(oc_batch_size, org_w_shape[0])
        w_all = w
        best_max_val_all = []
        device = w_all.device
        n_group, group_w = w_all.shape[2], w_all.shape[3]
        n_tokens = input_feat.shape[1]
        steps = int(max_shrink * n_grid)
        # Score in FP32 for a half-precision checkpoint. The dot product, the
        # residual, the square and the mean all happen before the comparison,
        # and in FP16 several distinct positive losses round to the same value
        # (usually zero), so the first-minimum tie break keeps an arbitrarily
        # early grid step (#5752). Only the score is widened: the clamped
        # weights, the quantized candidates and the stored bounds keep the
        # checkpoint dtype.
        score_dtype = (
            torch.float32
            if w_all.dtype in (torch.float16, torch.bfloat16)
            else w_all.dtype
        )
        if score_dtype == torch.float32:
            # Keep the product, residual and token reduction below FP32's
            # range on the ordinary lane. BF16/FP32 operands can individually
            # be finite while their products or squared errors overflow.
            score_limits = torch.finfo(score_dtype)
            product_limit = math.sqrt(score_limits.max / n_tokens) / (4 * group_w)
            dtype_product = float(torch.finfo(w_all.dtype).max) * float(torch.finfo(input_feat.dtype).max)
            if dtype_product > product_limit:
                # Each group ranks its candidates independently. A large
                # activation in one group cannot protect small scores elsewhere.
                peak_weight = _awq_abs_amax_last_dim(w_all.detach()).float()
                peak_input = _awq_abs_amax_tokens(input_feat.detach()).to(device=device, dtype=torch.float32)
                peak_product = peak_weight * peak_input
                # Keep headroom for a residual substantially smaller than its
                # dot product before squaring it. Exactly zero groups have no
                # ranking to preserve.
                product_floor = math.sqrt(score_limits.tiny) / score_limits.eps
                small = (peak_weight > 0) & (peak_input > 0) & (peak_product < product_floor)
                if bool((small | (peak_product > product_limit)).any()):
                    score_dtype = torch.float64
                    if device.type == "mps":
                        # MPS cannot allocate FP64 scoring scratch.
                        w_all = w_all.to("cpu")
                        device = w_all.device
        input_feat = input_feat.to(device=device, dtype=score_dtype)

        # Batch the shrink candidates so each grid step no longer launches its
        # own clamp/quantize/error kernel chain. Candidate order and the
        # first-minimum tie break below are identical to stepping through the
        # shrink factors one at a time.
        factors = torch.tensor(
            [1 - i_s / n_grid for i_s in range(steps)],
            dtype=torch.float32 if w_all.dtype in (torch.float16, torch.bfloat16) else w_all.dtype,
            device=device,
        )
        elem_size = torch.empty((), dtype=torch.result_type(input_feat, w_all)).element_size()
        # Three workspaces are capped independently at `budget`: the per-
        # candidate clamped+quantized pair, the full-token error input
        # `cur_out`, and each (cand, co, token, group, group_w) product slice.
        # On CPU a large transient only evicts the L3-resident working set the
        # sequential loop enjoyed, so the CPU default stays small; on GPU the
        # larger chunk amortizes launches and feeds the wide memory bus.
        mse_cfg = getattr(self.qcfg, "mse", None)
        if clip_grid_budget is None and isinstance(mse_cfg, MSEConfig):
            # Direct callers that do not resolve a per-module snapshot keep the
            # previous top-level behavior.
            clip_grid_budget = mse_cfg.clip_grid_budget
        budget = MSEConfig.resolve_budget_bytes(clip_grid_budget, device)
        # The caching allocator refuses to serve a sub-cap request from a free
        # block at or above `max_split_size`, so a workspace sized just under
        # the cap (the 256 MiB GPU default) maps one new segment per module:
        # MoE layers grew reserved VRAM by ~256 MiB per expert projection while
        # allocated memory stayed flat. Staying below the cap keeps every
        # segment splittable, so the next module reuses it. This only changes
        # chunk sizes; each candidate is still reduced over the same axes, so
        # the clip search results are bitwise unchanged.
        budget = clamp_budget_below_allocator_split(budget)
        row_elems = oc_batch_size * n_group * group_w
        out_elems = oc_batch_size * n_tokens * n_group
        cand_chunk = max(
            1,
            min(
                steps,
                budget // max(2 * row_elems * elem_size, 1),
                budget // max(out_elems * elem_size, 1),
            ),
        )
        token_chunk = max(
            1, min(n_tokens, budget // max(cand_chunk * row_elems * elem_size, 1))
        )

        out_dtype = torch.result_type(input_feat, w_all)
        # Every candidate clamps the original weights. One range check proves
        # its extrema, affine span and largest finite grid endpoint all have
        # headroom, including metadata rounding at the input dtype.
        range_is_safe = (
            not sym
            and bool(_awq_abs_amax_tiled(w_all.detach()) <= torch.finfo(w_all.dtype).max / 4)
        )

        def alloc_scratch(rows):
            clamp = torch.empty(
                (cand_chunk, rows, 1, n_group, group_w), dtype=w_all.dtype, device=device
            )
            return (
                clamp,
                torch.empty_like(clamp),
                torch.empty(
                    (cand_chunk, rows, n_tokens, n_group),
                    dtype=out_dtype,
                    device=device,
                ),
            )

        # One workspace set serves every full tile. Allocating inside the loop
        # left the previous tile's buffers alive through the `prod`/`clamp`/
        # `quant`/`cur_out` views while the next set was created, so the peak
        # carried two sets and every AWQ run paid +52-62% (#4682).
        full_scratch_clamp, full_scratch_quant, full_scratch_out = alloc_scratch(oc_batch_size)
        full_org_out = torch.empty_like(full_scratch_out[0])
        full_scratch_prod = torch.empty(
            (cand_chunk, oc_batch_size, token_chunk, n_group, group_w),
            dtype=full_scratch_out.dtype,
            device=device,
        )

        def tail_view(workspace, rows):
            candidates, full_rows, *rest = workspace.shape
            elements = workspace.numel() // full_rows * rows
            return workspace.view(-1)[:elements].view(candidates, rows, *rest)

        for i_b in range(0, org_w_shape[0], oc_batch_size):
            # A row slice across candidates is noncontiguous and can break the
            # quantization write-through. Reinterpret a contiguous storage
            # prefix at the tail geometry instead.
            w = w_all[i_b: i_b + oc_batch_size]
            co = w.shape[0]
            if co == oc_batch_size:
                scratch_clamp = full_scratch_clamp
                scratch_quant = full_scratch_quant
                scratch_out = full_scratch_out
                org_out = full_org_out
                scratch_prod = full_scratch_prod
            else:
                scratch_clamp = tail_view(full_scratch_clamp, co)
                scratch_quant = tail_view(full_scratch_quant, co)
                scratch_out = tail_view(full_scratch_out, co)
                org_out = full_org_out[:co]
                scratch_prod = tail_view(full_scratch_prod, co)

            org_max_val = w.abs().amax(dim=-1, keepdim=True)  # [co_batch, 1, n_group, 1]

            # Multiply by an explicit FP32 factor tensor and round once to the
            # weight dtype. A Python scalar can be narrowed to the weight dtype
            # before the multiply on some backends (HIP), changing the bound.
            cand_max_val = (
                org_max_val.unsqueeze(0) * factors.view(-1, 1, 1, 1, 1)
            ).to(w_all.dtype)

            # Keep the pristine bound as the initial candidate. The previous loop
            # compared against an FP16 `1e9` sentinel, which overflows to `+inf`, so
            # an all-NaN/all-infinite grid retained `org_max_val`. Stacking the
            # errors and selecting once preserves that behavior while replacing two
            # `where` launches per grid step with one `argmin` per output batch.
            # The sentinel follows the score dtype, not the weight dtype: an
            # FP16 ``inf`` beside FP32 candidate errors would fail the concat.
            err_chunks = [
                torch.full(
                    org_max_val.shape, float("inf"), dtype=out_dtype, device=device
                ).unsqueeze(0)
            ]
            max_val_chunks = [org_max_val.unsqueeze(0)]

            for t0 in range(0, n_tokens, token_chunk):
                t1 = min(t0 + token_chunk, n_tokens)
                prod = scratch_prod[0, :co, : t1 - t0]
                torch.mul(input_feat[:, t0:t1], w, out=prod)
                torch.sum(prod, dim=-1, out=org_out[:co, t0:t1])

            for s0 in range(0, steps, cand_chunk):
                tc = min(cand_chunk, steps - s0)
                max_val = cand_max_val[s0:s0 + tc]  # [tc, co_batch, 1, n_group, 1]
                clamp_slice = scratch_clamp[:tc, :co]
                quant_slice = scratch_quant[:tc, :co]
                torch.clamp(w.unsqueeze(0), -max_val, max_val, out=clamp_slice)
                # `clamp(w, -max_val, max_val)` bounds every group by `max_val`, so the
                # symmetric magnitude the quantizer needs is `min(|w|.amax(), max_val)`.
                # `org_max_val` is `|w|.amax()` and `max_val` is it scaled by a factor in
                # `[0.5, 1]`, so the minimum is `max_val` itself: passing it straight
                # through drops a kernel and a buffer per grid step without changing a
                # single value.
                # Flatten the candidate axis into the batch axis: the per-row
                # stats inside `_pseudo_quantize_tensor_into` then reduce over
                # the same `group_size` (or whole-row) axis as the per-step
                # calls did, and `abs_max` flattens in the same order.
                quantize_kwargs = {
                    "abs_max": max_val,
                    "bits": bits,
                    "group_size": configured_group_size,
                    "sym": sym,
                }
                if format is not None and format != self._module_format(None):
                    quantize_kwargs["format"] = format
                if range_is_safe:
                    quantize_kwargs["range_is_safe"] = True
                self._pseudo_quantize_tensor_into(
                    clamp_slice.reshape(-1, 1, n_group, group_w),
                    quant_slice.reshape(-1, 1, n_group, group_w),
                    **quantize_kwargs,
                )

                # (input_feat * quant).sum(-1) per candidate, sliced over tokens
                # so the product stays under the workspace cap. Slicing the
                # token axis does not change any element's sum over `group_w`,
                # and the mean below still reduces the same full token axis.
                cur_out = scratch_out[:tc, :co]
                for t0 in range(0, n_tokens, token_chunk):
                    t1 = min(t0 + token_chunk, n_tokens)
                    torch.mul(
                        input_feat[:, t0:t1],
                        quant_slice,
                        out=scratch_prod[:tc, :co, : t1 - t0],
                    )
                    torch.sum(
                        scratch_prod[:tc, :co, : t1 - t0],
                        dim=-1,
                        out=cur_out[:, :, t0:t1],
                    )

                # `cur_out` is scratch, so the difference and square happen in place.
                cur_out.sub_(org_out[:co].unsqueeze(0)).pow_(2)
                err_chunks.append(cur_out.mean(dim=2).view(tc, *org_max_val.shape))
                max_val_chunks.append(max_val)

            errs = torch.cat(err_chunks, dim=0)
            max_vals = torch.cat(max_val_chunks, dim=0)

            # `argmin` returns the first occurrence on ties, matching the old
            # strict-`<` update. NaN candidates were never selected before, so map
            # them to `+inf` and let the pristine-bound sentinel absorb an all-NaN
            # grid.
            best_index = errs.nan_to_num(nan=torch.inf).argmin(dim=0)
            best_max_val = torch.gather(
                max_vals,
                dim=0,
                index=best_index.unsqueeze(0),
            ).squeeze(0)
            best_max_val_all.append(best_max_val)

        best_max_val = torch.cat(best_max_val_all, dim=0)
        # Every output row must get a bound before the caller mutates the weight.
        if best_max_val.shape[0] != org_w_shape[0]:
            raise RuntimeError(
                "AWQ clip search covered "
                f"{best_max_val.shape[0]} of {org_w_shape[0]} output rows."
            )
        del input_feat
        del org_out

        return best_max_val.squeeze(1)

    def pseudo_quantize_tensor(
        self,
        w: torch.Tensor,
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
        format: Optional[FORMAT] = None,
        sym: Optional[bool] = None,
        strategy: Optional[FallbackStrategy] = None,
    ):
        """Simulates AWQ quantization and returns dequantized weights plus scales/zeros.

        ``bits`` defaults to the global width. Pass the per-module width when the
        config carries a ``dynamic`` override, so the staged codes match the
        container they are packed into. ``sym`` follows the same rule: the
        per-module mode must be the one the packed layer is labelled with.
        ``strategy`` is set only for fallback modules; it selects the weight
        range (midpoint/mean/median/stdclip) before AWQ's existing code layout
        is applied. The default RTN path is unchanged.
        """

        org_w_shape = w.shape
        input_dtype = w.dtype
        pack_weight = None
        sym = self.qcfg.sym if sym is None else bool(sym)
        bits = int(self.qcfg.runtime_bits if bits is None else bits)
        configured_group_size = (
            self.qcfg.group_size if group_size is None else group_size
        )
        if configured_group_size > 0:
            assert org_w_shape[-1] % configured_group_size == 0, (
                f"org_w_shape ({org_w_shape[-1]}) must be a multiple of "
                f"group_size ({configured_group_size})!"
            )
            w = w.reshape(-1, configured_group_size)
        if w.dim() != 2:
            raise ValueError(
                "AWQ clipping expects a 2-D weight tensor, "
                f"got shape {tuple(w.shape)}"
            )

        strategy = FallbackStrategy.RTN if strategy is None else FallbackStrategy(strategy)
        effective_format = self.qcfg.format if format is None else format
        scaled_offset = effective_format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
        # A symmetric grid decodes as `code * stored_scale` in this dtype, so the
        # exportable grid must be checked at the checkpoint's scale width, not
        # the source weight width.
        decode_dtype = _awq_symmetric_decode_dtype(input_dtype, effective_format)
        symmetric_amplitude = None
        symmetric = False
        affine_scales = None
        affine_zeros = None
        affine_repair = False
        if strategy is not FallbackStrategy.RTN:
            minimum, maximum = _awq_strategy_bounds(w, strategy)
            if sym:
                minimum, maximum = symmetric_range_from_bounds(minimum, maximum)
                # Divide the wide amplitude before narrowing; the scale always
                # fits (STDCLIP's widest FP16 endpoint is |center| + 3 * std
                # <= 4 * 65504, so its scale is at most 37431).
                symmetric_amplitude = maximum
                symmetric = True
            else:
                minimum, maximum = affine_range_with_zero(minimum, maximum)
                affine_scales, affine_zeros, affine_repair = _awq_affine_qparams(
                    w,
                    bits,
                    scaled_zero_offset=scaled_offset,
                    minimum=minimum,
                    maximum=maximum,
                    storage_dtype=decode_dtype,
                )
        elif not sym:
            affine_scales, affine_zeros, affine_repair = _awq_affine_qparams(
                w,
                bits,
                scaled_zero_offset=scaled_offset,
                storage_dtype=decode_dtype,
            )
        else:
            symmetric = True

        if symmetric:
            # The final staged weight is the returned dequantized plane; every
            # other magnitude, quotient and bound plane is reduced one row tile
            # at a time. `amax / max_int` rounds to the nearest representable
            # scale, so a finite maximum weight can still land on a top code
            # whose product is not representable in the checkpoint's decode
            # dtype; the per-tile repair keeps that grid exact.
            rows = w.shape[0]
            scales = torch.empty((rows, 1), dtype=w.dtype, device=w.device)
            staged = torch.empty_like(w)
            _awq_stage_symmetric_rows(
                w,
                staged,
                abs_max=symmetric_amplitude,
                bits=bits,
                decode_dtype=decode_dtype,
                skip_symmetric_bounds=False,
                scales_out=scales,
            )
            w = staged

        if not sym:
            scales = affine_scales
            zeros = affine_zeros
            rows, row_elements = w.shape
            staged = torch.empty(w.shape, dtype=input_dtype, device=w.device)
            stored_scales = None
            offsets = None
            if scaled_offset:
                # Replay follows the stored offset, but the packer recovers
                # preselected codes from a pure integer-origin grid.
                stored_scales = scales.to(torch.float16)
                offsets = scaled_zero_offset(
                    stored_scales, zeros, validate=False
                )
                need_pack = True
            else:
                need_pack = narrowing_loses_codes(input_dtype, bits, sym)
            pack_view = (
                torch.empty(
                    (rows, row_elements), dtype=torch.float32, device=w.device
                )
                if need_pack
                else None
            )
            _awq_stage_affine_rows(
                w,
                staged,
                scales=scales,
                zeros=zeros,
                bits=bits,
                repair=affine_repair,
                scaled_offset=scaled_offset,
                pack_out=pack_view,
                stored_scales=stored_scales,
                offsets=offsets,
            )
            w = staged
            if pack_view is not None:
                pack_weight = pack_view.reshape(org_w_shape)
            zeros = zeros.view(org_w_shape[0], -1)

        # A single host read covers every guard. Non-finite scales and NaN
        # dequantized weights are independent failures, but each full-tensor
        # scan previously materialized another weight-sized boolean or cast
        # plane. Reduce the same predicates one row tile at a time and combine
        # them without a host synchronization per tile. An infinite scale is as
        # fatal as NaN: it turns every code into 0 * inf.
        failures = None
        rows = w.shape[0]
        row_elements = max(w.numel() // max(rows, 1), 1)
        tile_rows = max(1, _AWQ_SYMMETRIC_TILE_ELEMENTS // row_elements)
        for start in range(0, rows, tile_rows):
            rows_slice = slice(start, min(start + tile_rows, rows))
            tile = w[rows_slice]
            tile_scales = scales[rows_slice]
            tile_failures = ~torch.isfinite(tile_scales) | torch.isnan(tile)
            if scaled_offset and not sym:
                tile_failures = tile_failures | ~torch.isfinite(tile) | (
                    (tile_scales != 0) & (stored_scales[rows_slice] == 0)
                )
            if sym:
                # The staged value must be the grid point the checkpoint stores,
                # in the dtype the kernel decodes. A value that only becomes
                # finite through the input-dtype clamp below is not stored: the
                # packer keeps the overflowing code and the kernel recovers
                # infinity. The selected interval itself may exceed the decode
                # dtype (STDCLIP's endpoints do), so check the values, not
                # `max_int * scale`.
                tile_failures = tile_failures | ~torch.isfinite(
                    tile.to(decode_dtype)
                )
            tile_any = tile_failures.any()
            failures = tile_any if failures is None else (failures | tile_any)
        assert not bool(failures)
        if input_dtype.is_floating_point:
            limits = torch.finfo(input_dtype)
            w.clamp_(limits.min, limits.max)

        scales = scales.view(org_w_shape[0], -1)

        # Symmetric quantization produces signed int values (e.g. int4 in [-8, 7]),
        # which cannot be packed directly. To make it packable, we shift the signed
        # representation to unsigned by adding 2^(bits-1), i.e. q_u = q_s + 2^(bits-1).
        # This is equivalent to using an affine form with zero_point = 2^(bits-1),
        # without changing the numerical behavior of symmetric quantization.
        if sym:
            zeros = torch.full_like(scales, 0 + 2 ** (bits - 1))

        w = w.reshape(org_w_shape).to(dtype=input_dtype)

        self.pack_weight = pack_weight
        return w, scales, zeros

    @torch.inference_mode()
    def _pseudo_quantize_tensor_into(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        abs_max: torch.Tensor = None,
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
        format: Optional[FORMAT] = None,
        sym: Optional[bool] = None,
        range_is_safe: bool = False,
        skip_symmetric_bounds: bool = False,
    ) -> None:
        """Writes pseudo-quantized values into a destination tensor without reallocating.

        ``bits`` follows :meth:`pseudo_quantize_tensor`: the clip search must use
        the same width the module will be packed at, otherwise a 3-bit module is
        clipped against a 4-bit reconstruction error. ``sym`` follows the same
        rule for the module's symmetry mode.
        """

        # Quantize `src` into `dst` without allocating a new tensor (mirrors pseudo_quantize_tensor)
        org_shape = src.shape
        sym = self.qcfg.sym if sym is None else bool(sym)
        bits = int(self.qcfg.runtime_bits if bits is None else bits)
        configured_group_size = (
            self.qcfg.group_size if group_size is None else group_size
        )
        if configured_group_size > 0:
            src_view = src.view(-1, configured_group_size)
            dst_view = dst.view(-1, configured_group_size)
        else:
            src_view = src.reshape(org_shape[0], -1)
            dst_view = dst.reshape_as(src_view)

        effective_format = self.qcfg.format if format is None else format
        decode_dtype = _awq_symmetric_decode_dtype(dst_view.dtype, effective_format)
        if not sym:
            scaled_offset = effective_format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
            scales, zeros, repair = _awq_affine_qparams(
                src_view,
                bits,
                scaled_zero_offset=scaled_offset,
                range_is_safe=range_is_safe,
                storage_dtype=decode_dtype,
            )
            _awq_stage_affine_rows(
                src_view,
                dst_view,
                scales=scales,
                zeros=zeros,
                bits=bits,
                repair=repair,
                scaled_offset=scaled_offset,
            )
        else:
            # The clip search clamps the block by a bound it already knows, so
            # the symmetric magnitude it needs is `min(|w|.amax(), bound)`. That
            # skips the `abs()` plus reduction pair on every grid step. Stage
            # whole group rows in bounded tiles so the candidate magnitude and
            # rounded quotient planes never span the full weight.
            _awq_stage_symmetric_rows(
                src_view,
                dst_view,
                abs_max=abs_max,
                bits=bits,
                decode_dtype=decode_dtype,
                skip_symmetric_bounds=skip_symmetric_bounds,
            )
        if dst_view.dtype.is_floating_point:
            limits = torch.finfo(dst_view.dtype)
            dst_view.clamp_(limits.min, limits.max)


    def _build_chunked_reference_outputs(
        self,
        prepared_x: torch.Tensor,
        module2inspect: torch.nn.Module,
        prepared_kwargs: Dict,
        replay_batch_size: Optional[int],
    ) -> List[torch.Tensor]:
        """Build the FP reference outputs for chunked scale search.

        The chunks stay on the replay device. ``_compute_best_scale`` moves every
        one of them back to the module device for the whole 20-ratio grid, so a
        host round-trip here would only add a blocking D2H + H2D plus a duplicate
        host copy per scaling group without lowering peak device memory.
        ``_iter_prepared_forward_outputs`` still streams the replay, so the
        reference is materialized once rather than per grid step.
        """

        with ctx(torch.inference_mode()):
            return [
                output.detach()
                for output in self._iter_prepared_forward_outputs(
                    prepared_x,
                    module2inspect,
                    prepared_kwargs,
                    batch_size=replay_batch_size,
                )
            ]


    def _compute_best_scale(
        self,
        x: torch.Tensor,
        w_mean: torch.Tensor,
        x_mean: torch.Tensor,
        module2inspect: torch.nn.Module,
        linears2scale: List[nn.Linear],
        fp16_output: torch.Tensor,
        kwargs: Dict={},
        replay_batch_size: Optional[int] = None,
        prepared_forward: Optional[Tuple[torch.Tensor, Dict]] = None,
        bits: Optional[int | List[int]] = None,
        group_sizes: Optional[int | List[int]] = None,
        formats: Optional[FORMAT | List[FORMAT]] = None,
        syms: Optional[bool | List[bool]] = None,
    ):
        """
        Compute loss and select best scales

        L(s) = || Q(W * s) (s^-1 * X) - W * X ||
        Q: weight quantization function | pseudo_quantize_tensor(W * s)
        X: inputs from calib dataset    | X
        W: original weights in FP16     | layer
        s: per channel scaling factor   | s^-1 * X
        """
        if bits is None or isinstance(bits, int):
            layer_bits = [self.qcfg.runtime_bits if bits is None else bits] * len(linears2scale)
        else:
            layer_bits = list(bits)
        if len(layer_bits) != len(linears2scale):
            raise ValueError("AWQ scale search requires one bit width per linear")
        if group_sizes is None:
            layer_group_sizes = [self.qcfg.group_size] * len(linears2scale)
        elif isinstance(group_sizes, int):
            layer_group_sizes = [group_sizes] * len(linears2scale)
        else:
            layer_group_sizes = list(group_sizes)
        if len(layer_group_sizes) != len(linears2scale):
            raise ValueError("AWQ scale search requires one group size per linear")
        default_format = resolve_quant_format(self.qcfg.format, self.qcfg.method)
        if formats is None:
            layer_formats = [default_format] * len(linears2scale)
        elif isinstance(formats, (FORMAT, str)):
            layer_formats = [
                resolve_quant_format(formats, self.qcfg.method)
            ] * len(linears2scale)
        else:
            layer_formats = [
                resolve_quant_format(module_format, self.qcfg.method)
                for module_format in formats
            ]
        if len(layer_formats) != len(linears2scale):
            raise ValueError("AWQ scale search requires one format per linear")
        if syms is None:
            layer_syms = [bool(self.qcfg.sym)] * len(linears2scale)
        elif isinstance(syms, bool):
            layer_syms = [syms] * len(linears2scale)
        else:
            layer_syms = [bool(sym) for sym in syms]
        if len(layer_syms) != len(linears2scale):
            raise ValueError("AWQ scale search requires one symmetry mode per linear")

        # Stash a pristine master copy of every scaled linear once so the per-ratio
        # quantize/restore cycle never reaches back to host memory. The master stays on
        # the module device while the group fits the activation budget; larger groups
        # fall back to a host copy to bound peak device memory.
        master_bytes = sum(fc.weight.numel() * fc.weight.element_size() for fc in linears2scale)
        master_to_host = master_bytes > self.max_chunk_memory
        orig_weights: Dict[nn.Linear, torch.Tensor] = {}
        for fc in linears2scale:
            weight = fc.weight.detach()
            master = weight.to(device="cpu" if master_to_host else weight.device, copy=True)
            if master_to_host:
                master = master.contiguous()
            orig_weights[fc] = master

        def restore_weights():
            for fc in linears2scale:
                fc.weight.copy_(orig_weights[fc])

        def apply_scaled_weights(scales_view: torch.Tensor) -> None:
            """Restore the pristine master and apply the candidate scale in one pass.

            `restore_weights` exists because `mul_` followed by `div_` is not an
            exact identity in floating point, so every grid step has to start from
            the untouched master. Forming the product from that master directly
            keeps the guarantee. A host-backed master copies directly into
            the live weight before multiplication.
            """
            for fc in linears2scale:
                master = orig_weights[fc]
                if master.device != fc.weight.device:
                    fc.weight.copy_(master)
                    master = fc.weight
                # Members of one group can live on different devices when a
                # balanced MoE pool splits a norm-anchored group (#5104). The
                # channel scale is one tensor; each member reads it from its own
                # device.
                torch.mul(master, scales_view.to(fc.weight.device), out=fc.weight)

        try:
            device = next(module2inspect.parameters()).device
        except StopIteration:
            device = x.device
        except Exception:
            device = x.device
        x_mean = x_mean.view(-1).to(device)
        w_mean = w_mean.view(-1).to(device)

        prev_scale_hint = getattr(self._scale_context, "prev_scale", None)
        if prev_scale_hint is not None:
            w_mean = w_mean * float(prev_scale_hint)

        # This flag also controls how each candidate scale is scored: either stream
        # ref/int outputs chunk-by-chunk for lower memory, or reuse the legacy eager
        # tensor-vs-tensor loss computation.
        use_chunked_scale_search = getattr(self.qcfg, "scale_search_chunked_activations", True)

        # Materialize the small candidate grid once. The bound/repair guards in
        # `_pseudo_quantize_tensor_into` exist for scales whose top code would
        # overflow the checkpoint dtype. A group whose largest possible scaled
        # weight stays well inside that dtype cannot trigger either guard, so it
        # can skip both per-candidate passes.
        candidates = list(
            candidate_scales(x_mean, w_mean, duo_scaling=self.duo_scaling)
        )
        candidate_abs = (
            torch.stack([candidate.detach().abs() for candidate in candidates])
            if candidates
            else None
        )
        bound_entries = []
        for fc, module_bits, module_format, module_sym in zip(
            linears2scale, layer_bits, layer_formats, layer_syms
        ):
            if (
                not module_sym
                or module_bits not in (2, 3, 4)
                or candidate_abs is None
            ):
                bound_entries.append(None)
                continue
            # Mirror the format `_pseudo_quantize_tensor_into` will actually
            # stage with: a non-default module format is passed explicitly,
            # otherwise it falls back to the processor-level format.
            effective_format = (
                module_format if module_format != default_format else self.qcfg.format
            )
            decode_dtype = _awq_symmetric_decode_dtype(
                fc.weight.dtype, effective_format
            )
            bound_entries.append((orig_weights[fc], decode_dtype))
        safe_bounds = _awq_symmetric_bound_flags(bound_entries, candidate_abs)

        # Everything except the candidate scale is invariant across the grid: the
        # module scaffolding (kwargs device placement, position ids, rotary
        # embeddings) and the FP reference activations. Resolve them once instead of
        # rebuilding them on each of the `n_grid` iterations.
        prepared_x = x
        prepared_kwargs = kwargs
        reference_chunks = None
        if use_chunked_scale_search:
            if prepared_forward is None:
                prepared_x, prepared_kwargs = self._prepare_module_forward(x, module2inspect, kwargs)
            else:
                prepared_x, prepared_kwargs = prepared_forward
            reference_chunks = [
                chunk.to(device=device)
                for chunk in self._iter_reference_output_chunks(x, fp16_output)
            ]

        # Both paths share one objective (Q(W * s) / s, replay, float64 MSE) and
        # differ only in the replay iterator: the chunked path streams prepared
        # micro-batches, the legacy eager path splits one dense candidate output.
        # Each iterator yields chunks already moved/cast to the scoring device, so
        # the reduction runs the same ops in the same order per path.
        if use_chunked_scale_search:
            def replay_pairs():
                for ref_chunk, int_w_output in zip(
                    reference_chunks,
                    self._iter_prepared_forward_outputs(
                        prepared_x,
                        module2inspect,
                        prepared_kwargs,
                        batch_size=replay_batch_size,
                    ),
                    strict=True,
                ):
                    yield (
                        ref_chunk.to(device=int_w_output.device, dtype=int_w_output.dtype),
                        int_w_output,
                    )

            # The chunked loop normalized by max(total_elements, 1).
            denominator_floor = 1
        else:
            def replay_pairs():
                int_w_output = self._module_forward(x, module2inspect, kwargs)
                fp16_flat = fp16_output.view(-1)
                int_w_flat = int_w_output.view(-1)
                chunk_size = self.max_chunk_memory // (fp16_output.element_size() * 2)
                chunk_size = min(chunk_size, fp16_flat.size(0))
                for fp16_chunk, int_w_chunk in zip(
                    torch.split(fp16_flat, chunk_size),
                    torch.split(int_w_flat, chunk_size),
                ):
                    yield fp16_chunk.to(device), int_w_chunk.to(device)

            # The eager scorer divided by the exact element count.
            denominator_floor = 0

        def objective(scales: torch.Tensor) -> torch.Tensor:
            # NOTE: s^-1 * x is fused here, according to paper
            scales_view = scales.view(1, -1).to(device)

            # Q(W * s)
            # Temporarily apply the candidate scale, quantize the in-flight weights without allocating,
            # and rely on the master copy to restore the original FP values after evaluation.
            # `apply_scaled_weights` rebuilds the product from that master, so the
            # restore the previous iteration needed is folded into this step.
            apply_scaled_weights(scales_view)
            for fc, module_bits, module_group_size, module_format, module_sym, safe_bound in zip(
                linears2scale,
                layer_bits,
                layer_group_sizes,
                layer_formats,
                layer_syms,
                safe_bounds,
            ):
                quantize_kwargs = {
                    "bits": module_bits,
                    "group_size": module_group_size,
                    "sym": module_sym,
                }
                if module_format != default_format:
                    quantize_kwargs["format"] = module_format
                self._pseudo_quantize_tensor_into(
                    fc.weight,
                    fc.weight,
                    skip_symmetric_bounds=safe_bound,
                    **quantize_kwargs,
                )
                fc.weight.div_(scales_view.to(fc.weight.device))

            return replay_mse(replay_pairs(), device=device, denominator_floor=denominator_floor)

        try:
            best_scales, best_error, _history = search(
                objective,
                candidates,
            )
        except ScaleSearchError as exc:
            log.debug([loss.item() for loss in exc.history])
            module_name = type(module2inspect).__name__
            width = int(linears2scale[0].weight.shape[1]) if linears2scale else 0
            raise _AWQScaleGroupError(
                f"AWQ: scale search for {module_name} (input width {width}) produced "
                f"no finite reconstruction loss across {len(exc.history)} candidates; "
                "every replay output was NaN or infinite."
            ) from exc
        finally:
            restore_weights()
            orig_weights.clear()

        return best_scales, best_error

    @torch.inference_mode()
    def _module_forward(
            self, x: torch.Tensor, module: torch.nn.Module, module_kwargs: Dict
    ) -> torch.Tensor:
        """Runs a module forward with sanitized kwargs and optional micro-batching."""

        outputs = list(self._iter_module_forward_outputs(x, module, module_kwargs))
        if not outputs:
            return torch.empty_like(x)
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=0)

    @torch.inference_mode()
    def _prepare_module_forward(
            self, x: torch.Tensor, module: torch.nn.Module, module_kwargs: Dict
    ):
        """Resolves the forward scaffolding that is invariant across candidate scales.

        Device placement of ``module_kwargs``, batch promotion and the rotary
        ``position_embeddings`` depend only on the module and the captured input,
        never on the AWQ scale being evaluated. The chunked scale search resolves
        them once and replays the result for every ratio in the grid.
        """

        module_kwargs = dict(module_kwargs)
        replay_inputs = getattr(self.gptq_model, "awq_module_replay_inputs", None)
        if callable(replay_inputs):
            try:
                x, module_kwargs = replay_inputs(module, x, module_kwargs)
            except NotImplementedError as exc:
                raise _AWQScaleGroupError(f"AWQ: unsupported replay for {type(module).__name__}: {exc}") from exc
        module_kwargs = dict(module_kwargs)
        rotary_position_ids = module_kwargs.pop(_AWQ_ROTARY_POSITION_IDS, None)

        # A token-aligned kwarg must describe the rows that are actually
        # replayed. DeepSeek-V4 `hash_moe` routes with
        # `tid2eid[input_ids.reshape(-1)]`, so a stale batch's ids either index
        # the wrong experts or raise an `IndexError` deep inside the block, which
        # the scale-group fallback cannot catch (#4880).
        if x.dim() >= 3:
            token_rows = int(x.shape[0]) * int(x.shape[1])
        elif x.dim() == 2:
            token_rows = int(x.shape[0])
        elif x.dim() == 1:
            token_rows = 1
        else:
            token_rows = None
        if token_rows is not None:
            for key in _AWQ_TOKEN_ALIGNED_KWARGS:
                value = module_kwargs.get(key)
                if torch.is_tensor(value) and int(value.numel()) != token_rows:
                    raise _AWQScaleGroupError(
                        f"AWQ: replayed `{key}` describes {int(value.numel())} token rows but "
                        f"`{type(module).__name__}` received {token_rows}; the replay cannot "
                        "align a token-aligned kwarg with the captured activation."
                    )

        target_device = None
        try:
            target_device = next(module.parameters()).device
        except StopIteration:
            target_device = None
        except Exception:
            target_device = None

        for key, value in list(module_kwargs.items()):
            if isinstance(value, torch.Tensor):
                if target_device is not None and value.device != target_device:
                    module_kwargs[key] = value.to(target_device)
            elif isinstance(value, (list, tuple)):
                converted = []
                changed = False
                for item in value:
                    if isinstance(item, torch.Tensor) and target_device is not None and item.device != target_device:
                        converted.append(item.to(target_device))
                        changed = True
                    else:
                        converted.append(item)
                if changed:
                    module_kwargs[key] = type(value)(converted)

        supports_position_ids = False
        supports_position_embeddings = False
        try:
            signature = inspect.signature(module.forward).parameters
            supports_position_ids = "position_ids" in signature
            supports_position_embeddings = "position_embeddings" in signature
        except (ValueError, TypeError):
            pass

        if not supports_position_ids and _forward_accepts_var_kwargs(module):
            # A `**kwargs` forward (Hymba's `HymbaBlock`) reads `position_ids`
            # out of the catch-all, so the 2-D activation still has to be
            # promoted to `[batch, seq, hidden]` for the replay (#4891).
            supports_position_ids = True

        if x.dim() == 2 and (supports_position_ids or supports_position_embeddings):
            x = x.unsqueeze(0)

        seq_len = None
        batch_dim = None
        if x.dim() >= 2:
            batch_dim = x.shape[0]
            seq_len = x.shape[1] if x.dim() >= 3 else x.shape[0]
        else:
            batch_dim = 1
            seq_len = x.shape[0]

        rotary = self._get_root_rotary()
        preserve_position_embeddings = (
            getattr(self.gptq_model, "awq_preserve_explicit_position_embeddings", False)
            and "position_embeddings" in module_kwargs
        )
        captured_position_ids = module_kwargs.get("position_ids")
        stale_position_ids = (
            supports_position_ids
            and seq_len is not None
            and (
                not torch.is_tensor(captured_position_ids)
                or captured_position_ids.shape[-1] != seq_len
            )
        )
        stale_position_embeddings = (
            supports_position_embeddings
            and seq_len is not None
            and "position_embeddings" in module_kwargs
            and not self._position_embeddings_match(
                module_kwargs["position_embeddings"], seq_len
            )
        )
        if (
            rotary is None
            and supports_position_embeddings
            and not preserve_position_embeddings
            and (stale_position_embeddings or stale_position_ids)
        ):
            # Some families keep the rotary on the attention module
            # (Nanbeige/DeciLM expose `self_attn.rotary_emb`) instead of on the
            # model root. Use it to rebuild the position scaffolding rather
            # than replaying another sample's sequence length.
            rotary = getattr(module, "rotary_emb", None) or getattr(module, "rotary", None)
        if (
            seq_len is not None
            and rotary is not None
            and supports_position_embeddings
            and not preserve_position_embeddings
        ):
            # `_get_rotary_for_device` resolves the model-root rotary again, so
            # only use it when that is where `rotary` came from. A module-local
            # rotary has no root counterpart and must be used as-is.
            if self._get_root_rotary() is not None:
                rotary = self._get_rotary_for_device(target_device or x.device)
            rotary_device = self._get_rotary_device(rotary, target_device or x.device)
            # Attention modules that take `position_embeddings` (HF Llama,
            # Qwen3, Gemma) do not accept `position_ids`; the retained rows'
            # real positions arrive under the private key instead.
            pos_ids = module_kwargs.get("position_ids")
            if not torch.is_tensor(pos_ids) or pos_ids.shape[-1] != seq_len:
                pos_ids = rotary_position_ids
            if (
                pos_ids is None
                or not torch.is_tensor(pos_ids)
                or pos_ids.shape[-1] != seq_len
            ):
                pos_values = torch.arange(seq_len, device=rotary_device or x.device, dtype=torch.long)
                if x.dim() >= 2:
                    pos_values = pos_values.unsqueeze(0).expand(batch_dim, -1)
                if supports_position_ids:
                    module_kwargs["position_ids"] = pos_values
                pos_for_rotary = pos_values
            else:
                pos_for_rotary = pos_ids.to(rotary_device or pos_ids.device)
                if supports_position_ids:
                    module_kwargs["position_ids"] = pos_for_rotary

            x_for_rotary = x if rotary_device is None else x.to(rotary_device)
            rotary_kwargs = self._rotary_layer_type_kwargs(rotary, module)
            built_embeddings = self._build_position_embeddings(
                rotary,
                x_for_rotary,
                pos_for_rotary,
                rotary_kwargs,
                module_kwargs.get("position_embeddings"),
                seq_len,
            )
            if built_embeddings is None:
                # This rotary keys its buffers by a label the attention does not
                # expose (DeepSeek V4 decouples architecture layer types from its
                # `main`/`compress` rope types). Keep captured embeddings only
                # when they describe this sample; never call the rotary with a
                # label it cannot resolve.
                if not self._position_embeddings_match(
                    module_kwargs.get("position_embeddings"), seq_len
                ):
                    module_kwargs.pop("position_embeddings", None)
            else:
                module_kwargs["position_embeddings"] = built_embeddings
        elif supports_position_ids and seq_len is not None and stale_position_ids:
            # Rebuild whenever the captured ids describe a different sample.
            # The old code only filled a *missing* key, so kwargs captured from
            # a different-length sample were replayed with this sample's
            # activations and crashed in `apply_rotary_pos_emb` (EXAONE-3.0
            # 522 vs 430; DeciLM/Nanbeige 48 vs 20).
            pos_values = torch.arange(seq_len, device=target_device or x.device, dtype=torch.long)
            if x.dim() >= 2:
                pos_values = pos_values.unsqueeze(0).expand(batch_dim, -1)
            module_kwargs["position_ids"] = pos_values

        if (
            stale_position_embeddings
            and not preserve_position_embeddings
            and not self._position_embeddings_match(
                module_kwargs.get("position_embeddings"), seq_len
            )
        ):
            # No rotary could rebuild them; drop the other sample's cos/sin so
            # the module falls back to its own rotary instead of broadcasting
            # a foreign sequence length into this replay.
            module_kwargs.pop("position_embeddings", None)

        if target_device is not None and x.device != target_device:
            x = x.to(target_device)

        return x, module_kwargs

    @staticmethod
    def _position_embeddings_match(position_embeddings, seq_len: int) -> bool:
        """Whether ``position_embeddings`` already has ``seq_len`` positions."""

        if position_embeddings is None or seq_len is None:
            return True
        if isinstance(position_embeddings, Mapping):
            values = tuple(position_embeddings.values())
        elif isinstance(position_embeddings, (tuple, list)):
            values = tuple(position_embeddings)
        else:
            values = (position_embeddings,)
        # Some families (DeepSeek V4) keep one cos/sin pair per rope type in a
        # mapping of tuples; flatten one level so the sample length is checked.
        flattened = []
        for value in values:
            if isinstance(value, Mapping):
                flattened.extend(value.values())
            elif isinstance(value, (tuple, list)):
                flattened.extend(value)
            else:
                flattened.append(value)
        lengths = {
            int(value.shape[-2])
            for value in flattened
            if torch.is_tensor(value) and value.dim() >= 2
        }
        if len(lengths) != 1:
            # Unknown layout: never drop a value we cannot inspect.
            return True
        return lengths.pop() == seq_len

    @staticmethod
    def _rotary_layer_type_parameter(rotary: nn.Module) -> Optional[str]:
        """Name of the per-layer-type selector ``rotary.forward`` accepts."""

        parameters = _rotary_replay_plan(rotary).parameters
        for name in ("layer_type", "attention_type"):
            if name in parameters:
                return name
        return None

    @staticmethod
    def _rotary_layer_types(rotary: nn.Module) -> Tuple[str, ...]:
        """Layer-type labels a typed rotary owns, when it declares them."""

        layer_types = getattr(rotary, "layer_types", None)
        if isinstance(layer_types, (list, tuple, set, frozenset)):
            labels = tuple(value for value in layer_types if isinstance(value, str))
            if labels:
                return labels
        rope_type = getattr(rotary, "rope_type", None)
        if isinstance(rope_type, Mapping):
            return tuple(key for key in rope_type if isinstance(key, str))
        return ()

    @classmethod
    def _call_rotary(
            cls,
            rotary: nn.Module,
            x: torch.Tensor,
            position_ids: torch.Tensor,
            kwargs: Optional[Dict[str, Any]],
            seq_len: Optional[int],
    ):
        """Call a rotary with every required replay argument it declares.

        The replay always supplies the first two positional arguments
        (``x``/``position_ids``). DeepSeek-V2/VL2 additionally require the
        decoder's ``seq_len``; derive it the way their native forward does.
        Any other required argument has no native source in the captured
        context, so report the unsupported replay instead of leaking a bare
        ``TypeError`` past the scale-group fallback (#6631).
        """

        call_kwargs = dict(kwargs or {})
        for name in _rotary_replay_plan(rotary).required_extra:
            if name in call_kwargs:
                continue
            if name == "seq_len":
                call_kwargs["seq_len"] = _rotary_sequence_length(position_ids, seq_len)
                continue
            raise _AWQScaleGroupError(
                f"AWQ: the root rotary {type(rotary).__name__} requires replay "
                f"argument `{name}` that the replay cannot derive; "
                "the scale group cannot be scored."
            )
        return rotary(x, position_ids, **call_kwargs)

    @classmethod
    def _build_position_embeddings(
            cls,
            rotary: nn.Module,
            x: torch.Tensor,
            position_ids: torch.Tensor,
            selector_kwargs: Optional[Dict[str, Any]],
            captured,
            seq_len: Optional[int] = None,
    ):
        """Rebuild the cos/sin scaffolding without changing its container.

        Typed rotaries take a layer-type label; a mapping-shaped
        ``position_embeddings`` (DeepSeek V4's ``{"main": ..., "compress": ...}``)
        must stay a mapping so the attention can index its own rope type. When
        the selector cannot be resolved and the container is not a mapping,
        return ``None`` and let the caller keep or drop the captured value.
        Rotaries that require the decoder's ``seq_len`` (DeepSeek-V2/VL2) get
        the same value their native forward computes for the replayed rows.
        """

        parameter_name = cls._rotary_layer_type_parameter(rotary)
        if isinstance(captured, Mapping):
            keys = [key for key in captured if isinstance(key, str)]
            if keys:
                if parameter_name is not None:
                    valid_types = set(cls._rotary_layer_types(rotary))
                    if valid_types and not all(key in valid_types for key in keys):
                        # Captured keys are not labels this rotary can resolve;
                        # keep the captured mapping instead of guessing one.
                        return None
                built = {}
                for key in keys:
                    kwargs = dict(selector_kwargs or {})
                    if parameter_name is not None:
                        kwargs[parameter_name] = key
                    built[key] = cls._call_rotary(
                        rotary, x, position_ids, kwargs, seq_len
                    )
                return built
        if selector_kwargs is None:
            return None
        return cls._call_rotary(rotary, x, position_ids, selector_kwargs, seq_len)

    def _rotary_layer_type_kwargs(
            self, rotary: nn.Module, module: torch.nn.Module
    ) -> Optional[Dict[str, Any]]:
        """Return the per-layer-type selector a typed rotary needs.

        Gemma 3/4 and OLMo 3 rotary embeddings take a required ``layer_type``
        (OLMo 3 spells it ``attention_type``) so each attention type gets its
        own cos/sin pair. AWQ scales one decoder layer at a time, so the
        selector comes from the attention module being inspected. Rotaries
        without that parameter get an empty mapping and are called as before.

        DeepSeek V4 decouples its architecture layer types
        (``sliding_attention``/``compressed_sparse_attention``) from the rope
        labels it indexes (``main``/``compress``). Prefer the attention's own
        ``rope_layer_type`` selector and only pass a value the rotary declares.
        Returns ``None`` when no valid selector can be resolved.
        """

        parameter_name = self._rotary_layer_type_parameter(rotary)
        if parameter_name is None:
            return {}
        valid_types = set(self._rotary_layer_types(rotary))
        # `module` is normally the attention block, but a later AWQ group whose
        # root was already consumed (for example `o_proj`) falls back to the
        # decoder layer. Look through both shapes.
        candidates = (
            module,
            getattr(module, "self_attn", None),
            getattr(module, "attention", None),
        )
        # `rope_layer_type` is the decoupled rope label (DeepSeek V4); the
        # architecture selectors remain the fallback for Gemma 3/4 and OLMo 3.
        for attribute in ("rope_layer_type", "layer_type", "attention_type"):
            for candidate in candidates:
                if candidate is None:
                    continue
                value = getattr(candidate, attribute, None)
                if not isinstance(value, str):
                    continue
                if valid_types and value not in valid_types:
                    continue
                return {parameter_name: value}
        # Some attentions expose the selector only through the model config:
        # `LagunaAttn` keeps `is_local_attention`/`sliding_window` and the
        # `full_attention`/`sliding_attention` label lives in
        # `config.layer_types[layer_idx]` (#4874). Resolve it for the layer that
        # is being scaled, and still only pass a label the rotary declares.
        config_layer_type = self._config_layer_type()
        if config_layer_type is not None and (
                not valid_types or config_layer_type in valid_types
        ):
            return {parameter_name: config_layer_type}
        return None

    def _config_layer_type(self) -> Optional[str]:
        """``config.layer_types[layer_idx]`` for the layer being scaled."""

        scale_context = getattr(self, "_scale_context", None)
        layer_index = getattr(scale_context, "layer_index", None)
        if not isinstance(layer_index, int):
            return None
        config = getattr(getattr(self, "model", None), "config", None)
        layer_types = getattr(config, "layer_types", None)
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            return None
        if not 0 <= layer_index < len(layer_types):
            return None
        value = layer_types[layer_index]
        return value if isinstance(value, str) else None

    def _scale_search_replay_batch_size(self, x: torch.Tensor) -> Optional[int]:
        """Rows per scale-search replay forward.

        The capture batch size is tuned for activation capture and is often 1.
        Replaying one capture batch at a time turns every candidate scale into a
        series of tiny GEMMs.  Coalesce the captured batches up to the activation
        budget already used by the chunked loss so peak memory stays bounded.
        Returns ``0`` when the whole replay fits in one forward.

        A "row" is one slice of the leading dimension, so the per-row element
        count is ``x.numel() // x.shape[0]``, not ``x.shape[-1]``.  Equal-length
        captures are concatenated to ``[batches, seq, hidden]``; sizing such a
        capture by ``hidden`` alone undercounts it by ``seq`` and lets the whole
        calibration set run as one forward.  A 1-D input therefore has one
        element per row, and a 0-element input returns ``None`` (one forward over
        nothing) instead of dividing by an empty row.
        """

        if x.dim() == 0:
            return None
        rows = int(x.shape[0])
        if rows <= 1:
            return None
        numel = int(x.numel())
        if numel == 0:
            return None
        element_size = max(int(x.element_size()), 2)
        elements_per_row = numel // rows
        # Input, forward output, and the CPU reference copy are resident together.
        bytes_per_row = max(1, elements_per_row) * element_size * 3
        budget_rows = max(1, int(self.max_chunk_memory) // bytes_per_row)
        if budget_rows >= rows:
            return 0
        return max(int(self._quant_batch_size or 1), budget_rows)

    def _invoke_replay_module(
            self,
            module: torch.nn.Module,
            x: torch.Tensor,
            module_kwargs: Dict,
    ):
        """Runs one module replay and reports its failures as scale-group errors.

        A replayed block can reject the captured context with a bare
        ``AssertionError`` instead of a tensor-geometry ``RuntimeError``. Hymba's
        ``reuse_kv`` mixer asserts ``kv_last_layer is not None``: the producer's
        K/V is threaded between layers by the forward executor and is not part of
        the per-linear capture, so no replay boundary that needs it can be scored
        (#5098). Convert only a failure raised by the module itself; the
        processor's own assertions keep propagating, and the configured
        plain-quantization fallback still handles a group that cannot be scored.
        """

        mask = module_kwargs.get("attention_mask")
        if isinstance(mask, dict) and "awq_document_lengths" in mask:
            outputs = []
            start = 0
            for length in mask["awq_document_lengths"]:
                end = start + length
                counts = torch.arange(length + 1, device=x.device).unsqueeze(0)
                document_mask = counts
                if "sliding_attention" in mask:
                    document_mask = {
                        "sliding_attention": mask["sliding_attention"][..., start:end, start:end].to(x.device),
                        "compression": counts,
                    }
                kwargs = dict(module_kwargs, attention_mask=document_mask)
                for key in ("position_ids", *_AWQ_TOKEN_ALIGNED_KWARGS):
                    if torch.is_tensor(kwargs.get(key)):
                        kwargs[key] = kwargs[key][..., start:end]
                embeddings = kwargs.get("position_embeddings")
                if isinstance(embeddings, dict):
                    kwargs["position_embeddings"] = {
                        kind: tuple(t[..., start:end, :] for t in pair) for kind, pair in embeddings.items()
                    }
                elif isinstance(embeddings, tuple):
                    kwargs["position_embeddings"] = tuple(t[..., start:end, :] for t in embeddings)
                result = self._invoke_replay_module(module, x[:, start:end], kwargs)
                outputs.append(result[0] if isinstance(result, tuple) else result)
                start = end
            return torch.cat(outputs, dim=1)

        try:
            return module(x, **module_kwargs)
        except AssertionError as exc:
            raise _AWQScaleGroupError(
                f"AWQ: replaying {type(module).__name__} with the packed token "
                f"rows failed: {exc!r}"
            ) from exc

    @torch.inference_mode()
    def _iter_prepared_forward_outputs(
            self,
            x: torch.Tensor,
            module: torch.nn.Module,
            module_kwargs: Dict,
            batch_size: Optional[int] = None,
    ):
        """Yields forward outputs chunk-by-chunk for an already-prepared forward.

        ``x`` and ``module_kwargs`` must originate from
        :meth:`_prepare_module_forward`, which guarantees they already live on the
        module device.
        """

        effective_quant_batch_size = self._quant_batch_size if batch_size is None else batch_size
        effective_quant_batch_size = (
            effective_quant_batch_size
            if effective_quant_batch_size and effective_quant_batch_size > 0
            else None
        )

        if (
            effective_quant_batch_size is None
            or x.dim() == 0
            or x.shape[0] <= effective_quant_batch_size
        ):
            module_output = self._invoke_replay_module(module, x, module_kwargs)
            if isinstance(module_output, tuple):
                module_output = module_output[0]
            yield module_output
            return

        full_batch_size = int(x.shape[0]) if x.dim() > 0 else 1

        def _slice_value(val, start, length):
            """Slices batch-shaped kwargs to match a micro-batched forward chunk."""

            if isinstance(val, torch.Tensor):
                if val.ndim > 0 and val.shape[0] == full_batch_size:
                    return val[start:start + length]
                return val
            if isinstance(val, Mapping):
                return {
                    key: _slice_value(item, start, length)
                    for key, item in val.items()
                }
            if isinstance(val, (list, tuple)):
                sliced = [_slice_value(item, start, length) for item in val]
                return type(val)(sliced)
            return val

        chunk_kwargs = getattr(self.gptq_model, "awq_module_replay_chunk_kwargs", None)
        batch_offset = 0
        for x_partial in torch.split(x, effective_quant_batch_size, dim=0):
            partial_kwargs = {
                key: _slice_value(value, batch_offset, x_partial.shape[0])
                for key, value in module_kwargs.items()
            }
            if callable(chunk_kwargs):
                overrides = cast(Dict[str, Any], chunk_kwargs(
                    module,
                    module_kwargs,
                    start=batch_offset,
                    length=x_partial.shape[0],
                    full_batch_size=full_batch_size,
                ))
                partial_kwargs.update(overrides)
            partial_output = self._invoke_replay_module(module, x_partial, partial_kwargs)
            if isinstance(partial_output, tuple):
                partial_output = partial_output[0]
            yield partial_output
            batch_offset += x_partial.shape[0]

    @torch.inference_mode()
    def _iter_module_forward_outputs(
            self,
            x: torch.Tensor,
            module: torch.nn.Module,
            module_kwargs: Dict,
            batch_size: Optional[int] = None,
    ):
        """Yields forward outputs chunk-by-chunk to reduce peak activation memory."""

        x, prepared_kwargs = self._prepare_module_forward(x, module, module_kwargs)
        yield from self._iter_prepared_forward_outputs(
            x, module, prepared_kwargs, batch_size=batch_size
        )

    def _iter_reference_output_chunks(
        self,
        x: torch.Tensor,
        reference_output,
    ):
        """Normalizes reference outputs to the same chunking contract as forward outputs."""

        if isinstance(reference_output, torch.Tensor):
            effective_quant_batch_size = self._quant_batch_size
            effective_quant_batch_size = (
                effective_quant_batch_size
                if effective_quant_batch_size and effective_quant_batch_size > 0
                else None
            )
            if (
                effective_quant_batch_size is None
                or x.dim() == 0
                or x.shape[0] <= effective_quant_batch_size
            ):
                yield reference_output
                return

            for ref_chunk in torch.split(reference_output, effective_quant_batch_size, dim=0):
                yield ref_chunk
            return

        for ref_chunk in reference_output:
            yield ref_chunk

    @staticmethod
    def _osaq_input_feature(
        named_module: NamedModule,
        name: str,
        input_feat: Optional[Dict[str, torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        """Find the captured input feature for one module."""
        if not input_feat:
            return None
        feature = input_feat.get(name)
        if feature is None:
            full_name = getattr(named_module, "full_name", None)
            if full_name is not None:
                feature = input_feat.get(full_name)
        if feature is None:
            feature = input_feat.get(getattr(named_module, "name", ""))
        return feature

    @staticmethod
    def _osaq_feature_rows(
        feature: Optional[torch.Tensor],
        *,
        original_cols: int,
        padded_cols: int,
        module_label: str,
    ) -> Optional[torch.Tensor]:
        """Flatten a module's captured input to rows over original columns only.

        Tensor-parallel padding appends zero columns to the weight, and a
        caller may also have padded the captured activations. OSAQ must never
        feed those columns into the Gram matrix or the row softmax.
        """
        if feature is None:
            return None
        if not isinstance(feature, torch.Tensor):
            raise ValueError(
                f"AWQ OSAQ activation for `{module_label}` must be a tensor, "
                f"got {type(feature).__name__}."
            )
        if feature.numel() == 0:
            return None
        if feature.dim() == 0:
            raise ValueError(
                f"AWQ OSAQ activation for `{module_label}` must have at least one dimension."
            )
        width = int(feature.shape[-1])
        if width == original_cols:
            selected = feature
        elif padded_cols != original_cols and width == padded_cols:
            selected = feature[..., :original_cols]
        else:
            raise ValueError(
                f"AWQ OSAQ activation width {width} does not match module input width "
                f"{original_cols} (padded width {padded_cols}) for `{module_label}`."
            )
        rows = selected.detach().reshape(-1, original_cols)
        return rows if rows.shape[0] > 0 else None

    @staticmethod
    def _osaq_hessian_from_rows(
        rows: torch.Tensor,
        *,
        module_label: str,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build ``H = X^T X / T`` in bounded activation chunks."""
        total_rows = int(rows.shape[0])
        columns = int(rows.shape[1])
        if total_rows <= 0 or columns <= 0:
            raise ValueError(
                f"AWQ OSAQ module `{module_label}` has no calibration rows for its Hessian."
            )
        # MPS cannot allocate the default FP64 Gram. Stage only one chunk at a time.
        device = rows.device
        if device.type == "mps" and work_dtype == torch.float64:
            device = torch.device("cpu")
        hessian = torch.zeros(
            (columns, columns), dtype=work_dtype, device=device
        )
        bytes_per_row = max(
            1, columns * torch.empty((), dtype=work_dtype).element_size()
        )
        chunk_rows = max(
            1, min(total_rows, _OSAQ_HESSIAN_CHUNK_BYTES // bytes_per_row)
        )
        for start in range(0, total_rows, chunk_rows):
            chunk = rows[start : start + chunk_rows]
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError(
                    f"AWQ OSAQ activation features for `{module_label}` contain "
                    "non-finite values."
                )
            if chunk.device != device:
                chunk = chunk.cpu()
            work = chunk.to(dtype=work_dtype)
            hessian.addmm_(work.transpose(0, 1), work)
        hessian.div_(float(total_rows))
        if not _all_finite(hessian):
            raise ValueError(
                f"AWQ OSAQ Hessian for `{module_label}` contains non-finite values."
            )
        return hessian

    @staticmethod
    def _osaq_skipped_diagnostics(
        module_label: str,
        layer_index: Optional[int],
        *,
        rows: int,
        columns: int,
        reason: str,
    ) -> Dict[str, Any]:
        """Scalar-only diagnostics for an OSAQ module with no usable Hessian."""
        return {
            "module": module_label,
            "layer_index": layer_index,
            "rows": int(rows),
            "columns": int(columns),
            "k": 0,
            "total_energy": 0.0,
            "selected_energy": 0.0,
            "energy_fraction": 0.0,
            "max_residual": 0.0,
            "skipped": True,
            "reason": reason,
        }

    @staticmethod
    @contextmanager
    def _osaq_precision_context(*devices: Any):
        """Disable ambient autocast on every device OSAQ math can touch."""
        device_types: List[str] = []
        for value in devices:
            if torch.is_tensor(value):
                device = value.device
            elif isinstance(value, torch.device):
                device = value
            elif isinstance(value, str) and value.strip().lower() != "auto":
                try:
                    device = torch.device(value)
                except (RuntimeError, ValueError):
                    continue
            else:
                continue
            if device.type and device.type not in device_types:
                device_types.append(device.type)
        if "cpu" not in device_types:
            device_types.append("cpu")
        with ExitStack() as stack:
            for device_type in device_types:
                if (
                    torch.amp.is_autocast_available(device_type)
                    and torch.is_autocast_enabled(device_type)
                ):
                    stack.enter_context(
                        torch.autocast(device_type=device_type, enabled=False)
                    )
            yield

    def _apply_osaq_to_module(
        self,
        named_module: NamedModule,
        name: str,
        input_feat: Optional[Dict[str, torch.Tensor]],
        weight_for_quant: torch.Tensor,
        original_cols: int,
        *,
        cfg: OSAQConfig,
    ) -> torch.Tensor:
        """Apply OSAQ to the original columns of one AWQ module's weight.

        The returned tensor keeps the caller's full column width. Any
        tensor-parallel padding columns stay zero and never participate in the
        Gram matrix or the OSAQ row softmax. On missing or zero-energy
        calibration data the source weight is returned unchanged and scalar
        diagnostics explain the skip.
        """
        module_label = getattr(named_module, "full_name", None) or named_module.name
        layer_index = getattr(named_module, "layer_index", None)
        padded_cols = int(weight_for_quant.shape[1])
        if original_cols <= 0 or original_cols > padded_cols:
            raise ValueError(
                f"AWQ OSAQ module `{module_label}` has invalid input width "
                f"{original_cols} for weight columns {padded_cols}."
            )

        feature = self._osaq_input_feature(named_module, name, input_feat)
        rows = self._osaq_feature_rows(
            feature,
            original_cols=int(original_cols),
            padded_cols=padded_cols,
            module_label=module_label,
        )
        if rows is None:
            diagnostics = self._osaq_skipped_diagnostics(
                module_label,
                layer_index,
                rows=0,
                columns=original_cols,
                reason="missing_features",
            )
            named_module.state["osaq_diagnostics"] = diagnostics
            log.warning(
                "AWQ OSAQ: module `%s` has no captured input features; skipping OSAQ preprocessing.",
                module_label,
            )
            return weight_for_quant

        work_dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
        total_rows = int(rows.shape[0])
        with self._osaq_precision_context(
            rows.device, weight_for_quant.device, cfg.device
        ):
            hessian = self._osaq_hessian_from_rows(
                rows,
                module_label=module_label,
                work_dtype=work_dtype,
            )
            if not bool(torch.count_nonzero(hessian)):
                del hessian
                diagnostics = self._osaq_skipped_diagnostics(
                    module_label,
                    layer_index,
                    rows=total_rows,
                    columns=original_cols,
                    reason="zero_energy",
                )
                named_module.state["osaq_diagnostics"] = diagnostics
                log.warning(
                    "AWQ OSAQ: module `%s` -> calibration Hessian has no energy; "
                    "skipping OSAQ preprocessing.",
                    module_label,
                )
                return weight_for_quant

            # ``hessian`` is already normalized to X^T X / T, so the paper's
            # Hessian scale is one.
            result = osaq_preprocess(
                weight_for_quant[:, :original_cols].detach(),
                hessian,
                gamma=float(cfg.gamma),
                temperature=float(cfg.temperature),
                mu1=float(cfg.mu1),
                mu2=float(cfg.mu2),
                work_dtype=work_dtype,
                device=cfg.device,
                hessian_scale=1.0,
                return_aux=False,
                _hessian_owned=True,
            )
            del hessian
        diagnostics = {
            "module": module_label,
            "layer_index": layer_index,
            "rows": total_rows,
            "columns": int(original_cols),
            "k": int(result.k),
            "total_energy": float(result.total_energy),
            "selected_energy": float(result.selected_energy),
            "energy_fraction": float(result.energy_fraction),
            "max_residual": float(result.max_residual),
            "skipped": bool(result.skipped),
            "reason": "no_spectral_energy" if result.skipped else None,
        }
        named_module.state["osaq_diagnostics"] = diagnostics
        if result.skipped:
            log.warning(
                "AWQ OSAQ: module `%s` -> spectrum has no usable energy; "
                "skipping OSAQ preprocessing.",
                module_label,
            )
            del result
            return weight_for_quant

        corrected_original = result.weight
        del result
        if original_cols == padded_cols:
            return corrected_original
        corrected = weight_for_quant.clone()
        corrected[:, :original_cols].copy_(corrected_original)
        corrected[:, original_cols:].zero_()
        return corrected

    def _apply_drq_to_module(
        self,
        named_module: NamedModule,
        name: str,
        input_feat: Optional[Dict[str, torch.Tensor]],
        weight_for_quant: torch.Tensor,
        original_cols: int,
        wq: torch.Tensor,
        pack_weight: Optional[torch.Tensor],
        scales: torch.Tensor,
        zeros: Optional[torch.Tensor],
        *,
        bits: int,
        group_size: int,
        format: FORMAT,
        cfg: DRQConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refine one module's AWQ codes on its stored grid with DRQ."""

        module_label = getattr(named_module, "full_name", None) or named_module.name
        if zeros is None:
            raise ValueError(f"AWQ DRQ requires zero points for `{module_label}`.")
        scales = scales.detach()
        zeros = zeros.detach()
        if zeros.shape != scales.shape:
            raise ValueError(
                f"AWQ DRQ zero-point shape {tuple(zeros.shape)} does not match "
                f"scale shape {tuple(scales.shape)} for `{module_label}`."
            )

        storage_dtype = awq_storage_dtype(
            scales.dtype,
            gemm=format in (FORMAT.GEMM, FORMAT.MARLIN),
        )
        stored_scales = scale_to_storage_dtype(
            scales,
            storage_dtype,
            label=f"AWQ DRQ scales for `{module_label}`",
        )
        if zeros.is_floating_point():
            zeros_logical = zeros.round().to(dtype=torch.int64)
            if not bool((zeros_logical.to(dtype=zeros.dtype) == zeros).all()):
                raise ValueError(
                    f"AWQ DRQ requires integer zero points for `{module_label}`."
                )
        else:
            zeros_logical = zeros.to(dtype=torch.int64)

        max_code = (1 << int(bits)) - 1
        group_index = int(group_size) if int(group_size) > 0 else int(original_cols)
        if pack_weight is not None:
            source = pack_weight.detach()
        else:
            source = wq.detach()
        codes = awq_affine_codes(
            source,
            stored_scales,
            zeros_logical,
            group_index,
            max_code,
        )

        offsets = (
            scaled_zero_offset(stored_scales, zeros_logical)
            if format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
            else None
        )
        code_grid = torch.arange(max_code + 1, device=codes.device)
        scales_wide = stored_scales.float()
        if offsets is None:
            grid_values = (code_grid - zeros_logical.unsqueeze(-1)) * scales_wide.unsqueeze(-1)
        else:
            grid_values = code_grid * scales_wide.unsqueeze(-1) + offsets.float().unsqueeze(-1)
        valid = torch.isfinite(grid_values.to(stored_scales.dtype)) & torch.isfinite(grid_values.to(wq.dtype))
        code_lo = torch.where(valid, code_grid, max_code + 1).amin(dim=-1)
        code_hi = torch.where(valid, code_grid, -1).amax(dim=-1)
        if group_size > 0:
            group_map = (
                torch.arange(original_cols, device=codes.device, dtype=torch.long)
                // int(group_size)
            )
        else:
            group_map = torch.zeros(
                original_cols, device=codes.device, dtype=torch.long
            )
        if not _awq_codes_within_bounds(codes, code_lo, code_hi, group_map):
            raise ValueError(
                f"AWQ DRQ initial codes for `{module_label}` fall outside the "
                "stored or replay dtype range."
            )

        rows = None
        if input_feat:
            feature = input_feat.get(name)
            if feature is None:
                full_name = getattr(named_module, "full_name", None)
                if full_name is not None:
                    feature = input_feat.get(full_name)
            if feature is None:
                feature = input_feat.get(getattr(named_module, "name", ""))
            if feature is not None and feature.numel() > 0:
                if feature.shape[-1] != original_cols:
                    raise ValueError(
                        f"AWQ DRQ activation width {feature.shape[-1]} does not match "
                        f"module input width {original_cols} for `{module_label}`."
                    )
                rows = feature.detach().reshape(-1, original_cols)
                if rows.shape[0] == 0:
                    rows = None

        work_dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
        tolerance = 0.01 if cfg.tolerance is None else float(cfg.tolerance)
        result = refine_drq(
            weight=weight_for_quant[:, :original_cols].detach(),
            codes=codes,
            scales=stored_scales,
            zeros=zeros_logical,
            g_idx=None,
            bits=int(bits),
            group_size=int(group_size),
            rows=rows,
            alpha=float(cfg.alpha),
            beta=float(cfg.beta),
            rounds=int(cfg.rounds),
            shortlist=int(cfg.shortlist),
            fractions=(1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 0.5, 1.0),
            tolerance=tolerance,
            work_dtype=work_dtype,
            search_size=int(cfg.search_size),
            check_size=int(cfg.check_size),
            seed=int(cfg.seed),
            code_lo=code_lo,
            code_hi=code_hi,
            offsets=offsets,
        )
        result_codes = result.codes
        result_weight = result.weight
        diagnostics = dict(result.diagnostics)
        del result
        refined_wq = result_weight.to(dtype=wq.dtype)
        if not _awq_all_finite_tiled(refined_wq):
            raise ValueError(
                f"AWQ DRQ refined weight for `{module_label}` overflows {wq.dtype}."
            )
        refined_pack = result_weight.to(dtype=torch.float32)
        if offsets is not None:
            # The packer recovers codes on the integer-origin scale grid and
            # writes the separately rounded offset for inference.  Compute
            # the centered reconstruction in place on the owned plane instead
            # of materializing a second full FP32 intermediate.
            refined_pack = result_codes.clone()
            refined_pack.sub_(zeros_logical.index_select(1, group_map))
            refined_pack.mul_(scales_wide.index_select(1, group_map))
        if not _awq_codes_round_trip(
            refined_pack,
            result_codes,
            stored_scales,
            zeros_logical,
            group_index,
            max_code,
        ):
            raise ValueError(
                f"AWQ DRQ refined codes for `{module_label}` do not round-trip through the AWQ packer."
            )

        diagnostics["module"] = module_label
        diagnostics["layer_index"] = getattr(named_module, "layer_index", None)
        named_module.state["drq_diagnostics"] = diagnostics
        return refined_wq, refined_pack, stored_scales, zeros

    def _apply_quant_with_features(
        self,
        named_linears: Dict[str, NamedModule],
        scales_list,
        input_feat: Optional[Dict[str, torch.Tensor]],
    ) -> None:
        """Pass scaled inputs when the selected modules use DRQ or OSAQ."""

        needs_features = any(
            self._module_drq(module) is not None or self._module_osaq(module) is not None
            for module in named_linears.values()
        )
        if input_feat is not None and needs_features:
            self.apply_quant(named_linears, scales_list, input_feat=input_feat)
        else:
            self.apply_quant(named_linears, scales_list)

    def apply_quant(
        self,
        named_linears: Dict[str, NamedModule],
        scales_list,
        input_feat: Optional[Dict[str, torch.Tensor]] = None,
    ):
        """Pseudo-quantizes selected linears and stages AWQ tensors for packing.

        An empty ``scales_list`` is the fallback path: no AWQ scale was folded
        into these modules. Use the configured fallback strategy for that path
        instead of silently staging min/max RTN regardless of the request.
        """

        start_time = time.time()
        for name, named_module in named_linears.items():
            base_title = f"Quantizing {named_module.name} in layer"
            self.draw_progress(base_title)

            linear_layer = self.resolve_quant_source_module(named_module)
            move_to(linear_layer, device=_resolve_module_exec_device(linear_layer))
            # Stage the codes at the width this module will be packed at. RCO
            # assigns widths per module through `dynamic`, so reading the global
            # `qcfg.bits` here would stage the wrong code range.
            resolved_cfg = get_resolved_module_config(named_module)
            module_bits = self._module_bits(named_module.full_name, resolved_cfg=resolved_cfg)
            module_group_size = self._module_group_size(
                named_module.full_name, resolved_cfg=resolved_cfg,
            )
            module_format = self._module_format(
                named_module.full_name, resolved_cfg=resolved_cfg,
            )

            # transformers.Conv1D (GPT-2 and friends) stores [in, out]. AWQ
            # pads and groups along the input-channel axis, so pseudo-quantize
            # in the Linear [out, in] layout, exactly like the GPTQ packer
            # (#4887).
            is_conv1d = is_transformers_conv1d(linear_layer)
            weight_for_quant = source_weight_out_in(linear_layer)

            tp_info = named_module.state.get("tp_pad_info")
            pad_cols = 0
            original_cols = weight_for_quant.shape[1]
            if isinstance(tp_info, dict):
                pad_cols = int(tp_info.get("pad_cols", 0) or 0)
                original_cols = int(tp_info.get("original_columns", original_cols))

            if pad_cols:
                pad = weight_for_quant.new_zeros(weight_for_quant.shape[0], pad_cols)
                weight_for_quant = torch.cat((weight_for_quant, pad), dim=1)

            osaq_cfg = self._module_osaq(named_module, resolved_cfg=resolved_cfg)
            if osaq_cfg is not None:
                weight_for_quant = self._apply_osaq_to_module(
                    named_module,
                    name,
                    input_feat,
                    weight_for_quant,
                    original_cols,
                    cfg=osaq_cfg,
                )

            module_sym = self._module_sym(named_module.full_name, resolved_cfg=resolved_cfg)
            fallback_strategy = (
                self._fallback_strategy_for_module(resolved_cfg, named_module.full_name)
                if not scales_list
                else None
            )
            wq, scales, zeros = self.pseudo_quantize_tensor(
                weight_for_quant,
                bits=module_bits,
                group_size=module_group_size,
                format=module_format,
                sym=module_sym,
                strategy=fallback_strategy,
            )
            # Exact FP32 reconstruction for packers that recover integer codes
            # from the weight. BF16 cannot round-trip every 8-bit asymmetric
            # code, so the narrowed replay copy is not a valid packing source.
            pack_weight = getattr(self, "pack_weight", None)
            self.pack_weight = None

            from ..quantization.gsq_scalar import gsq_enabled_for, refine_affine_scalar

            gsq = getattr(self.qcfg, "gsq", None)
            gsq_active = gsq_enabled_for(gsq, named_module.full_name)
            if gsq_active:
                group_size = (
                    module_group_size
                    if module_group_size > 0
                    else wq.shape[1]
                )
                groups = torch.arange(wq.shape[1], device=wq.device, dtype=torch.int32) // group_size
                # GSQ converts its teacher chunks to FP32 internally; pass the
                # source view so a half-precision weight does not allocate a
                # full FP32 teacher plane before the solver starts.
                fitted = refine_affine_scalar(
                    wq, scales, zeros, groups, target=weight_for_quant.detach(),
                    bits=module_bits, config=gsq,
                    packing={FORMAT.GEMM: "awq_gemm", FORMAT.GEMV: "awq_gemv",
                             FORMAT.GEMV_FAST: "awq_gemv_fast", FORMAT.LLM_AWQ: "awq_gemv_fast"}[module_format],
                    scale_dtype=(scales.dtype if module_format == FORMAT.GEMM and
                                 scales.dtype in (torch.float16, torch.bfloat16) else torch.float16),
                )
                wq, scales, zeros = fitted.weight, fitted.scales, fitted.zeros
                if not fitted.skipped:
                    # GSQ may move codes, so the pre-refinement reconstruction
                    # no longer describes the packed grid.
                    pack_weight = None
                named_module.state["gsq_diagnostics"] = {
                    "objective": "weight_mse", "before": fitted.before,
                    "after": fitted.after, "learn_scales": gsq.learn_scales,
                    "skipped": fitted.skipped,
                }

            if pad_cols:
                wq = wq[:, :original_cols]
                if pack_weight is not None:
                    pack_weight = pack_weight[:, :original_cols]
                if module_group_size > 0:
                    valid_groups = max(
                        1, math.ceil(original_cols / module_group_size)
                    )
                    scales = scales[:, :valid_groups]
                    if zeros is not None:
                        zeros = zeros[:, :valid_groups]
                else:
                    scales = scales[:, :original_cols]
                    if zeros is not None:
                        zeros = zeros[:, :original_cols]

            if not gsq_active:
                drq_cfg = self._module_drq(named_module, resolved_cfg=resolved_cfg)
                if drq_cfg is not None:
                    wq, pack_weight, scales, zeros = self._apply_drq_to_module(
                        named_module,
                        name,
                        input_feat,
                        weight_for_quant,
                        original_cols,
                        wq,
                        pack_weight,
                        scales,
                        zeros,
                        bits=module_bits,
                        group_size=module_group_size,
                        format=module_format,
                        cfg=drq_cfg,
                    )

            if is_conv1d:
                # Restore the Conv1D [in, out] storage layout for the in-place
                # weight swap below and for the AWQ packers, which transpose
                # it back into the Linear layout.
                wq = wq.t().contiguous()
                if pack_weight is not None:
                    pack_weight = pack_weight.t().contiguous()

            named_module.stream_state_payload_to_cpu(
                {
                    "q_scales": scales,
                    "q_zeros": zeros,
                },
            )
            if pack_weight is not None:
                named_module.stream_state_payload_to_cpu({"pack_wq": pack_weight})
                del pack_weight
            del scales, zeros

            if self.calculate_w_wq_diff:
                source_weight = linear_layer.weight.data
                w_wq_diff = _awq_w_wq_diff(
                    source_weight,
                    wq,
                    fp16_diff=named_module.weight.data.dtype == torch.float16,
                )

                named_module.state.update({
                    "w_wq_diff": w_wq_diff,
                })
                # EoRA's forward pass rematerializes the dense module from the
                # checkpoint into the live parameter storage. Keep an
                # independent copy so the packer still packs the scaled
                # fake-quantized weight instead of the checkpoint source.
                named_module.state.update({
                    "wq": snapshot_eora_reconstructed_weight(wq),
                })
            else:
                named_module.state.update({
                    "wq": wq,  # fp16, quantized weight but not int4 (packed qweight)
                })

            if isinstance(tp_info, dict):
                named_module.state.pop("tp_pad_info", None)

            linear_layer.weight.data = wq

            # records
            duration = time.time() - start_time

            avg_loss_value = None
            for _, layer_names, _, loss in scales_list:
                if any(named_module.name in layer_name for layer_name in layer_names):
                    avg_loss_value = loss
                    break

            if avg_loss_value is None:
                # Scaling not applied for this layer in AWQ; no meaningful loss metric.
                loss_summary = "not applicable"
            else:
                loss_summary = f"{avg_loss_value:.10f}"

            # TODO "loss" and "nsamples" may not be consistent with the semantics of gptq quantization.
            activation_stat = self._feature_stats.get(
                named_module.name,
                {},
            )
            scale_feature = self._scale_feature_by_module.get(
                named_module.name,
                named_module.name,
            )
            scale_stat = self._feature_stats.get(
                scale_feature,
                activation_stat,
            )
            retained_samples = self._feature_nsamples_for_log(scale_stat)
            stat = {
                PROCESS_LOG_NAME: self.name(),
                PROCESS_LOG_LAYER: named_module.layer_index,
                PROCESS_LOG_MODULE: named_module.name,
                MODULE_FEATURE_COLUMN: self.module_feature_summary(named_module),
                DTYPE_SIZE_COLUMN: self.module_dtype_size_summary(named_module),
                QUANT_LOG_LOSS: loss_summary,
                QUANT_LOG_NSAMPLES: f"{retained_samples}",
                "activation_raw_tokens": int(activation_stat.get("raw_tokens", 0)),
                "activation_retained_tokens": int(activation_stat.get("retained_tokens", 0)),
                "activation_batches": int(activation_stat.get("batches", 0)),
                "activation_aggregation": activation_stat.get("mode", "unknown"),
                "scale_feature": scale_feature,
                "scale_raw_tokens": int(scale_stat.get("raw_tokens", 0)),
                "scale_retained_tokens": int(scale_stat.get("retained_tokens", 0)),
                "scale_batches": int(scale_stat.get("batches", 0)),
                "scale_aggregation": scale_stat.get("mode", "unknown"),
                # QUANT_LOG_DAMP: f"{damp_percent:.5f}",
                PROCESS_LOG_TIME: f"{duration:.3f}",
                # PROCESS_LOG_FWD_TIME: f"{self.fwd_time:.3f}",
                PROCESS_USED_MEMORY: self.device_memory_report(),
            }
            with self.lock:
                self.module_names.append(f"layer-{named_module.layer_index}-{named_module.name}")
                self.log.append(stat)

            # Log the new row
            self.log_new_row(stat)

    def _sanitize_kwargs(self, inputs_kwargs, module):
        """
        Remove the arguments that are not supported in the module's
        forward pass to avoid breaking behaviour between different versions
        of transformers.

        Args:
            inputs_kwargs (`dict`):
                The input dictionary to pass to the model layer
            module (`torch.nn.Module`):
                Target module to quantize.
        """
        if _forward_accepts_var_kwargs(module):
            # The catch-all *is* the module's input list. Filtering by name
            # handed Hymba's `HymbaBlock` an empty dict, so its replay raised
            # `KeyError: 'attention_mask'` (#4891). Private keys are the
            # processor's own bookkeeping (`_awq_feature_kwargs`) and must not
            # reach the module; the retained-rows position key is the one
            # private key `_prepare_module_forward` consumes.
            return {
                k: v
                for k, v in inputs_kwargs.items()
                if not k.startswith("_") or k == _AWQ_ROTARY_POSITION_IDS
            }
        module_signature = inspect.signature(module.forward).parameters
        sanitized_kwargs = {}
        for k, v in inputs_kwargs.items():
            if k in module_signature or k == _AWQ_ROTARY_POSITION_IDS:
                sanitized_kwargs[k] = v
        return sanitized_kwargs

    def _validate_module_pack_shape(self, module: NamedModule, resolved_cfg) -> None:
        """Reject a module that no kernel of its checkpoint format can pack.

        GEMV_FAST and LLM_AWQ interleave ``out_features`` in 128-wide tiles, so
        a GQA ``k_proj``/``v_proj`` (4 x 48 = 192) or DeepSeek-V2's
        ``kv_a_proj_with_mqa`` (576) has no representation in those layouts.
        The pack step used to discover this only in finalize, after the layer
        was calibrated. Report the module and the ways out up front instead.
        """

        in_features, out_features = _awq_module_features(module.module)
        if in_features <= 0 or out_features <= 0:
            return
        kernel = self._resolve_qlinear_kernel(
            module.full_name,
            resolved_cfg=resolved_cfg,
            in_features=in_features,
            out_features=out_features,
        )
        if _kernel_shape_supported(kernel, in_features, out_features):
            return
        target_format = self._module_format(module.full_name, resolved_cfg=resolved_cfg)
        raise ValueError(
            f"AWQ FORMAT.{target_format.name} cannot pack module `{module.full_name}` "
            f"({in_features} -> {out_features}): `{kernel.__name__}` requires in_features "
            f"divisible by {list(kernel.CONSTRAINTS.in_features_divisible_by)} and "
            f"out_features divisible by {list(kernel.CONSTRAINTS.out_features_divisible_by)}. "
            "Quantize with FORMAT.GEMM, or exclude the module with a `-:` dynamic rule."
        )

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        """Registers a module with its layer state and initializes input capture buckets."""

        # entire module is skipped
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)
        # Fail on the first module the checkpoint format cannot pack, before
        # its layer is calibrated, instead of inside finalize.
        self._validate_module_pack_shape(module, resolved_cfg)

        # Track the most recent preference so the processor can decide whether
        # to fall back to simple quantization when activations are missing.
        self.fallback = normalize_fallback(fallback, self.qcfg.fallback)
        layer_state = self._get_layer_state(module.layer_index)
        with layer_state.lock:
            layer_state.modules[module.name] = module
            layer_module_ref = module.state.get("layer_module")
            if layer_state.layer_module is None and layer_module_ref is not None:
                layer_state.layer_module = layer_module_ref
            effective_layer = layer_state.layer_module or layer_module_ref
            if not layer_state.pending_modules and effective_layer is not None:
                try:
                    all_linears = find_modules(effective_layer)
                except Exception:
                    all_linears = {}
                layer_state.pending_modules.update(all_linears.keys())
            layer_state.pending_modules.add(module.name)
        with self.lock:
            # Seed a policy-requested MoE root before lifecycle forwarding.
            # This removes dependence on hook/preprocess ordering for the
            # shared pointwise input used by gate/up scale search.
            root_name = module.name.split(".", 1)[0]
            root_policy = self._feature_aggregation_policy(root_name)
            if root_policy and root_policy.get("capture_root", False):
                self.tasks.setdefault(root_name, {"inputs": [], "batch_indices": []})
            entry = self.tasks.get(module.name)
            if entry is None:
                self.tasks[module.name] = {"inputs": []}
            else:
                entry.setdefault("inputs", [])

    def prune_uncovered_module(self, module: NamedModule) -> None:
        """Remove a coverage-pruned module from its AWQ layer state.

        ``preprocess`` registered the module in ``_AWQLayerState.modules`` and
        ``pending_modules``. Left there, it kept ``pending_in_scope`` non-empty,
        so ``_quantize_layer`` never ran and every module of the layer reached
        ``pack_module`` without zero points (#4456). Dropping it from the layer
        state also keeps it out of ``_layer_input_features``: a scaling group
        that contains it loses its missing member and is skipped like any other
        group with missing features, so the dense module is never folded or
        quantized while the rest of the layer is.
        """

        with self.lock:
            super().prune_uncovered_module(module)
        layer_index = getattr(module, "layer_index", None)
        if layer_index is None:
            return
        state = self._get_layer_state(layer_index)
        with state.lock:
            state.modules.pop(module.name, None)
            state.pending_modules.discard(module.name)

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether preprocessing excluded this module from AWQ work."""

        return not self.tasks.get(module.name, False)

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that caches module input activations for AWQ."""

        def hook(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Records the module input tensor for later AWQ scale and clip search."""

            if not inp:
                return
            feature = inp
            if isinstance(feature, (tuple, list)) and feature:
                feature = feature[0]
            self._record_input_feature(name, feature)
        return hook

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Accumulates subset progress and triggers layer quantization when ready."""

        self._refresh_forward_kwargs_from_cache()
        layer_index = module.layer_index
        state = self._get_layer_state(layer_index)

        with state.lock:
            if subset is not None:
                state.modules.update(subset)
                if state.layer_module is None:
                    for candidate in subset.values():
                        layer_module_ref = candidate.state.get("layer_module")
                        if layer_module_ref is not None:
                            state.layer_module = layer_module_ref
                            break

            if subset_total is not None:
                state.subset_total = subset_total
            if subset_index is not None:
                state.processed_subsets.add(subset_index)

            if module is not None:
                state.pending_modules.discard(module.name)

            if previous_subset:
                # ``process`` runs once per module, so every worker receives the
                # same previous-subset mapping. Recomputing its weight scale for
                # each module turned one reduction per module into O(modules^2)
                # reductions and device reads per layer. Cache by identity; the
                # processed subset is immutable once handed to the next stage.
                state.previous_weight_scale = self._previous_subset_scale(state, previous_subset)

            # Only gate on modules that were scheduled for subset processing to
            # avoid early quantization while parallel workers are still running.
            pending_in_scope = state.pending_modules
            if state.modules:
                pending_in_scope = state.pending_modules.intersection(state.modules.keys())

            should_quantize = (
                not state.quantized
                and bool(state.modules)
                and not pending_in_scope
                and (
                    state.subset_total is None
                    or len(state.processed_subsets) >= state.subset_total
                )
            )

            if should_quantize:
                self._quantize_layer(layer_index, state)

    # submodule_finalized is called in reverse after all next sequential processes are called
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Delegates AWQ module packing to the shared pack helper."""

        self.pack_module(module)

    def pack_module(self, module):
        """Creates the AWQ quantized module and packs saved scales/zero-points into it."""

        # generate complete, safe to move to cpu
        # cleanup all memory or states vars persistently added by this processor
        module.stream_sync()
        # NamedModule attribute access takes the parent module lock. Do not hold
        # the processor lock here, because create_quant_module/pack_module take
        # these locks in the opposite order during EoRA finalization.
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            # The dense fake-quantized weight only feeds the diff above. Dropping
            # it here keeps the last layer's projection out of the
            # ``ModuleLooper -> processors`` cycle, where it waited for a cyclic
            # GC after ``quantize()`` returned (#4747).
            module.state.pop("wq", None)

        with self.lock:
            module.state.pop("w", None)  #
            module.state.pop("w_wq_diff", None)

            if module.state.get("q_zeros") is None:
                raise RuntimeError(
                    f"AWQProcessor: module `{module.full_name}` reached packing without "
                    "quantized zero points; its layer was finalized without quantization."
                )
            # need to clone to due to steamed pinned memory and access on diff thread
            q_zeros = module.state.pop("q_zeros").clone()
            q_scales = module.state.pop("q_scales").clone()
            # Exact FP32 reconstruction staged when the narrowed replay copy
            # cannot round-trip the packed codes.
            pack_wq = module.state.pop("pack_wq", None)
        assert q_zeros.device == CPU
        assert q_scales.device == CPU
        if pack_wq is not None:
            assert pack_wq.device == CPU
        resolved_cfg = get_resolved_module_config(module)
        packed_source = self.gptq_model.model.get_submodule(module.full_name)
        in_features, out_features = _awq_module_features(packed_source)
        # Resolve against the real module geometry so a kernel that cannot pack
        # this width falls back here instead of raising inside
        # `create_quant_module` after every layer was calibrated (#4567).
        quant_linear_cls = self._resolve_qlinear_kernel(
            module.full_name,
            resolved_cfg=resolved_cfg,
            in_features=in_features or None,
            out_features=out_features or None,
        )
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        parent_key = getattr(module, "full_name", getattr(module, "name", None))
        # replace module with quantized module
        timer = getattr(self.gptq_model, "quant_region_timer", None)
        create_start = time.perf_counter() if timer is not None else None
        with log_time_block(
                "create_quant_module",
                logger=log,
                module_name=module_label,
        ):
            with parent_module_lock(parent_key):
                qmodule = create_quant_module(
                    name=module.full_name,
                    linear_cls=quant_linear_cls,
                    bits=self._module_bits(module.full_name, resolved_cfg=resolved_cfg),
                    desc_act=self.qcfg.desc_act,
                    dynamic=self.qcfg.dynamic,
                    group_size=self.qcfg.group_size,
                    module=self.gptq_model.model,
                    submodule=module,
                    sym=self.qcfg.sym,
                    device=self.qcfg.placement.device,
                    lm_head_name=self.gptq_model.lm_head,
                    pack_dtype=self.qcfg.pack_dtype,
                    format=self.format,
                    register_buffers=False,
                    dtype=module.weight.dtype,
                    resolved_module_config=resolved_cfg,
                    install=False,
                )
        if timer is not None and create_start is not None:
            timer.record(
                "submodule_finalize_create",
                time.perf_counter() - create_start,
                source=module_label,
            )
        if qmodule is None:
            raise RuntimeError(
                f"AWQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        # pack module
        if not isinstance(qmodule, quant_linear_cls):
            raise TypeError(f"Unexpected packing kernel for `{module.full_name}`: {type(qmodule).__name__}")
        pack_start = time.perf_counter() if timer is not None else None
        with log_time_block(
                "pack",
                logger=log,
                module_name=module_label,
        ):
            with parent_module_lock(parent_key):
                if pack_wq is not None:
                    if pack_wq.shape != packed_source.weight.shape:
                        raise RuntimeError(
                            f"AWQProcessor: module `{module.full_name}` staged a "
                            f"pack weight of shape {tuple(pack_wq.shape)} for a "
                            f"weight of shape {tuple(packed_source.weight.shape)}."
                        )
                    # Pack from the exact reconstruction, not the narrowed
                    # replay copy, so the stored codes match the quantizer's.
                    packed_source.weight.data = pack_wq
                    del pack_wq
                packer_label = pack_module(
                    module=qmodule,
                    layer=packed_source,
                    name=module.full_name,
                    scales=q_scales,
                    zeros=q_zeros,
                    g_idx=None,
                    quantization=self.qcfg,
                    device=module.state.get("quant_device"),
                )
        if timer is not None and pack_start is not None:
            timer.record(
                "submodule_finalize_pack",
                time.perf_counter() - pack_start,
                source=f"{module_label} [{packer_label or 'module.pack_original'}]",
            )

        # Publish the packed kernel with one assignment; installing it before
        # packing left an unusable projection behind when packing was
        # interrupted (issue #5089).
        with parent_module_lock(parent_key):
            install_quant_module(self.gptq_model.model, module.full_name, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model as AWQ-quantized and runs shared finalization logic."""

        # set quantized state
        model.quantized = True

        model.quantize_config.method = METHOD.AWQ

        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "GPTQProcessor"

    @classmethod
    def name(cls) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "awq"

    def has_captured_input_ids(self, name: str) -> bool:
        """Reports whether a module has any non-empty captured AWQ activations."""

        entry = self.tasks.get(name) or {}
        tensors: List[torch.Tensor] = entry.get("inputs", [])
        if not tensors:
            return False
        # A bounded token-row plan keeps empty slots for zero-quota batches
        # to preserve provenance. Coverage depends on the aggregate sample.
        if "batch_row_counts" in entry:
            return any(t.numel() > 0 for t in tensors)
        return all(t.numel() > 0 for t in tensors)
