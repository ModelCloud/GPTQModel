# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Router-derived synthetic calibration for MoE GPTQ (FEED).

Clean-room implementation of the FEED construction from:

    "No Expert Left Behind: Calibrating MoE Quantization from the Router
    Itself", arXiv:2612.29854v1.

The module only builds calibration rows.  It does not define a checkpoint
layout, inference kernel, or persistent cache.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional

import torch

from ..utils.deterministic_order import deterministic_topk
from ..utils.model import MOE_TOPK_FIELD_NAMES


FEED_SUPPORTED_MODEL_TYPES = frozenset({"qwen3_moe", "qwen2_moe", "mixtral", "gpt_oss"})
# Keep each FEED work tile at 2M elements (8 MiB in FP32) so pair
# differences and the caller's row-wise norm stay bounded per tile.
_FEED_WORK_ELEMENTS = 2 << 20


def validate_feed_model_type(model_type: Optional[str]) -> None:
    if model_type not in FEED_SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"FEED: unsupported model_type `{model_type}`; supported: {sorted(FEED_SUPPORTED_MODEL_TYPES)}."
        )


@dataclass
class FeedStats:
    """Mutable counters accumulated while FEED chunks are produced."""

    zero_difference_count: int = 0
    candidate_count: int = 0
    chunk_count: int = 0
    hit_count: int = 0


@dataclass
class FeedChunk:
    """One deterministic batch of synthetic calibration rows."""

    targets: torch.Tensor
    vectors: torch.Tensor
    selected: torch.Tensor
    hit: torch.Tensor


@contextmanager
def _autocast_disabled(device: torch.device):
    """Keep FP32 construction independent of ambient autocast."""

    if device.type in ("cpu", "cuda"):
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def router_weight(router: Any) -> torch.Tensor:
    """Return a validated ``[experts, hidden]`` router weight tensor."""

    weight = getattr(router, "weight", None)
    if not torch.is_tensor(weight):
        raise ValueError("FEED: router must expose a tensor `weight`.")
    if weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise ValueError(f"FEED: router weight must have shape [experts, hidden], got {tuple(weight.shape)}.")
    if not torch.isfinite(weight).all():
        raise ValueError("FEED: router weight contains non-finite values.")
    return weight.detach()


def router_top_k(router: Any, num_experts: Optional[int] = None) -> int:
    """Return and validate the router's Top-K selection size."""

    top_k = None
    for name in MOE_TOPK_FIELD_NAMES:
        value = getattr(router, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            top_k = value
            break
    if top_k is None:
        raise ValueError("FEED: router must expose a positive integer top-k field.")
    if num_experts is None:
        num_experts = int(router_weight(router).shape[0])
    if top_k > num_experts:
        raise ValueError(f"FEED: router top-k {top_k} exceeds the expert count {num_experts}.")
    return top_k


def extract_router_logits(output: Any) -> torch.Tensor:
    """Extract finite ``[rows, experts]`` logits from a router return value."""

    logits: Optional[torch.Tensor] = None
    if isinstance(output, Mapping):
        for key in ("logits", "router_logits"):
            value = output.get(key)
            if torch.is_tensor(value) and value.is_floating_point():
                logits = value
                break
        if logits is None:
            for value in output.values():
                if torch.is_tensor(value) and value.is_floating_point():
                    logits = value
                    break
    elif isinstance(output, (tuple, list)):
        for value in output:
            if torch.is_tensor(value) and value.is_floating_point():
                logits = value
                break
    elif torch.is_tensor(output) and output.is_floating_point():
        logits = output
    if logits is None:
        raise ValueError("FEED: router returned no floating-point logits tensor.")
    if logits.ndim != 2:
        raise ValueError(f"FEED: router logits must have shape [rows, experts], got {tuple(logits.shape)}.")
    if not torch.isfinite(logits).all():
        raise ValueError("FEED: router produced non-finite logits.")
    return logits


def router_logits(
    router: Any,
    hidden_states: torch.Tensor,
    num_experts: Optional[int] = None,
) -> torch.Tensor:
    """Run the actual router and return its validated logits."""

    if not torch.is_tensor(hidden_states) or hidden_states.ndim != 2:
        raise ValueError("FEED: router inputs must be a 2-D tensor.")
    if num_experts is None:
        num_experts = int(router_weight(router).shape[0])
    with torch.no_grad(), _autocast_disabled(hidden_states.device):
        output = router(hidden_states)
    logits = extract_router_logits(output)
    if logits.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            f"FEED: router returned {logits.shape[0]} logit rows for {hidden_states.shape[0]} input rows."
        )
    if logits.shape[1] != num_experts:
        raise ValueError(f"FEED: router returned {logits.shape[1]} experts, expected {num_experts}.")
    return logits


def _pair_chunks(num_experts: int, chunk_rows: int, device: torch.device):
    """Yield ordered (i, j) index chunks for i != j, in ascending order."""

    left: list[int] = []
    right: list[int] = []
    for i in range(num_experts):
        for j in range(num_experts):
            if i == j:
                continue
            left.append(i)
            right.append(j)
            if len(left) >= chunk_rows:
                yield (
                    torch.tensor(left, dtype=torch.long, device=device),
                    torch.tensor(right, dtype=torch.long, device=device),
                )
                left.clear()
                right.clear()
    if left:
        yield (
            torch.tensor(left, dtype=torch.long, device=device),
            torch.tensor(right, dtype=torch.long, device=device),
        )


def iter_feed_chunks(
    router: Any,
    norm: Any,
    activation_dtype: torch.dtype,
    chunk_rows: int,
    *,
    stats: Optional[FeedStats] = None,
) -> Iterator[FeedChunk]:
    """Yield FEED synthetic chunks in deterministic ``(i, j)`` order.

    Pass a :class:`FeedStats` instance in ``stats`` to read the number of
    skipped zero-difference pairs and emitted candidates after consuming the
    iterator.  ``norm`` is applied independently to bounded row tiles, so it
    must preserve each row's values without mixing rows.
    """

    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError("FEED: chunk_rows must be a positive integer.")
    if not isinstance(activation_dtype, torch.dtype) or not activation_dtype.is_floating_point:
        raise ValueError("FEED: activation_dtype must be a floating-point torch dtype.")
    if not callable(norm):
        raise ValueError("FEED: norm must be callable.")
    if stats is not None and not isinstance(stats, FeedStats):
        raise TypeError("FEED: stats must be a FeedStats instance or None.")
    if stats is None:
        stats = FeedStats()

    weight = router_weight(router)
    num_experts = int(weight.shape[0])
    top_k = router_top_k(router, num_experts)
    device = weight.device
    hidden = int(weight.shape[1])
    tile_rows = max(1, _FEED_WORK_ELEMENTS // hidden)

    for pair_i, pair_j in _pair_chunks(num_experts, chunk_rows, device):
        # Process the pair chunk in bounded row tiles so neither the pair
        # difference planes nor the caller's norm can expand to the full
        # synthetic chunk.  The chunk output buffers keep the deterministic
        # pair order and exact row values; router selection still runs once
        # over the assembled chunk.
        capacity = int(pair_i.numel())
        vectors_out = targets_out = None
        offset = 0
        for start in range(0, capacity, tile_rows):
            stop = min(start + tile_rows, capacity)
            tile_i = pair_i[start:stop]
            tile_j = pair_j[start:stop]
            differences = weight[tile_i].to(dtype=torch.float32)
            differences.sub_(weight[tile_j].to(dtype=torch.float32))
            if not torch.isfinite(differences).all():
                raise ValueError("FEED: router weight differences contain non-finite values.")
            nonzero = differences.ne(0).any(dim=1)
            nonzero_count = int(nonzero.sum().item())
            skipped = differences.shape[0] - nonzero_count
            stats.zero_difference_count += skipped
            if nonzero_count == 0:
                continue
            if skipped:
                differences = differences[nonzero]
                tile_i = tile_i[nonzero]
            targets = tile_i.to(dtype=torch.long)
            row_count = differences.shape[0]
            stats.candidate_count += row_count

            with torch.no_grad(), _autocast_disabled(device):
                normalized = norm(differences)
                if not torch.is_tensor(normalized) or normalized.shape != differences.shape:
                    raise ValueError("FEED: norm must preserve the [rows, hidden] difference shape.")
                if not torch.isfinite(normalized).all():
                    raise ValueError("FEED: norm produced non-finite synthetic vectors.")
                vectors = normalized.to(dtype=torch.float32).to(device=device, dtype=activation_dtype)
                if not torch.isfinite(vectors).all():
                    raise ValueError(f"FEED: synthetic vectors overflow {activation_dtype}.")

            if vectors_out is None:
                vectors_out = torch.empty(
                    (capacity, hidden), dtype=activation_dtype, device=device
                )
                targets_out = torch.empty(capacity, dtype=torch.long, device=device)
            vectors_out[offset:offset + row_count] = vectors
            targets_out[offset:offset + row_count] = targets
            offset += row_count
            del differences, normalized, vectors

        if offset == 0:
            continue
        vectors = vectors_out[:offset]
        targets = targets_out[:offset]
        del vectors_out, targets_out
        if offset < capacity:
            # Zero-difference rows can leave the full-capacity buffers mostly
            # empty; keep only the populated rows when that happens.
            vectors = vectors.clone()
            targets = targets.clone()
        with torch.no_grad(), _autocast_disabled(device):
            logits = router_logits(router, vectors, num_experts=num_experts)
            _, selected = deterministic_topk(logits, top_k, dim=-1)
            selected = selected.to(dtype=torch.long)
            hit = (selected == targets.unsqueeze(1)).any(dim=1)
        stats.chunk_count += 1
        stats.hit_count += int(hit.sum().item())
        yield FeedChunk(
            targets=targets,
            vectors=vectors,
            selected=selected,
            hit=hit,
        )


def compute_expert_intermediate(
    experts_module: Any,
    gate_module: Any,
    up_module: Any,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Compute one expert's actual down-projection input for synthetic rows."""

    if not torch.is_tensor(rows) or rows.ndim != 2 or not rows.is_floating_point():
        raise ValueError("FEED experts: rows must be a 2-D floating-point tensor.")
    if not callable(gate_module) or not callable(up_module):
        raise ValueError("FEED experts: gate and up projections must be callable.")

    with torch.no_grad(), _autocast_disabled(rows.device):
        gate_out = gate_module(rows)
        up_out = up_module(rows)
        if not torch.is_tensor(gate_out) or not torch.is_tensor(up_out):
            raise ValueError("FEED experts: gate/up projections must return tensors.")
        if gate_out.shape != up_out.shape:
            raise ValueError(
                "FEED experts: gate and up outputs must have matching shapes, "
                f"got {tuple(gate_out.shape)} and {tuple(up_out.shape)}."
            )
        if gate_out.shape[0] != rows.shape[0]:
            raise ValueError("FEED experts: gate/up output rows must match input rows.")

        apply_gate = getattr(experts_module, "_apply_gate", None)
        if apply_gate is not None:
            if not callable(apply_gate):
                raise ValueError("FEED experts: `_apply_gate` must be callable.")
            if getattr(experts_module, "is_concatenated", True):
                fused = torch.cat((gate_out, up_out), dim=-1)
            else:
                fused = torch.stack((gate_out, up_out), dim=-1).flatten(-2)
            intermediate = apply_gate(fused)
        else:
            act_fn = getattr(experts_module, "act_fn", None)
            if not callable(act_fn):
                raise ValueError("FEED experts: experts module exposes neither `_apply_gate` nor `act_fn`.")
            intermediate = act_fn(gate_out) * up_out

        if not torch.is_tensor(intermediate):
            raise ValueError("FEED experts: activation must return a tensor.")
        if intermediate.shape[0] != rows.shape[0]:
            raise ValueError("FEED experts: intermediate rows must match input rows.")
        if not torch.isfinite(intermediate).all():
            raise ValueError("FEED experts: intermediate activation is non-finite.")
        intermediate = intermediate.to(device=rows.device, dtype=rows.dtype)
        if not torch.isfinite(intermediate).all():
            raise ValueError("FEED experts: intermediate activation overflows rows dtype.")
        return intermediate


__all__ = [
    "FEED_SUPPORTED_MODEL_TYPES",
    "FeedChunk",
    "FeedStats",
    "compute_expert_intermediate",
    "extract_router_logits",
    "iter_feed_chunks",
    "router_logits",
    "router_top_k",
    "router_weight",
    "validate_feed_model_type",
]
