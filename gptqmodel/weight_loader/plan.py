# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``TensorPlan``: how one runtime tensor is built from checkpoint tensors.

A plan names its checkpoint source keys and the ordered operations that turn
them into the runtime tensor:

* one source key, optionally decoded (MiMo) and transformed: fused-expert
  select (``expert_index``), fused split (``split_index`` / ``split_dim``,
  including a preceding HF ``Interleave`` carried by
  :class:`_SplitDimWithInterleave`), chunk with an inferred count, transpose
  (``prefer_transposed`` from an ``is_transposed`` hint);
* several source keys assembled into one tensor (``assembly``): plain concat,
  ``MergeModulelist`` stack + concat (:class:`_LazyCheckpointAssembly`,
  including the config-counted ``num_shards_attribute`` case), with
  ``lazy_zero_pad_row_suffixes`` rows zero-filled;
* a final target-shape check.

:func:`execute` runs a plan against a :class:`~.session.CheckpointSession`.
Each source tensor is read through its own targeted mmap; a direct plan at the
stored dtype on CPU is a zero-copy view. Errors keep the materialization
message format (:func:`materialization_issue_message`).

:class:`~.translate.CheckpointTranslator` produces plans; nothing here knows
model families or naming rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch


__all__ = [
    "TensorPlan",
    "append_zero_pad_rows",
    "assemble_checkpoint_tensor_parts",
    "assembly_concat_dim",
    "checkpoint_shard_or_raise",
    "execute",
    "join_tensor_name",
    "materialization_issue_message",
    "slice_fused_mx_checkpoint_tensor",
    "transform_checkpoint_tensor",
]


@dataclass(frozen=True)
class _CheckpointTranspose:
    """One-to-one transpose carried in the resolver's fourth (layout) slot.

    Keeping the marker with the selected name lets direct and grouped reads
    share the operation, including square matrices and negative axes.
    """

    dim0: int
    dim1: int
    check_dims: bool


class _SizedSplit(int):
    """HF Split selects contiguous ranges sized by the destination parameters."""

    def __new__(cls, dim: int, sizes: tuple[int, ...]):
        value = super().__new__(cls, dim)
        value.sizes = sizes
        return value

    def select(self, tensor: torch.Tensor, index: int, dim: int) -> Optional[torch.Tensor]:
        if not -tensor.ndim <= dim < tensor.ndim or tensor.shape[dim] != sum(self.sizes):
            return None
        return tensor.narrow(dim, sum(self.sizes[:index]), self.sizes[index]).contiguous()


class _SplitDimWithInterleave(int):
    """Integer split dimension carrying a preceding HF Interleave operation.

    Keeping this as an ``int`` preserves the private resolver's four-item return
    contract while allowing materialization to reproduce checkpoint conversion
    pipelines such as Inkling's ``Interleave -> Chunk``.
    """

    def __new__(cls, split_dim: int, *, interleave_dim: int, interleave_inverse: bool):
        value = super().__new__(cls, split_dim)
        value.interleave_dim = interleave_dim
        value.interleave_inverse = interleave_inverse
        return value


@dataclass(frozen=True)
class _LazyCheckpointAssembly:
    """Describe how per-expert checkpoint tensors become one runtime tensor."""

    groups: tuple[tuple[int, ...], ...]
    merge_dim: int
    concat_dim: Optional[int]


def join_tensor_name(module_path: str, rel_name: str) -> str:
    if not module_path:
        return rel_name
    if not rel_name:
        return module_path
    return f"{module_path}.{rel_name}"


def append_zero_pad_rows(
    *,
    module_path: str,
    rel_name: str,
    parts: list[torch.Tensor],
    target_shape: Optional[tuple[int, ...]],
    concat_dim: int,
    zero_pad_row_suffixes: tuple[str, ...],
) -> None:
    """Zero-fill the rows a shorter checkpoint table lacks (`lazy_zero_pad_row_suffixes`).

    Qwen4 n-gram tables: current Transformers derives prime-sized heads, which
    can make its embedding shell slightly larger than an older fixed-size
    checkpoint.
    """

    if not parts or target_shape is None or concat_dim >= parts[0].ndim:
        return

    source_shape = list(parts[0].shape)
    for part in parts[1:]:
        if part.ndim != len(source_shape) or any(
            left != right
            for axis, (left, right) in enumerate(zip(source_shape, part.shape))
            if axis != concat_dim
        ):
            return
        source_shape[concat_dim] += part.shape[concat_dim]
    if (
        concat_dim == 0
        and join_tensor_name(module_path, rel_name).endswith(zero_pad_row_suffixes)
        and len(source_shape) == len(target_shape)
        and source_shape[1:] == list(target_shape[1:])
        and source_shape[0] < target_shape[0]
    ):
        parts.append(parts[0].new_zeros((target_shape[0] - source_shape[0], *target_shape[1:])))


def assembly_concat_dim(assembly: int | _LazyCheckpointAssembly) -> Optional[int]:
    if isinstance(assembly, _LazyCheckpointAssembly):
        return assembly.concat_dim
    return assembly


def assemble_checkpoint_tensor_parts(
    parts: list[torch.Tensor],
    assembly: int | _LazyCheckpointAssembly,
) -> torch.Tensor:
    """Apply ordinary concatenation or MergeModulelist-style assembly."""

    if not isinstance(assembly, _LazyCheckpointAssembly):
        return torch.cat(parts, dim=assembly).contiguous()

    merged_groups = [
        torch.stack([parts[index] for index in group], dim=assembly.merge_dim).contiguous()
        for group in assembly.groups
    ]
    if assembly.concat_dim is None:
        if len(merged_groups) != 1:
            raise ValueError("MergeModulelist assembly without Concatenate produced multiple groups")
        return merged_groups[0]
    return torch.cat(merged_groups, dim=assembly.concat_dim).contiguous()


def slice_fused_mx_checkpoint_tensor(
    tensor: torch.Tensor,
    *,
    expert_index: Optional[int],
    split_index: Optional[int],
    split_dim: Optional[int],
) -> Optional[torch.Tensor]:
    """Select one expert/split from a fused MXFP4 blocks or scales tensor."""

    sized_split = split_dim if isinstance(split_dim, _SizedSplit) else None
    if expert_index is not None:
        if tensor.shape[0] <= expert_index:
            return None
        tensor = tensor[expert_index]
        if split_dim is not None and split_dim > 0:
            split_dim -= 1
    if split_index is not None and split_dim is not None:
        if sized_split is not None:
            return sized_split.select(tensor, split_index, int(split_dim))
        if tensor.shape[split_dim] % 2:
            return None
        tensor = tensor.chunk(2, dim=split_dim)[split_index]
    return tensor.contiguous()


def transform_checkpoint_tensor(
    tensor: torch.Tensor,
    *,
    expert_index: Optional[int],
    split_index: Optional[int],
    split_dim: Optional[int],
    expected_shape: Optional[tuple[int, ...]] = None,
    prefer_transposed: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """Slice fused checkpoint tensors into the tensor layout expected by the shell module."""

    if isinstance(split_dim, _CheckpointTranspose):
        # A square matrix gives no shape cue. An unconditional Transpose must
        # still run once, while a shape-conditional one must preserve it.
        if not split_dim.check_dims or (expected_shape is not None and tuple(tensor.shape) != expected_shape):
            if not all(-tensor.ndim <= dim < tensor.ndim for dim in (split_dim.dim0, split_dim.dim1)):
                return None
            tensor = tensor.transpose(split_dim.dim0, split_dim.dim1)
        if expected_shape is not None and tuple(tensor.shape) != expected_shape:
            return None
        return tensor.contiguous()

    interleave_dim = getattr(split_dim, "interleave_dim", None)
    interleave_inverse = bool(getattr(split_dim, "interleave_inverse", False))
    effective_split_dim = int(split_dim) if split_dim is not None else None

    def apply_interleave(candidate: torch.Tensor, dim: int) -> Optional[torch.Tensor]:
        """Apply HF's two-way Interleave operation without changing tensor shape."""
        if dim < 0:
            dim += candidate.ndim
        if dim < 0 or dim >= candidate.ndim or candidate.shape[dim] % 2:
            return None

        shape = list(candidate.shape)
        if interleave_inverse:
            shape[dim : dim + 1] = [2, shape[dim] // 2]
        else:
            shape[dim : dim + 1] = [shape[dim] // 2, 2]
        return candidate.reshape(shape).transpose(dim, dim + 1).reshape(candidate.shape).contiguous()

    # If a converter acts on the leading expert axis, it must run before
    # selecting an expert. Other dimensions can be adjusted after slicing,
    # avoiding a copy of the complete packed expert tensor.
    if expert_index is not None and interleave_dim == 0:
        tensor = apply_interleave(tensor, interleave_dim)
        if tensor is None:
            return None
        interleave_dim = None

    if expert_index is not None:
        if tensor.shape[0] <= expert_index:
            return None
        # Fused expert checkpoints store the expert axis first; peel it off before
        # reasoning about split dimensions or transpose decisions.
        tensor = tensor[expert_index].contiguous()
        # Removing the expert axis shifts positive converter dimensions left.
        if interleave_dim is not None and interleave_dim > 0:
            interleave_dim -= 1
        if effective_split_dim is not None and effective_split_dim > 0:
            effective_split_dim -= 1

    if interleave_dim is not None:
        tensor = apply_interleave(tensor, interleave_dim)
        if tensor is None:
            return None

    if isinstance(split_dim, _SizedSplit):
        tensor = split_dim.select(tensor, split_index, effective_split_dim)
        if tensor is None or (expected_shape is not None and tuple(tensor.shape) != tuple(expected_shape)):
            return None
        return tensor

    if expected_shape is None:
        if split_index is not None:
            if effective_split_dim is None or tensor.shape[effective_split_dim] % 2 != 0:
                return None
            tensor = tensor.chunk(2, dim=effective_split_dim)[split_index].contiguous()
        return tensor

    expected_shape = tuple(expected_shape)

    def try_candidate(candidate: torch.Tensor, *, used_transpose: bool) -> Optional[torch.Tensor]:
        if split_index is None:
            if tuple(candidate.shape) == expected_shape:
                return candidate.contiguous()
            return None

        preferred_dims: list[int] = []
        mapped_split_dim = effective_split_dim
        if (
            used_transpose
            and candidate.ndim == 2
            and effective_split_dim is not None
            and 0 <= effective_split_dim < 2
        ):
            # The resolver hint is expressed in the checkpoint's native layout.
            # Once we transpose a 2D candidate, the split dimension flips too.
            mapped_split_dim = 1 - effective_split_dim
        if mapped_split_dim is not None and 0 <= mapped_split_dim < candidate.ndim:
            preferred_dims.append(mapped_split_dim)
        preferred_dims.extend(dim for dim in range(candidate.ndim) if dim not in preferred_dims)

        for dim in preferred_dims:
            split_counts = []
            expected_dim = expected_shape[dim] if dim < len(expected_shape) else None
            if expected_dim:
                inferred_split_count = candidate.shape[dim] // expected_dim
                if (
                    inferred_split_count > 1
                    and candidate.shape[dim] % expected_dim == 0
                    and inferred_split_count not in split_counts
                ):
                    split_counts.append(inferred_split_count)
            if 2 not in split_counts:
                split_counts.append(2)

            for split_count in split_counts:
                if split_index >= split_count or candidate.shape[dim] % split_count != 0:
                    continue
                split_tensor = candidate.chunk(split_count, dim=dim)[split_index].contiguous()
                if tuple(split_tensor.shape) == expected_shape:
                    return split_tensor

        return None

    # Some checkpoints store expert projections as (out, in) while others store
    # them as (in, out). Try one layout at a time so the transpose copy is only
    # materialized when the first candidate cannot satisfy the target shape.
    if tensor.ndim == 2 and prefer_transposed is True:
        # Honor explicit layout hints first; fall back only if shape/split checks fail.
        transposed = tensor.transpose(0, 1).contiguous()
        matched = try_candidate(transposed, used_transpose=True)
        if matched is not None:
            return matched
        return try_candidate(tensor, used_transpose=False)

    # Most checkpoint tensors already match the shell shape; avoid an eager transpose copy.
    matched = try_candidate(tensor, used_transpose=False)
    if matched is not None or tensor.ndim != 2 or tensor.shape[0] == tensor.shape[1]:
        return matched

    # Last resort for rectangular weights whose checkpoint layout is opposite of the shell.
    transposed = tensor.transpose(0, 1).contiguous()
    return try_candidate(transposed, used_transpose=True)


def materialization_issue_message(
    *,
    phase: str,
    kind: str,
    module_path: str,
    rel_name: str,
    reason: str,
    full_name: Optional[str] = None,
    source_shape: Optional[tuple[int, ...]] = None,
    target_shape: Optional[tuple[int, ...]] = None,
    expert_index: Optional[int] = None,
    split_index: Optional[int] = None,
    split_dim: Optional[int] = None,
) -> str:
    """Build a consistent error message for checkpoint-backed materialization failures."""

    details = []
    if full_name is not None:
        details.append(f"checkpoint={full_name}")
    if source_shape is not None:
        details.append(f"source_shape={source_shape}")
    if target_shape is not None:
        details.append(f"target_shape={target_shape}")
    if expert_index is not None:
        details.append(f"expert_index={expert_index}")
    if split_index is not None:
        details.append(f"split_index={split_index}")
    if split_dim is not None:
        details.append(f"split_dim={split_dim}")

    suffix = f" ({', '.join(details)})" if details else ""
    return (
        f"CheckpointSource: {phase} {kind} `{rel_name}` under `{module_path or '<root>'}`: "
        f"{reason}{suffix}"
    )


# decode(full_name, tensor, *, target_dtype) -> tensor
Decoder = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class TensorPlan:
    """Source keys plus the ordered operations that build one runtime tensor."""

    sources: Tuple[str, ...]
    # Error context (``materialization_issue_message``).
    phase: str
    kind: str
    module_path: str
    rel_name: str
    target_shape: Optional[tuple[int, ...]] = None
    target_dtype: Optional[torch.dtype] = None
    # Single-source transforms.
    expert_index: Optional[int] = None
    split_index: Optional[int] = None
    split_dim: Optional[int] = None
    prefer_transposed: Optional[bool] = None
    # Multi-source assembly: concat dim or _LazyCheckpointAssembly (None = single source).
    assembly: object = None
    zero_pad_row_suffixes: Tuple[str, ...] = ()
    # Storage decoder applied to each raw source tensor (MiMo).
    decode: Optional[Decoder] = None

    @property
    def is_assembly(self) -> bool:
        return self.assembly is not None


def checkpoint_shard_or_raise(
    session,
    full_name: str,
    *,
    phase: str,
    kind: str,
    module_path: str,
    rel_name: str,
    target_shape: Optional[tuple[int, ...]],
    expert_index: Optional[int] = None,
    split_index: Optional[int] = None,
    split_dim: Optional[int] = None,
) -> str:
    """Return the shard holding `full_name`, or raise the shared missing-shard error."""

    shard = session.weight_map.get(full_name)
    if shard is None:
        raise RuntimeError(materialization_issue_message(
            phase=phase,
            kind=kind,
            module_path=module_path,
            rel_name=rel_name,
            reason="checkpoint tensor mapping resolved to a missing shard",
            full_name=full_name,
            target_shape=target_shape,
            expert_index=expert_index,
            split_index=split_index,
            split_dim=split_dim,
        ))
    return shard


def _decoded(plan: TensorPlan, session, full_name: str) -> torch.Tensor:
    tensor = session.read_one(full_name)
    if plan.decode is not None:
        tensor = plan.decode(full_name, tensor, target_dtype=plan.target_dtype)
    return tensor


def _execute_assembly(plan: TensorPlan, session) -> torch.Tensor:
    """Read, decode and assemble every checkpoint part of one concatenated target tensor."""

    parts = []
    for full_name in plan.sources:
        checkpoint_shard_or_raise(
            session,
            full_name,
            phase=plan.phase,
            kind=plan.kind,
            module_path=plan.module_path,
            rel_name=plan.rel_name,
            target_shape=plan.target_shape,
        )
        parts.append(_decoded(plan, session, full_name))

    concat_dim = assembly_concat_dim(plan.assembly)
    if concat_dim is not None:
        append_zero_pad_rows(
            module_path=plan.module_path,
            rel_name=plan.rel_name,
            parts=parts,
            target_shape=plan.target_shape,
            concat_dim=concat_dim,
            zero_pad_row_suffixes=plan.zero_pad_row_suffixes,
        )
    try:
        tensor = assemble_checkpoint_tensor_parts(parts, plan.assembly)
    except Exception as exc:
        raise RuntimeError(materialization_issue_message(
            phase=plan.phase,
            kind=plan.kind,
            module_path=plan.module_path,
            rel_name=plan.rel_name,
            reason=f"checkpoint tensors could not be concatenated: {exc}",
            full_name=", ".join(plan.sources),
            target_shape=plan.target_shape,
        )) from exc

    if plan.target_shape is not None and tuple(tensor.shape) != plan.target_shape:
        raise RuntimeError(materialization_issue_message(
            phase=plan.phase,
            kind=plan.kind,
            module_path=plan.module_path,
            rel_name=plan.rel_name,
            reason="concatenated checkpoint tensor shape does not match target tensor",
            full_name=", ".join(plan.sources),
            source_shape=tuple(tensor.shape),
            target_shape=plan.target_shape,
        ))
    return tensor


def _execute_single(plan: TensorPlan, session) -> torch.Tensor:
    """Read one checkpoint tensor and reshape it into the target layout."""

    (full_name,) = plan.sources
    checkpoint_tensor = _decoded(plan, session, full_name)
    tensor = transform_checkpoint_tensor(
        checkpoint_tensor,
        expert_index=plan.expert_index,
        split_index=plan.split_index,
        split_dim=plan.split_dim,
        expected_shape=plan.target_shape,
        prefer_transposed=plan.prefer_transposed,
    )
    if tensor is None:
        reason = "checkpoint tensor could not be reshaped into the target layout"
        source_shape = tuple(checkpoint_tensor.shape)
    elif plan.target_shape is not None and tuple(tensor.shape) != plan.target_shape:
        reason = "target tensor shape does not match the transformed checkpoint tensor"
        source_shape = tuple(tensor.shape)
    else:
        return tensor
    raise RuntimeError(materialization_issue_message(
        phase=plan.phase,
        kind=plan.kind,
        module_path=plan.module_path,
        rel_name=plan.rel_name,
        reason=reason,
        full_name=full_name,
        source_shape=source_shape,
        target_shape=plan.target_shape,
        expert_index=plan.expert_index,
        split_index=plan.split_index,
        split_dim=plan.split_dim,
    ))


def execute(
    plan: TensorPlan,
    session,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Build ``plan``'s tensor from ``session``; optional final device / dtype move."""

    tensor = _execute_assembly(plan, session) if plan.is_assembly else _execute_single(plan, session)
    if device is not None or dtype is not None:
        tensor = tensor.to(device=device, dtype=dtype)
    return tensor
