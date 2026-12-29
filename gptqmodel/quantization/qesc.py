# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room QESC router calibration helpers.

QESC is a calibration-time procedure: a frozen teacher mask selects experts
from full-precision router logits, and an FP32 router copy is optimized so that
the quantized-prefix logits match the teacher logits on those selected experts.
This module contains only the mathematical kernel and teacher-capture helpers;
the GPTQ expert solve and packing reuse the ordinary GPTQ path.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from ..utils.deterministic_order import deterministic_topk


_QESC_VARIANTS = ("frozen_teacher", "shared_w")


def _validate_variant(variant: str) -> None:
    if variant not in _QESC_VARIANTS:
        raise ValueError(
            f"QESC variant must be one of {_QESC_VARIANTS}, got {variant!r}."
        )


def qesc_teacher_mask(logits: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return Top-K teacher logits and expert indices with stable tie ordering.

    Ties resolve to the lower expert index by ``deterministic_topk``, matching
    the repository's deterministic-ordering contract.
    """
    if logits.ndim < 2:
        raise ValueError("qesc_teacher_mask expects router logits with a trailing expert axis")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    if top_k > logits.shape[-1]:
        raise ValueError(
            f"QESC teacher top-k ({top_k}) exceeds the number of experts ({logits.shape[-1]})."
        )
    if not torch.isfinite(logits).all():
        raise ValueError("QESC teacher logits contain non-finite values.")
    if logits.dtype == torch.float64:
        # deterministic_topk's int64 key path is limited to <=32-bit floats.
        # A stable descending sort preserves input order for equal values, so
        # lower expert indices win ties at every device.
        sorted_values, sorted_indices = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        values = sorted_values[..., :top_k]
        indices = sorted_indices[..., :top_k]
    else:
        values, indices = deterministic_topk(logits.float(), top_k, dim=-1, largest=True)
    return values, indices


def qesc_calibrate_router(
    teacher_logits: Optional[torch.Tensor],
    student_inputs: torch.Tensor,
    initial_weight: torch.Tensor,
    *,
    top_k: int,
    steps: int = 20,
    variant: str = "frozen_teacher",
    teacher_inputs: Optional[torch.Tensor] = None,
    teacher_top_values: Optional[torch.Tensor] = None,
    teacher_top_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimize a router copy against frozen-teacher Top-K logits.

    Returns ``(weight, initial_loss)``. ``weight`` is cast back to the dtype of
    ``initial_weight``; the optimization itself runs in FP32 (or FP64 when the
    source copy is FP64 so independent double-precision oracles stay exact).
    """
    _validate_variant(variant)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"QESC steps must be a non-negative integer, got {steps!r}.")
    if not torch.isfinite(student_inputs).all() or not torch.isfinite(initial_weight).all():
        raise ValueError("QESC student inputs or router weights contain non-finite values.")
    if teacher_top_values is None and teacher_top_indices is None:
        if teacher_logits is None:
            raise ValueError("QESC calibration requires teacher logits or a precomputed top-k mask.")
        if not torch.isfinite(teacher_logits).all():
            raise ValueError("QESC teacher logits contain non-finite values.")
    else:
        if teacher_top_values is None or teacher_top_indices is None:
            raise ValueError(
                "QESC teacher_top_values and teacher_top_indices must be provided together."
            )
        if not torch.isfinite(teacher_top_values).all():
            raise ValueError("QESC teacher top-k values contain non-finite values.")
        if teacher_top_indices.shape != teacher_top_values.shape:
            raise ValueError("QESC teacher top-k values and indices must have the same shape.")

    original_dtype = initial_weight.dtype
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    device = initial_weight.device
    student_inputs = student_inputs.to(device=device, dtype=compute_dtype)
    initial_weight = initial_weight.to(device=device, dtype=compute_dtype)

    if student_inputs.ndim != 2:
        raise ValueError("QESC router calibration expects a 2-D [tokens, features] student input.")
    experts = initial_weight.shape[0]
    if top_k > experts:
        raise ValueError(
            f"QESC teacher top-k ({top_k}) exceeds the number of experts ({experts})."
        )
    n_rows = student_inputs.shape[0]
    if teacher_top_indices is not None:
        if teacher_top_indices.ndim != 2:
            raise ValueError("QESC teacher top-k indices must be 2-D.")
        if teacher_top_indices.shape[0] != n_rows:
            raise ValueError("QESC teacher and student row counts must match.")
        if teacher_top_indices.numel() > 0:
            if teacher_top_indices.min().item() < 0:
                raise ValueError("QESC teacher top-k indices contain negative values.")
            if teacher_top_indices.max().item() >= experts:
                raise ValueError("QESC teacher top-k indices exceed the router expert count.")
    else:
        if teacher_logits.ndim != 2:
            raise ValueError("QESC router calibration expects 2-D [tokens, features] tensors.")
        if teacher_logits.shape[0] != n_rows:
            raise ValueError("QESC teacher and student row counts must match.")
        if teacher_logits.shape[1] != experts:
            raise ValueError(
                f"QESC teacher logits expert width {teacher_logits.shape[1]} does not match "
                f"router weight experts {experts}."
            )
    expected_shape = (experts, student_inputs.shape[1])
    if tuple(initial_weight.shape) != expected_shape:
        raise ValueError(
            f"QESC router weight shape {tuple(initial_weight.shape)} does not match "
            f"[experts, hidden] = {expected_shape}."
        )
    if student_inputs.shape[1] != initial_weight.shape[1]:
        raise ValueError("QESC student input width does not match router weight width.")

    if teacher_top_indices is None:
        teacher_logits = teacher_logits.to(device=device, dtype=compute_dtype)
        top_values, top_indices = qesc_teacher_mask(teacher_logits, top_k)
    else:
        top_values = teacher_top_values.to(device=device, dtype=compute_dtype)
        top_indices = teacher_top_indices.to(device=device, dtype=torch.int64)
        if top_indices.shape[1] != top_k:
            raise ValueError(
                f"QESC teacher top-k width {top_indices.shape[1]} does not match top_k={top_k}."
            )
    n_rows = student_inputs.shape[0]
    k = top_indices.shape[1]
    if n_rows == 0:
        raise ValueError("QESC router calibration received zero token rows.")

    if variant == "shared_w":
        if teacher_inputs is None:
            raise ValueError("QESC shared_w control requires teacher_inputs.")
        if teacher_logits is None:
            raise ValueError("Qesc shared_w control requires teacher_logits.")
        teacher_logits = teacher_logits.to(device=device, dtype=compute_dtype)
        teacher_inputs = teacher_inputs.to(device=device, dtype=compute_dtype)
        if teacher_inputs.shape != student_inputs.shape:
            raise ValueError("QESC shared_w teacher/student input shapes must match.")
    elif teacher_inputs is not None:
        teacher_inputs = teacher_inputs.to(device=device, dtype=compute_dtype)

    weight = initial_weight.clone()

    def _selected_logits(logits: torch.Tensor) -> torch.Tensor:
        return logits.gather(-1, top_indices)

    def _loss(current_weight: torch.Tensor) -> torch.Tensor:
        student = student_inputs @ current_weight.T
        if variant == "shared_w":
            target = _selected_logits(teacher_inputs @ current_weight.T)
        else:
            target = top_values
        diff = _selected_logits(student) - target
        return diff.square().sum() / (n_rows * k)

    initial_loss = _loss(weight)
    norm_sq = student_inputs.square().sum()
    if norm_sq.item() == 0.0 or steps == 0:
        return weight.to(dtype=original_dtype), initial_loss.detach()

    for _ in range(steps):
        student = student_inputs @ weight.T
        if variant == "shared_w":
            target = _selected_logits(teacher_inputs @ weight.T)
            right = student_inputs - teacher_inputs
        else:
            target = top_values
            right = student_inputs
        diff = _selected_logits(student) - target
        delta = torch.zeros_like(student)
        delta.scatter_(-1, top_indices, diff)
        grad = (delta.T @ right) * (2.0 / (n_rows * k))
        alpha = (n_rows * k) / (2.0 * norm_sq)
        weight = weight - alpha * grad

    return weight.to(dtype=original_dtype), initial_loss.detach()


def apply_router_calibration(
    router: torch.nn.Module,
    teacher_batch: Dict[str, Any],
    student_inputs: torch.Tensor,
    *,
    top_k: int,
    steps: int = 20,
    variant: str = "frozen_teacher",
) -> torch.Tensor:
    """Update a router's weight in place from one teacher/student batch.

    The live parameter keeps its dtype and shape. Optimization runs on a
    separate FP32 (or FP64) copy and is cast back before assignment.
    """
    weight = getattr(router, "weight", None)
    if not isinstance(weight, torch.nn.Parameter):
        raise ValueError("QESC router calibration requires a router with a 2-D `weight` parameter.")
    teacher_logits = teacher_batch.get("logits")
    teacher_inputs = teacher_batch.get("inputs")
    updated, _ = qesc_calibrate_router(
        teacher_logits,
        student_inputs,
        weight.detach(),
        top_k=top_k,
        steps=steps,
        variant=variant,
        teacher_inputs=teacher_inputs,
        teacher_top_values=teacher_batch.get("top_values"),
        teacher_top_indices=teacher_batch.get("top_indices"),
    )
    with torch.no_grad():
        weight.data.copy_(updated.to(device=weight.device, dtype=weight.dtype))
    return updated


def find_routers(model: torch.nn.Module) -> List[Tuple[str, torch.nn.Module]]:
    """Find learned router modules without relying on a model-specific name.

    The heuristic recognizes modules whose class name carries ``Router``/``Gate``
    or that expose ``top_k`` alongside a 2-D weight, as well as plain linear
    modules whose attribute path ends in ``router``. Callers must validate
    router outputs; unknown signatures fail closed.
    """
    routers: List[Tuple[str, torch.nn.Module]] = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
            continue
        type_name = type(module).__name__
        leaf_name = name.rsplit(".", 1)[-1].lower()
        named_router = (
            leaf_name == "router"
            or leaf_name.startswith("router_")
            or leaf_name.endswith("_router")
        )
        if (
            "Router" in type_name
            or type_name.endswith("Gate")
            or getattr(module, "top_k", None) is not None
            or named_router
        ):
            routers.append((name, module))
    return routers


def validate_qesc_router(router: torch.nn.Module) -> None:
    """Reject router semantics that the plain-logit QESC objective cannot match.

    The objective updates only the router weight and uses unmodified logits for
    TopK selection. A learned bias or grouped TopK changes the actual expert
    set, so silently accepting it would calibrate against the wrong mask.
    """

    for module in router.modules():
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            raise NotImplementedError(
                "QESC router calibration does not support router bias; "
                "use a bias-free router or a plain logit router."
            )
    if getattr(router, "bias", None) is not None:
        raise NotImplementedError(
            "QESC router calibration does not support router bias; "
            "use a bias-free router or a plain logit router."
        )
    for name in ("e_score_correction_bias", "expert_bias"):
        bias = getattr(router, name, None)
        if torch.is_tensor(bias) and torch.count_nonzero(bias).item() != 0:
            raise NotImplementedError(
                f"QESC router calibration does not support non-zero {name}."
            )
    groups = None
    for name in ("num_group", "n_group", "num_expert_group"):
        value = getattr(router, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            groups = value
            break
    topk_group = getattr(router, "topk_group", None)
    if (
        isinstance(groups, int)
        and groups > 1
        and not (isinstance(topk_group, int) and topk_group >= groups)
    ):
        raise NotImplementedError(
            "QESC router calibration does not support group-limited TopK routing."
        )


def _extract_logits(
    output: Any,
    *,
    rows: int,
    experts: int,
    context: str,
) -> torch.Tensor:
    """Find the floating router-logits tensor in a router output.

    Several MoE ports return tuples whose first elements are indices or routing
    weights. Accept only a floating tensor shaped ``[rows, experts]`` (allowing
    a leading batch/sequence shape) so an unsupported signature fails closed.
    """
    candidates = [output] if isinstance(output, torch.Tensor) else list(output) if isinstance(output, (tuple, list)) else []
    for candidate in candidates:
        if not isinstance(candidate, torch.Tensor) or not candidate.is_floating_point():
            continue
        if candidate.shape[-1] != experts:
            continue
        if candidate.numel() != rows * experts:
            continue
        return candidate.reshape(-1, experts)
    raise TypeError(
        f"QESC {context} could not identify router logits with shape "
        f"[rows, {experts}] (rows={rows}); router output must expose a floating "
        "logits tensor. Unsupported router signatures fail closed."
    )


def collect_qesc_teacher_cache(
    model: torch.nn.Module,
    batches: Iterable[Dict[str, Any]],
    *,
    top_k: int,
    device: Optional[torch.device] = None,
    variant: str = "frozen_teacher",
) -> Dict[int, Dict[int, Dict[str, torch.Tensor]]]:
    """Capture pre-quantization router targets, excluding padding rows.

    Frozen-teacher calibration stores only the Top-K values and indices, so
    memory scales with ``tokens * K`` rather than ``tokens * experts``. The
    ``shared_w`` negative control also stores the full logits and inputs.
    Returns ``{id(router): {batch_index: payload}}``.
    The tensors are detached CPU copies so the cache never retains a live model
    graph or accelerator memory.
    """
    _validate_variant(variant)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    routers = find_routers(model)
    if not routers:
        raise ValueError("QESC teacher capture found no router modules.")
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    router_ids = {id(module) for _, module in routers}
    cache: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {
        rid: {} for rid in router_ids
    }
    batch_count = 0
    active_batch: Dict[str, Any] = {"mask": None}
    hooks = []

    def _make_hook(module: torch.nn.Module):
        rid = id(module)

        def hook(_module, args, kwargs, output):
            extra_tensors = [value for value in tuple(args[1:]) if torch.is_tensor(value)]
            for key, value in kwargs.items():
                if key in ("hidden_states", "x", "attention_mask", "padding_mask"):
                    continue
                if torch.is_tensor(value):
                    extra_tensors.append(value)
            if extra_tensors:
                raise NotImplementedError(
                    "QESC teacher capture only supports routers whose selection "
                    "depends on the hidden input and router weight alone."
                )
            inputs = None
            if args and isinstance(args[0], torch.Tensor):
                inputs = args[0]
            else:
                for key in ("hidden_states", "x"):
                    if isinstance(kwargs.get(key), torch.Tensor):
                        inputs = kwargs[key]
                        break
            if inputs is None:
                raise ValueError("QESC teacher capture saw a router without tensor input")
            experts = _module.weight.shape[0]
            inputs = inputs.reshape(-1, inputs.shape[-1])
            logits = _extract_logits(
                output,
                rows=inputs.shape[0],
                experts=experts,
                context="teacher capture",
            )
            mask = active_batch.get("mask")
            if mask is not None:
                valid = mask.reshape(-1).to(device=inputs.device, dtype=torch.bool)
                if valid.numel() != inputs.shape[0]:
                    raise ValueError(
                        "QESC teacher capture attention mask row count "
                        f"({valid.numel()}) does not match router rows ({inputs.shape[0]})."
                    )
                inputs = inputs[valid]
                logits = logits[valid]
            if variant == "frozen_teacher":
                top_values, top_indices = qesc_teacher_mask(logits, top_k)
                value_dtype = (
                    torch.float64 if logits.dtype == torch.float64 else torch.float32
                )
                index_dtype = (
                    torch.int16
                    if experts <= torch.iinfo(torch.int16).max
                    else torch.int32
                    if experts <= torch.iinfo(torch.int32).max
                    else torch.int64
                )
                payload = {
                    "top_values": top_values.detach().to(device="cpu", dtype=value_dtype),
                    "top_indices": top_indices.detach().to(device="cpu", dtype=index_dtype),
                }
            else:
                value_dtype = (
                    torch.float64 if logits.dtype == torch.float64 else torch.float32
                )
                payload = {
                    "logits": logits.detach().to(device="cpu", dtype=value_dtype),
                    "inputs": inputs.detach().to(device="cpu", dtype=value_dtype),
                }
            if rid in active_batch:
                raise ValueError(
                    f"QESC teacher capture observed router {_module.__class__.__name__} "
                    "more than once in a single forward; shared or repeated routers "
                    "are not supported."
                )
            active_batch[rid] = payload

        return hook

    for _, module in routers:
        validate_qesc_router(module)
    for _, module in routers:
        hooks.append(module.register_forward_hook(_make_hook(module), with_kwargs=True))

    training_states = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.no_grad():
            for batch_index, raw_batch in enumerate(batches):
                batch_count = batch_index + 1
                batch = dict(raw_batch)
                active_batch.clear()
                active_batch["mask"] = None
                mask = batch.get("attention_mask")
                if mask is not None:
                    active_batch["mask"] = mask.to(device=device)
                if "hidden" in batch:
                    hidden = batch["hidden"].to(device=device)
                    model(hidden)
                else:
                    ids = batch.get("input_ids")
                    if ids is None and batch.get("inputs_embeds") is None:
                        raise ValueError(
                            "QESC teacher capture requires each batch to provide "
                            "`input_ids`, `inputs_embeds` or `hidden`."
                        )
                    model_kwargs = {"use_cache": False}
                    for key in (
                        "input_ids",
                        "inputs_embeds",
                        "attention_mask",
                        "position_ids",
                        "position_embeddings",
                        "past_key_values",
                        "cache",
                    ):
                        value = batch.get(key)
                        if value is not None:
                            model_kwargs[key] = (
                                value.to(device=device) if torch.is_tensor(value) else value
                            )
                    model(**model_kwargs)
                for rid, payload in active_batch.items():
                    if not isinstance(rid, int):
                        continue
                    if rid in cache:
                        cache[rid][batch_index] = payload
    finally:
        for handle in hooks:
            handle.remove()
        for module, was_training in training_states.items():
            module.train(was_training)
    if batch_count == 0:
        raise ValueError("QESC teacher capture requires at least one calibration batch.")
    for per_batch in cache.values():
        if len(per_batch) != batch_count:
            raise ValueError(
                "QESC teacher capture did not observe every router on every batch "
                f"(observed {len(per_batch)}/{batch_count})."
            )
    return cache


def clear_qesc_teacher_cache(cache: Optional[Dict[int, Dict[int, Dict[str, torch.Tensor]]]]) -> None:
    if not cache:
        return
    for per_batch in cache.values():
        per_batch.clear()
    cache.clear()


__all__ = [
    "QESC_VARIANTS",
    "apply_router_calibration",
    "clear_qesc_teacher_cache",
    "collect_qesc_teacher_cache",
    "find_routers",
    "qesc_calibrate_router",
    "qesc_teacher_mask",
    "validate_qesc_router",
]

QESC_VARIANTS = _QESC_VARIANTS
