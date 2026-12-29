# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Runtime glue for FEED (router-guided MoE calibration).

The mathematical synthesis and routing live in ``gptqmodel.quantization.feed``.
This module owns only the layer/subset lifecycle: it reads the real expert
counts after the native forward, adds synthetic rows to the GPTQ tasks, and
stages down-projection inputs until the down subset is processed.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn

from ..models.module_plan import _model_module_plan
from ..quantization.config import FeedConfig
from ..quantization.feed import (
    FEED_SUPPORTED_MODEL_TYPES,
    FeedStats,
    compute_expert_intermediate,
    iter_feed_chunks,
)
from ..utils.logger import setup_logger
from ..utils.model import MOE_TOPK_FIELD_NAMES
from ..utils.p2p import safe_move_to


log = setup_logger()

_PROJECTION_ROLES = ("gate", "up", "down")


def _task_module(task: Any) -> nn.Module:
    """Return the task's live module without disturbing deferred quant sources.

    AUTO_NF12 swaps a named module to a packed forward module and releases the
    original dense storage after the subset forward. The processor task still
    points at the meta source, so FEED must read the live packed module instead.
    """

    named = getattr(task, "_named_module", None)
    module = getattr(named, "module", None) if named is not None else None
    if isinstance(module, nn.Module):
        return module
    module = getattr(task, "module", None)
    if isinstance(module, nn.Module):
        return module
    raise RuntimeError("FEED: task exposes no live module.")


def _module_weight(module: nn.Module, *, label: str) -> torch.Tensor:
    weight = getattr(module, "weight", None)
    if not torch.is_tensor(weight):
        raise RuntimeError(f"FEED: {label} module exposes no tensor weight.")
    return weight


def _unwrap_layer(layer_module: Any) -> nn.Module:
    inner = getattr(layer_module, "module", None)
    if isinstance(inner, nn.Module) and hasattr(layer_module, "state"):
        return inner
    if isinstance(layer_module, nn.Module):
        return layer_module
    raise TypeError(f"FEED: expected a layer module, got {type(layer_module).__name__}")


def _model_type(model: Any) -> Optional[str]:
    inner = getattr(model, "model", None)
    config = getattr(inner, "config", None)
    if config is None:
        config = getattr(model, "config", None)
    return getattr(config, "model_type", None)


def _is_rms_norm(module: nn.Module) -> bool:
    if not hasattr(module, "weight"):
        return False
    name = type(module).__name__.lower()
    if "norm" not in name:
        return False
    return any(hasattr(module, field) for field in ("variance_epsilon", "eps", "epsilon"))


def _expert_activation_host(experts_module: nn.Module, expert_index: int) -> nn.Module:
    """Return the module that owns one expert's activation rule.

    Defused Qwen/Mixtral experts carry ``act_fn`` on the per-expert child,
    while the unfused GPT-OSS experts module keeps ``_apply_gate`` at the
    container level.
    """

    child: Optional[nn.Module] = None
    if isinstance(experts_module, nn.ModuleList):
        if 0 <= expert_index < len(experts_module):
            child = experts_module[expert_index]
    else:
        try:
            child = experts_module.get_submodule(str(expert_index))
        except AttributeError:
            child = None
    if child is not None and (hasattr(child, "_apply_gate") or hasattr(child, "act_fn")):
        return child
    return experts_module


def _resolve_router(moe_module: nn.Module, container_name: str) -> nn.Module:
    candidates = []
    for child_name, child in moe_module.named_children():
        if not any(hasattr(child, field) for field in MOE_TOPK_FIELD_NAMES):
            continue
        weight = getattr(child, "weight", None)
        if torch.is_tensor(weight) and weight.ndim == 2:
            candidates.append((child_name, child))
    if len(candidates) != 1:
        names = ", ".join(name for name, _ in candidates) or "none"
        raise ValueError(
            f"FEED: expected one linear top-k router under `{container_name}`, found {len(candidates)} ({names})."
        )
    return candidates[0][1]


def _resolve_pre_moe_norm(
    layer_module: nn.Module,
    moe_root: str,
    model: Any,
) -> nn.Module:
    plan = _model_module_plan(model)
    if plan is None:
        raise ValueError("FEED: the model has no module plan; cannot resolve the pre-MoE RMSNorm.")
    specs = list(plan.specs)
    moe_index = None
    for index, spec in enumerate(specs):
        if spec.template == moe_root or spec.matches(moe_root):
            moe_index = index
            break
    if moe_index is None:
        raise ValueError(f"FEED: module plan does not declare MoE root `{moe_root}`.")

    for spec in reversed(specs[:moe_index]):
        if "." in spec.template:
            continue
        try:
            candidate = layer_module.get_submodule(spec.template)
        except AttributeError:
            continue
        if _is_rms_norm(candidate):
            return candidate
    raise ValueError(f"FEED: no RMSNorm module precedes MoE root `{moe_root}` in the module plan.")


class FeedRuntime:
    """Layer/subset integration for one FEED configuration."""

    def __init__(self, config: FeedConfig) -> None:
        self.config = config
        self._experts: Dict[int, Dict[Tuple[str, int], Dict[str, Any]]] = {}
        self._generated: set[Tuple[int, str]] = set()
        self._staged_down: Dict[Tuple[int, str, int], List[torch.Tensor]] = {}
        self._model_type: Optional[str] = None
        self.diagnostics: Dict[str, Any] = {}

    # -- registration -----------------------------------------------------

    def register_task(
        self,
        *,
        layer_index: int,
        container: str,
        expert_index: int,
        roles: Iterable[str],
        task_name: str,
        task: Any,
    ) -> None:
        """Record one routed-expert projection task for later FEED injection."""

        selected = [role for role in roles if role in _PROJECTION_ROLES]
        if not selected:
            return
        key = (container, int(expert_index))
        layer = self._experts.setdefault(int(layer_index), {})
        entry = layer.setdefault(
            key,
            {
                "container": container,
                "expert_index": int(expert_index),
                "moe_root": container.rpartition(".")[0] or container,
                "tasks": {},
            },
        )
        for role in selected:
            entry["tasks"][role] = (task_name, task)

    # -- subset lifecycle -------------------------------------------------

    def complete_subset(
        self,
        *,
        layer_module: Any,
        subset: Dict[str, Any],
        layer_index: int,
        model: Any,
    ) -> None:
        """Add FEED rows for the subset that just finished its native forward."""

        model_type = _model_type(model)
        if model_type not in FEED_SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"FEED: unsupported model_type `{model_type}`; supported: {sorted(FEED_SUPPORTED_MODEL_TYPES)}."
            )
        self._model_type = model_type

        layer = _unwrap_layer(layer_module)
        # Group the subset's routed expert projections by their experts container.
        subset_roles: Dict[str, Dict[int, set[str]]] = {}
        for named in subset.values():
            state = getattr(named, "state", None) or {}
            if not state.get("is_routed_expert"):
                continue
            container = state.get("moe_container")
            expert_index = state.get("moe_expert_index")
            if container is None or expert_index is None:
                raise RuntimeError(
                    f"FEED: routed expert `{getattr(named, 'name', named)}` has no resolved container or expert index."
                )
            roles = set(state.get("projection_roles") or ())
            subset_roles.setdefault(container, {}).setdefault(int(expert_index), set()).update(roles)

        for container, experts_in_subset in subset_roles.items():
            roles_present = set().union(*experts_in_subset.values())
            if "down" in roles_present:
                self._consume_staged_down(layer_index, container, experts_in_subset)
            if "gate" in roles_present or "up" in roles_present:
                self._generate_for_container(
                    layer=layer,
                    model=model,
                    layer_index=layer_index,
                    container=container,
                    experts_in_subset=experts_in_subset,
                    subset_names=set(subset),
                )

    def _generate_for_container(
        self,
        *,
        layer: nn.Module,
        model: Any,
        layer_index: int,
        container: str,
        experts_in_subset: Dict[int, set[str]],
        subset_names: set[str],
    ) -> None:
        key = (int(layer_index), container)
        if key in self._generated:
            return

        registered = self._experts.get(int(layer_index), {})
        bindings = [entry for (entry_container, _), entry in registered.items() if entry_container == container]
        if not bindings:
            raise RuntimeError(f"FEED: no registered routed experts for `{container}`.")

        # Every expert that receives FEED rows must expose both gate and up in
        # this subset, because down's synthetic input is built from the original
        # gate/up weights before either projection is quantized.
        for binding in bindings:
            expert_index = binding["expert_index"]
            if expert_index not in experts_in_subset:
                continue
            roles = experts_in_subset.get(expert_index, set())
            has_gate = "gate" in roles and "gate" in binding["tasks"]
            has_up = "up" in roles and "up" in binding["tasks"]
            if has_gate != has_up:
                raise RuntimeError(
                    f"FEED: routed expert `{container}.{expert_index}` must run gate and up in the same subset."
                )
        active_bindings = [
            binding
            for binding in bindings
            if binding["expert_index"] in experts_in_subset
            and "gate" in binding["tasks"]
            and "up" in binding["tasks"]
            and "gate" in experts_in_subset[binding["expert_index"]]
            and "up" in experts_in_subset[binding["expert_index"]]
        ]
        if not active_bindings:
            self._generated.add(key)
            return

        moe_root = active_bindings[0]["moe_root"]
        moe_module = layer.get_submodule(moe_root)
        experts_module = layer.get_submodule(container)
        router = _resolve_router(moe_module, container)
        norm = _resolve_pre_moe_norm(layer, moe_root, model)

        first_gate = _task_module(active_bindings[0]["tasks"]["gate"][1])
        activation_dtype = _module_weight(
            first_gate, label=f"{container}.{active_bindings[0]['expert_index']}.gate"
        ).dtype
        for binding in active_bindings:
            for role in ("gate", "up"):
                task_module = _task_module(binding["tasks"][role][1])
                weight = _module_weight(
                    task_module,
                    label=f"{container}.{binding['expert_index']}.{role}",
                )
                if weight.dtype != activation_dtype:
                    raise RuntimeError(
                        f"FEED: routed expert projections for `{container}` disagree on activation dtype."
                    )

        augmented: List[Dict[str, Any]] = []
        for binding in active_bindings:
            gate_task = binding["tasks"]["gate"][1]
            real_samples = int(gate_task.nsamples)
            binding["real_nsamples"] = real_samples
            if self.config.tau is None or real_samples < self.config.tau:
                augmented.append(binding)

        diagnostics = {
            "layer_index": int(layer_index),
            "container": container,
            "model_type": self._model_type,
            "real_samples": {
                f"{container}.{binding['expert_index']}": binding.get("real_nsamples", 0)
                for binding in active_bindings
            },
            "augmented_experts": [binding["expert_index"] for binding in augmented],
            "candidate_pairs": 0,
            "zero_differences": 0,
            "target_hits": 0,
            "synthetic_rows": 0,
        }
        self.diagnostics[f"{layer_index}:{container}"] = diagnostics
        self._generated.add(key)
        if not augmented:
            return

        hit_count = 0
        candidate_count = 0
        synthetic_rows = 0
        stats = FeedStats()
        for chunk in iter_feed_chunks(
            router,
            norm,
            activation_dtype,
            self.config.chunk_rows,
            stats=stats,
        ):
            candidate_count += int(chunk.targets.numel())
            hit_count += int(chunk.hit.sum().item())
            keep = chunk.hit if self.config.reject_target_miss else None
            if keep is None:
                vectors = chunk.vectors
                selected = chunk.selected
            else:
                indices = keep.nonzero(as_tuple=False).flatten()
                if indices.numel() == 0:
                    continue
                vectors = chunk.vectors.index_select(0, indices)
                selected = chunk.selected.index_select(0, indices)

            for binding in augmented:
                expert_index = binding["expert_index"]
                chosen = (selected == expert_index).any(dim=-1)
                rows = vectors[chosen]
                if rows.numel() == 0:
                    continue
                synthetic_rows += int(rows.shape[0])
                self._add_rows(
                    layer=layer,
                    layer_index=layer_index,
                    container=container,
                    binding=binding,
                    rows=rows,
                    experts_module=experts_module,
                    subset_names=subset_names,
                )

        diagnostics["candidate_pairs"] = candidate_count
        diagnostics["target_hits"] = hit_count
        diagnostics["synthetic_rows"] = synthetic_rows
        diagnostics["zero_differences"] = stats.zero_difference_count
        log.info(
            "FEED: layer=%s container=%s augmented=%s candidates=%s hits=%s synthetic_rows=%s",
            layer_index,
            container,
            len(augmented),
            candidate_count,
            hit_count,
            synthetic_rows,
        )

    def _add_rows(
        self,
        *,
        layer: nn.Module,
        layer_index: int,
        container: str,
        binding: Dict[str, Any],
        rows: torch.Tensor,
        experts_module: nn.Module,
        subset_names: set[str],
    ) -> None:
        gate_name, gate_task = binding["tasks"]["gate"]
        up_name, up_task = binding["tasks"]["up"]
        gate_module = _task_module(gate_task)
        up_module = _task_module(up_task)
        gate_weight = _module_weight(gate_module, label=f"{container}.{binding['expert_index']}.gate")
        up_weight = _module_weight(up_module, label=f"{container}.{binding['expert_index']}.up")
        gate_device = gate_weight.device
        up_device = up_weight.device
        if gate_device != up_device:
            raise RuntimeError(f"FEED: gate and up for `{container}.{binding['expert_index']}` must share one device.")

        gate_rows = safe_move_to(rows, gate_device, dtype=gate_weight.dtype)
        up_rows = safe_move_to(rows, up_device, dtype=up_weight.dtype)
        gate_real_samples = int(gate_task.nsamples)
        up_real_samples = int(up_task.nsamples)
        gate_task.add_batch(gate_rows, None)
        up_task.add_batch(up_rows, None)
        self._mark_augmented(gate_task, gate_real_samples, int(rows.shape[0]))
        self._mark_augmented(up_task, up_real_samples, int(rows.shape[0]))

        down_entry = binding["tasks"].get("down")
        if down_entry is None:
            return
        down_name, down_task = down_entry
        down_module = _task_module(down_task)
        down_weight = _module_weight(down_module, label=f"{container}.{binding['expert_index']}.down")
        activation_host = _expert_activation_host(experts_module, binding["expert_index"])
        intermediate = compute_expert_intermediate(activation_host, gate_module, up_module, gate_rows)
        if down_name in subset_names:
            down_device = down_weight.device
            down_rows = safe_move_to(intermediate, down_device, dtype=down_weight.dtype)
            down_real_samples = int(down_task.nsamples)
            down_task.add_batch(down_rows, None)
            self._mark_augmented(down_task, down_real_samples, int(down_rows.shape[0]))
        else:
            staged = safe_move_to(intermediate.detach(), "cpu", copy=True)
            staged_key = (int(layer_index), container, int(binding["expert_index"]))
            self._staged_down.setdefault(staged_key, []).append(staged)

    @staticmethod
    def _mark_augmented(task: Any, real_samples: int, synthetic_rows: int) -> None:
        if not getattr(task, "feed_augmented", False):
            task.feed_real_nsamples = int(real_samples)
        task.feed_augmented = True
        task.feed_synthetic_nsamples = int(getattr(task, "feed_synthetic_nsamples", 0) or 0) + int(synthetic_rows)

    def _consume_staged_down(
        self,
        layer_index: int,
        container: str,
        experts_in_subset: Dict[int, set[str]],
    ) -> None:
        for expert_index, roles in experts_in_subset.items():
            if "down" not in roles:
                continue
            staged_key = (int(layer_index), container, int(expert_index))
            chunks = self._staged_down.pop(staged_key, None)
            if not chunks:
                continue
            binding = self._experts.get(int(layer_index), {}).get((container, int(expert_index)))
            if binding is None or "down" not in binding["tasks"]:
                raise RuntimeError(f"FEED: staged down rows for `{container}.{expert_index}` have no task.")
            down_name, down_task = binding["tasks"]["down"]
            staged_rows = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            down_module = _task_module(down_task)
            down_weight = _module_weight(down_module, label=f"{container}.{expert_index}.down")
            down_device = down_weight.device
            down_rows = safe_move_to(staged_rows, down_device, dtype=down_weight.dtype)
            down_real_samples = int(down_task.nsamples)
            down_task.add_batch(down_rows, None)
            self._mark_augmented(down_task, down_real_samples, int(down_rows.shape[0]))

    def clear(self) -> None:
        """Release staged CPU rows and per-layer references after the run."""

        self._staged_down.clear()
        self._experts.clear()
        self._generated.clear()
