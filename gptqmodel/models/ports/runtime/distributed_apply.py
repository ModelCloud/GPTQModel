# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned parallel-plan resolution and distributed-load orchestration.

Adapted from ``transformers.distributed.mixin`` (Apache-2.0, Copyright 2026
The HuggingFace Team). Plan validation, wildcard expansion and the
``maybe_distribute_model`` orchestration live here; applying the resolved
pipeline, tensor, expert and FSDP plans is package-owned in
``distributed_pipeline``, ``distributed_parallel`` and ``distributed_fsdp``.
"""

from __future__ import annotations

from itertools import chain

import pcre

from .conversion_utils import build_glob_alternation
from .distributed import DistributedConfig, DistributedDeviceMesh
from .distributed_fsdp import (
    ALL_FSDP_STYLES,
    _resolve_tied_embed_lm_head_plan,
    apply_fully_sharded_data_parallelism,
)
from .distributed_parallel import (
    ALL_PARALLEL_STYLES,
    _get_parameter_plan,
    _get_torch_distributed_rank,
    apply_expert_parallelism,
    apply_tensor_parallelism,
    replace_layer_number_by_wildcard,
)
from .distributed_pipeline import PipelineIdentityLayer, apply_pipeline_parallelism
from .logging import get_logger


logger = get_logger(__name__)

_ALL_PARALLEL_STYLES = ALL_PARALLEL_STYLES
_ALL_FSDP_STYLES = ALL_FSDP_STYLES


def _validate_parallel_plan(
    model, plan: dict[str, str], supported_styles, plan_name: str, names: set[str] | None = None
) -> None:
    unsupported_styles = {style for style in plan.values() if style not in supported_styles}
    if unsupported_styles:
        raise ValueError(
            f"Unsupported `{plan_name}` styles: {unsupported_styles}. Supported styles are {list(supported_styles)}"
        )

    if names is None:
        names = {
            replace_layer_number_by_wildcard(name)
            for name, _ in chain(model.named_modules(), model.named_parameters())
        }
    if unused := plan.keys() - names:
        if _get_torch_distributed_rank() == 0:
            logger.warning(
                f"`{plan_name}` rules {sorted(unused)} match nothing in {type(model).__name__} and will not be applied."
            )


def _expand_parallel_plan(model, plan: dict[str, str]) -> dict[str, str]:
    """Replace the ``*`` of the plan's rules with the model's concrete layer numbers."""
    expanded_plan = {}
    for module_name, module in model.named_modules():
        module_style = _get_parameter_plan(parameter_name=module_name, plan=plan, is_weight=False)
        if module_style in _ALL_FSDP_STYLES:
            expanded_plan[module_name] = module_style
        else:
            for param_name, _ in module.named_parameters(recurse=False):
                name = f"{module_name}.{param_name}" if module_name else param_name
                param_style = _get_parameter_plan(parameter_name=name, plan=plan, is_weight=True)
                if param_style is not None:
                    expanded_plan[name] = param_style
            if module_style is not None:
                expanded_plan[module_name] = module_style
    return expanded_plan


def resolve_parallel_plans(
    model, distributed_config: DistributedConfig
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Build the concrete TP, EP and FSDP plans for ``model``."""
    names = {name for name, _ in chain(model.named_modules(), model.named_parameters())}
    names |= {replace_layer_number_by_wildcard(name) for name in names}
    param_names = {replace_layer_number_by_wildcard(name) for name, _ in model.named_parameters()}
    plans = {}
    for plan_name in ("tp_plan", "ep_plan", "fsdp_plan"):
        plan = dict(getattr(model, plan_name))
        override = getattr(distributed_config, plan_name)
        if isinstance(override, dict):
            if unknown := override.keys() - names - plan.keys():
                raise ValueError(f"`{plan_name}` keys {sorted(unknown)} match nothing in {type(model).__name__}.")
            plan = {} if plan_name == "tp_plan" and not override else plan | override
        plans[plan_name] = plan

    tp_plan = plans["tp_plan"] if distributed_config.tp_size > 1 else {}
    ep_plan = plans["ep_plan"] if distributed_config.ep_size > 1 else {}
    # HSDP shards each replica with the FSDP plan.
    fsdp_plan = plans["fsdp_plan"] if distributed_config.fsdp_size > 1 else {}

    # `tp_plan={}` is an explicit request for no TP rules (e.g. the EP plan alone across the TP ranks).
    tp_disabled = distributed_config.tp_plan == {}
    for kind, plan in (("tp", tp_plan), ("ep", ep_plan), ("fsdp", fsdp_plan)):
        size = getattr(distributed_config, f"{kind}_size")
        if size > 1 and not plan and not (kind == "tp" and tp_disabled):
            raise ValueError(
                f"`{kind}_size={size}` was requested, but `{type(model).__name__}` has no `{kind}_plan`. Pass "
                f"`{kind}_plan` in `DistributedConfig`, add `base_model_{kind}_plan` to the model's config, "
                f"or set `{kind}_size=1`."
            )

    if "ep_router" in ep_plan.values() or "moe_tp_experts" in ep_plan.values():
        raise ValueError(
            "The `ep_router` and `moe_tp_experts` parallel styles have been deprecated (removal in v5.28.0). "
            "Use expert parallelism with `ep_dispatch_experts` and `grouped_gemm` instead. "
            "Most MoE models already define this as their default `ep_plan`, so an explicit "
            "plan is usually unnecessary. To preserve the previous masking and all-reduce behavior, use "
            '`DistributedConfig(ep_implementation="all_reduce")`.'
        )

    # EP rules take precedence: drop TP rules on EP modules and their children.
    is_expert = pcre.compile(rf"(?:{'|'.join(map(pcre.escape, ep_plan))})(?:\..+)?").fullmatch
    tp_plan = {name: style for name, style in tp_plan.items() if not is_expert(name)}

    _validate_parallel_plan(model, tp_plan, _ALL_PARALLEL_STYLES, "tp_plan", names)
    _validate_parallel_plan(model, ep_plan, _ALL_PARALLEL_STYLES, "ep_plan", names)
    _validate_parallel_plan(model, fsdp_plan, _ALL_FSDP_STYLES, "fsdp_plan", names)
    distributed_config._validate_resolved_ep_plan(ep_plan)

    # Tied embed/lm_head weights are wrapped once: fold the head's FSDP rule into the embedding's.
    fsdp_plan = _resolve_tied_embed_lm_head_plan(fsdp_plan, model)

    # FSDP2 needs one group per dtype: give the modules kept in float32 their own group.
    if fsdp_plan and (dtype_plan := model._get_dtype_plan(model.dtype)):
        kept_in_fp32, _, _ = build_glob_alternation(list(dtype_plan))
        fp32_modules = {name.rpartition(".")[0] for name in param_names if kept_in_fp32.search(name)}
        fsdp_plan = dict.fromkeys(fp32_modules, "free_full_weight") | fsdp_plan

    tp_plan = _expand_parallel_plan(model, tp_plan)
    ep_plan = _expand_parallel_plan(model, ep_plan)
    fsdp_plan = _expand_parallel_plan(model, fsdp_plan)
    # FSDP2 needs a submodule sharded before the module containing it, e.g. `mlp.gate` before its layer.
    fsdp_plan = dict(sorted(fsdp_plan.items(), key=lambda item: item[0].count("."), reverse=True))

    return tp_plan, ep_plan, fsdp_plan


def maybe_distribute_model(
    model,
    distributed_config: DistributedConfig | None,
    mesh_manager: DistributedDeviceMesh | None,
):
    """Apply pipeline, tensor and expert parallelism, then FSDP2, after model init."""
    if mesh_manager is None:
        return model

    model.config.distributed_config = distributed_config
    model._mesh_manager = mesh_manager
    model._device_mesh = mesh_manager.get_mesh(("pp", "fsdp", "tp"))
    model._is_distributed_loading_by_transformers = True
    from gptqmodel_torch.placement_traits import update_placement

    model._tp_size = distributed_config.tp_size
    update_placement(model, tensor_parallel_size=distributed_config.tp_size)
    model._fsdp_size = distributed_config.fsdp_size

    tp_plan, ep_plan, fsdp_plan = resolve_parallel_plans(model, distributed_config)

    if distributed_config.pp_size > 1:
        model = apply_pipeline_parallelism(model, mesh_manager.get_mesh("pp"))

        # Remote modules are now identities. Only real local modules and their
        # direct parameters are valid hook targets, including tied aliases.
        local = set()
        for path, child in model.named_modules():
            if not isinstance(child, PipelineIdentityLayer):
                local.add(path)
                local.update(name for name, _ in child.named_parameters(prefix=path, recurse=False))
        tp_plan = {name: style for name, style in tp_plan.items() if name in local}
        ep_plan = {name: style for name, style in ep_plan.items() if name in local}

    # Bind effective rules for consumers such as static and paged cache sizing.
    model.tp_plan, model.ep_plan, model.fsdp_plan = tp_plan, ep_plan, fsdp_plan
    if distributed_config.tp_size > 1:
        model = apply_tensor_parallelism(model, mesh_manager.get_mesh("tp"), tp_plan)

    if distributed_config.ep_size > 1:
        tp_mesh = mesh_manager.get_mesh("tp")
        ep_mesh = mesh_manager.get_mesh("ep")
        if "ep_dispatch_experts" in ep_plan.values():
            model = apply_expert_parallelism(
                model, ep_mesh, tp_mesh, ep_plan, ep_implementation=distributed_config.ep_implementation
            )

    if distributed_config.fsdp_size > 1:
        model = apply_fully_sharded_data_parallelism(model, mesh_manager, fsdp_plan, ep_plan)

    return model


__all__ = [
    "maybe_distribute_model",
    "replace_layer_number_by_wildcard",
    "resolve_parallel_plans",
]
