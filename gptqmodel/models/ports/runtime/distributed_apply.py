# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned parallel-plan resolution and distributed-load orchestration.

Adapted from ``transformers.distributed.mixin`` (Apache-2.0, Copyright 2026
The HuggingFace Team). Plan validation, wildcard expansion and the
``maybe_distribute_model`` orchestration live here; applying the resolved
tensor, expert, pipeline and FSDP plans still delegates to the framework's
parallelism functions until those are ported.
"""

from __future__ import annotations

from itertools import chain

import pcre
import torch

from .conversion_utils import build_glob_alternation
from .distributed import DistributedConfig, DistributedDeviceMesh
from .logging import get_logger


logger = get_logger(__name__)

# Parallel styles registered by the framework's tensor/expert parallel modules
# in Transformers 5.26. Kept as an explicit tuple so validation does not import
# the framework; a test compares it against the framework registry.
_ALL_PARALLEL_STYLES = (
    "embedding_rowwise",
    "embedding_colwise",
    "colwise_gather_output",
    "colwise_rep",
    "colwise",
    "unit_colwise",
    "rowwise",
    "unit_rowwise",
    "rowwise_split_input",
    "rowwise_rep",
    "packed_colwise",
    "packed_rowwise",
    "sequence_parallel",
    "replicated_with_grad_allreduce",
    "mla_kv_a_proj",
    "all_reduce",
    "moe_tp_experts",
    "local_params",
    "replicate",
    "grouped_gemm",
    "ep_dispatch_experts",
)

# FSDP plan styles: whether a module frees its full weight after forward
# (and re-gathers it for backward) or keeps it.
_ALL_FSDP_STYLES = ("free_full_weight", "keep_full_weight")


def _get_torch_distributed_rank() -> int:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 0
    return torch.distributed.get_rank()


def replace_layer_number_by_wildcard(name: str) -> str:
    """Replace ``.0.`` style layer indices with ``.*.`` wildcards."""
    return pcre.sub(r"\.\d+(\.|$)", lambda match: ".*" + match.group(1), name)


def _get_parameter_plan(parameter_name: str, plan: dict[str, str], is_weight: bool = True) -> str | None:
    generic_param_name = replace_layer_number_by_wildcard(parameter_name)
    if generic_param_name in plan:
        return plan[generic_param_name]
    if is_weight and "." in generic_param_name and (module_name := generic_param_name.rsplit(".", 1)[0]) in plan:
        return plan[module_name]
    return None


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


def _get_input_output_embeddings(model):
    input_embed = None
    output_head = None
    if hasattr(model, "get_input_embeddings"):
        input_embed = model.get_input_embeddings()
    if hasattr(model, "get_output_embeddings"):
        output_head = model.get_output_embeddings()
    return input_embed, output_head


def _resolve_tied_embed_lm_head_plan(fsdp_plan: dict[str, str], model) -> dict[str, str]:
    tied_keys = getattr(model, "all_tied_weights_keys", None) or {}
    if not tied_keys:
        return fsdp_plan

    input_embed, output_head = _get_input_output_embeddings(model)
    name_by_module = {module: name for name, module in model.named_modules()}
    embed_module = name_by_module.get(input_embed)
    head_module = name_by_module.get(output_head)

    if embed_module is None or head_module is None:
        return fsdp_plan

    adapted_plan = fsdp_plan.copy()
    adapted_plan.pop(embed_module, None)
    if fsdp_plan.get(head_module) == "keep_full_weight":
        adapted_plan.pop(head_module, None)
        adapted_plan[embed_module] = "keep_full_weight"
    return adapted_plan


def resolve_parallel_plans(
    model, distributed_config: DistributedConfig
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Build the concrete TP, EP and FSDP plans for ``model``."""
    module_names = {replace_layer_number_by_wildcard(name) for name, _ in model.named_modules()}
    param_names = {replace_layer_number_by_wildcard(name) for name, _ in model.named_parameters()}
    names = module_names | param_names
    for plan_name in ("tp_plan", "ep_plan", "fsdp_plan"):
        override = getattr(distributed_config, plan_name)
        if isinstance(override, dict):
            plan = getattr(model, plan_name)
            if unknown := override.keys() - names - plan.keys():
                raise ValueError(f"`{plan_name}` keys {sorted(unknown)} match nothing in {type(model).__name__}.")
            setattr(model, f"_{plan_name}", {} if plan_name == "tp_plan" and not override else plan | override)

    tp_plan = dict(model.tp_plan) if distributed_config.tp_size > 1 else {}
    ep_plan = dict(model.ep_plan) if distributed_config.ep_size > 1 else {}
    # HSDP shards each replica with the FSDP plan.
    fsdp_plan = dict(model.fsdp_plan) if distributed_config.dp_size > 1 else {}

    # `tp_plan={}` is an explicit request for no TP rules (e.g. the EP plan alone across the TP ranks).
    tp_disabled = distributed_config.tp_plan == {}
    for kind, plan in (("tp", tp_plan), ("ep", ep_plan), ("fsdp", fsdp_plan)):
        size = distributed_config.dp_size if kind == "fsdp" else getattr(distributed_config, f"{kind}_size")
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
    model._tp_size = distributed_config.tp_size
    model._fsdp_size = distributed_config.fsdp_size

    tp_plan, ep_plan, fsdp_plan = resolve_parallel_plans(model, distributed_config)

    if distributed_config.pp_size > 1:
        # The apply helpers are still framework-owned; importing them lazily keeps
        # the dependency off the import path until distributed loading is used.
        from transformers.distributed.pipeline_parallel import apply_pipeline_parallelism

        model = apply_pipeline_parallelism(model, mesh_manager.get_mesh("pp"))

    if distributed_config.tp_size > 1:
        from transformers.distributed.tensor_parallel import apply_tensor_parallelism

        model = apply_tensor_parallelism(model, mesh_manager.get_mesh("tp"), tp_plan)

    if distributed_config.ep_size > 1:
        tp_mesh = mesh_manager.get_mesh("tp")
        ep_mesh = mesh_manager.get_mesh("ep")
        if "ep_dispatch_experts" in ep_plan.values():
            from transformers.distributed.expert_parallel import apply_expert_parallelism

            model = apply_expert_parallelism(
                model, ep_mesh, tp_mesh, ep_plan, ep_implementation=distributed_config.ep_implementation
            )

    if distributed_config.dp_size > 1:
        from transformers.distributed.fsdp import apply_fully_sharded_data_parallelism

        model = apply_fully_sharded_data_parallelism(model, mesh_manager, fsdp_plan, ep_plan)

    return model


__all__ = [
    "maybe_distribute_model",
    "replace_layer_number_by_wildcard",
    "resolve_parallel_plans",
]
