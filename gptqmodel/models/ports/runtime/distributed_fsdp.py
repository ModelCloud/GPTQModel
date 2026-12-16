# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned FSDP2 application for native distributed loading.

Adapted from ``transformers.distributed.fsdp`` (Apache-2.0, Copyright 2026
The HuggingFace Team).
"""

from __future__ import annotations

from typing import Any

import torch

from .import_utils import is_torch_distributed_available
from .logging import get_logger


logger = get_logger(__name__)

# FSDP plan styles: whether a module frees its full weight after forward (and re-gathers it for backward) or keeps it.
ALL_FSDP_STYLES = ("free_full_weight", "keep_full_weight")

if is_torch_distributed_available():
    from torch.distributed._composable.fsdp import fully_shard
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy


def _get_fsdp_policy_kwargs(distributed_config) -> dict[str, Any]:
    """Build ``fully_shard`` policy kwargs from ``DistributedConfig`` runtime flags."""
    if distributed_config is None:
        return {}

    fsdp_policy_kwargs = {}
    if distributed_config.fsdp_cpu_offload:
        fsdp_policy_kwargs["offload_policy"] = CPUOffloadPolicy()
    if distributed_config.fsdp_mixed_precision:
        fsdp_policy_kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            output_dtype=None,
        )
    return fsdp_policy_kwargs


def _get_input_output_embeddings(model):
    input_embed = None
    output_head = None
    if hasattr(model, "get_input_embeddings"):
        input_embed = model.get_input_embeddings()
    if hasattr(model, "get_output_embeddings"):
        output_head = model.get_output_embeddings()
    return input_embed, output_head


def is_norm_and_head_pair(no_reshard_targets, model) -> bool:
    if len(no_reshard_targets) != 2:
        return False
    input_embed, output_head = _get_input_output_embeddings(model)
    head_modules = {module for module in (input_embed, output_head) if module is not None}

    names, modules = [], []
    for name, module in no_reshard_targets:
        names.append(name)
        modules.append(module)

    has_final_norm = any(name == "norm" or name.endswith(".norm") for name in names)
    has_output_head = any(module in head_modules for module in modules)
    return has_final_norm and has_output_head


def _resolve_tied_embed_lm_head_plan(fsdp_plan: dict[str, str], model) -> dict[str, str]:
    """Rewrite the plan so tied embed/lm_head weights are wrapped once."""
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


def apply_fully_sharded_data_parallelism(
    model,
    mesh_manager,
    fsdp_plan: dict[str, str],
    ep_plan: dict[str, str],
):
    """Apply FSDP2 (``fully_shard``) to a model: dispatched experts on ``efsdp`` and the rest on ``fsdp``."""
    distributed_config = getattr(model.config, "distributed_config", None)
    if distributed_config is not None and distributed_config.dp_replicate_size > 1:
        fsdp_mesh = mesh_manager.get_mesh(("dp_replicate", "fsdp"))
    else:
        fsdp_mesh = mesh_manager.get_mesh("fsdp")
    fsdp_policy_kwargs = _get_fsdp_policy_kwargs(distributed_config)

    if distributed_config is not None and distributed_config.ep_size > 1:
        if distributed_config.dp_replicate_size > 1:
            expert_mesh = mesh_manager.get_mesh(("dp_replicate", "efsdp"))
        else:
            expert_mesh = mesh_manager.get_mesh("efsdp")
        for module_name, module in model.named_modules():
            if ep_plan.get(module_name) == "ep_dispatch_experts":
                fully_shard(module, mesh=expert_mesh, reshard_after_forward=True, **fsdp_policy_kwargs)
                # an EP group holds ep_size / tp_size distinct batches
                # the efsdp reduce the sums on efsdp_size copies of that expert.
                # The expert gradient therefore covers ep_size / tp_size * efsdp_size = fsdp_size batches
                # not efsdp_size batches (the relationship is efsdp_size = fsdp_size * tp_size / ep_size)
                # With HSDP, the all-reduce across replicas adds dp_replicate_size times more: dp_size batches.
                module.set_gradient_divide_factor(float(distributed_config.dp_size))
                # FSDP2 applies a divide factor other than the group size through PREMUL_SUM, which non-NCCL backends
                # reject and NCCL zeroes in bfloat16 up to torch 2.13 (pytorch/pytorch#190747): sum, divide locally.
                if distributed_config.efsdp_size > 1:
                    # No reduce-scatter if efsdp_size == 1: FSDP2 already divides, so a forced sum would divide twice.
                    module.set_force_sum_reduction_for_comms(True)

    reshard_targets, no_reshard_targets = [], []
    for name, style in fsdp_plan.items():
        if style == "keep_full_weight":
            no_reshard_targets.append((name, model.get_submodule(name)))
        else:
            reshard_targets.append((name, model.get_submodule(name)))

    for name, module in reshard_targets:
        fully_shard(module, mesh=fsdp_mesh, reshard_after_forward=True, **fsdp_policy_kwargs)
        logger.debug(f"Applied fully_shard to {name} (reshard=True)")

    # Optimization: when the keep buffer is exactly the (final_norm, lm_head/embed)
    # tail pair, bundle them into one fully_shard so that we dont need to do all-gather during backward pass.
    if is_norm_and_head_pair(no_reshard_targets, model):
        names, modules = zip(*no_reshard_targets)
        fully_shard(list(modules), mesh=fsdp_mesh, reshard_after_forward=False, **fsdp_policy_kwargs)
        logger.debug(f"Grouped tail {names} (reshard=False)")
    else:
        for name, module in no_reshard_targets:
            fully_shard(module, mesh=fsdp_mesh, reshard_after_forward=False, **fsdp_policy_kwargs)
            logger.debug(f"Applied fully_shard to {name} (reshard=False)")

    # Apply FSDP2 to the root module
    fully_shard(model, mesh=fsdp_mesh, **fsdp_policy_kwargs)

    logger.info(f"FSDP2 applied to model via _fsdp_plan: {len(fsdp_plan)} entries")

    # Used by generation code to detect FSDP and enable synced_gpus.
    model._is_fsdp_managed_module = True

    return model


__all__ = [
    "ALL_FSDP_STYLES",
    "apply_fully_sharded_data_parallelism",
    "is_norm_and_head_pair",
]
