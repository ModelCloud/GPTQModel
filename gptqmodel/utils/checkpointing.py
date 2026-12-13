# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Activation/gradient checkpointing machinery for package-owned models.

The modeling base in ``gptqmodel.models.ports.runtime`` exposes the public
entry points; the torch-side machinery lives here so ports stay free of
checkpointing plumbing.
"""

from __future__ import annotations

from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


def set_gradient_checkpointing(
    model,
    enable: bool = True,
    gradient_checkpointing_func=checkpoint,
    every_n_layers: int = 1,
) -> None:
    """Toggle ``gradient_checkpointing`` on every module that declares it."""
    from gptqmodel.models.ports.runtime.layers import GradientCheckpointingLayer

    applied = False
    layer_index = 0
    if hasattr(model, "gradient_checkpointing"):
        model._gradient_checkpointing_func = gradient_checkpointing_func
        model.gradient_checkpointing = enable
        applied = True
    for module in model.modules():
        if not hasattr(module, "gradient_checkpointing"):
            continue
        module._gradient_checkpointing_func = gradient_checkpointing_func
        if enable and isinstance(module, GradientCheckpointingLayer):
            module.gradient_checkpointing = layer_index % every_n_layers == 0
            layer_index += 1
        else:
            module.gradient_checkpointing = enable
        applied = True
    if not applied:
        raise ValueError(
            f"{type(model).__name__} is not compatible with gradient checkpointing: no module declares "
            "`gradient_checkpointing`."
        )


def enable_activation_checkpointing(
    model, activation_checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False
) -> None:
    """Checkpoint decoder layers, optionally every Nth layer or offloaded to host memory."""
    if not model.supports_gradient_checkpointing:
        raise ValueError(f"{type(model).__name__} does not support activation checkpointing.")
    kwargs = {"use_reentrant": False} if activation_checkpointing_kwargs is None else dict(
        activation_checkpointing_kwargs
    )
    if offload:
        device_type = (torch.accelerator.current_accelerator() or torch.device("cpu")).type

        def checkpoint_func(function, *args, **checkpoint_kwargs):
            with torch.autograd.graph.save_on_cpu(pin_memory=True, device_type=device_type):
                return checkpoint(function, *args, **checkpoint_kwargs)
    else:
        checkpoint_func = checkpoint
    set_gradient_checkpointing(
        model,
        enable=True,
        gradient_checkpointing_func=partial(checkpoint_func, **kwargs),
        every_n_layers=every_n_layers,
    )
    if model.main_input_name == "input_ids":
        enable_input_require_grads(model)


def disable_activation_checkpointing(model) -> None:
    if model.supports_gradient_checkpointing:
        set_gradient_checkpointing(model, enable=False)
    disable_input_require_grads(model)


def enable_input_require_grads(model) -> None:
    """Let gradients flow back to the input embeddings under adapters or checkpointing."""
    from gptqmodel.models.ports.runtime.model_base import PreTrainedModel

    def make_inputs_require_grads(module, inputs, output):
        output.requires_grad_(True)

    hooks = []
    seen = set()
    for module in model.modules():
        if not isinstance(module, PreTrainedModel):
            continue
        try:
            embeddings = module.get_input_embeddings()
        except NotImplementedError:
            continue
        if embeddings is None or not hasattr(embeddings, "register_forward_hook") or id(embeddings) in seen:
            continue
        seen.add(id(embeddings))
        hooks.append(embeddings.register_forward_hook(make_inputs_require_grads))
    model._require_grads_hooks = hooks


def disable_input_require_grads(model) -> None:
    for hook in getattr(model, "_require_grads_hooks", ()) or ():
        hook.remove()
    model._require_grads_hooks = []


__all__ = [
    "disable_activation_checkpointing",
    "disable_input_require_grads",
    "enable_activation_checkpointing",
    "enable_input_require_grads",
    "set_gradient_checkpointing",
]
