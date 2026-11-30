# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Test-only builders for offloaded module states, on ``gptqmodel.weight_loader``.

GPT-QModel no longer depends on Accelerate. Tests that need a module tree in
the state a CPU-offload dispatch leaves behind build it here with the same
hook layout: a root ``io_same_device`` hook plus one offload
``AlignDevicesHook`` per tensor-owning module, whose ``weights_map`` is a
``PrefixedDataset`` over one shared in-memory state dict.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module, attach_align_device_hook


def cpu_offload(
    model: nn.Module,
    execution_device,
    *,
    offload_buffers: bool = False,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
    preload_module_classes=None,
) -> nn.Module:
    """Keep ``model``'s tensors in a CPU state dict and onload them per forward."""

    if state_dict is None:
        state_dict = {name: tensor.to("cpu") for name, tensor in model.state_dict().items()}
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(
        model,
        execution_device=execution_device,
        offload=True,
        offload_buffers=offload_buffers,
        weights_map=state_dict,
        preload_module_classes=preload_module_classes,
    )
    return model
