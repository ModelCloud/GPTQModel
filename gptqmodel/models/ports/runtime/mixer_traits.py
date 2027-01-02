# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Component-owned recipes for buffers omitted from checkpoints."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class MixerBuffer:
    path: str
    device_parameter: str
    build: Callable[[nn.Module], torch.Tensor]


def restore_mixer_buffers(mixer: nn.Module | None) -> None:
    """Materialize declared lazy buffers once, preserving live values and precision."""
    for recipe in getattr(mixer, "lazy_mixer_buffers", ()):
        prefix, _, name = recipe.path.rpartition(".")
        owner = mixer.get_submodule(prefix) if prefix else mixer
        buffer = getattr(owner, name, None)
        if buffer is not None and not buffer.is_meta:
            continue
        device = mixer.get_parameter(recipe.device_parameter).device
        if device.type == "meta":
            device = torch.device("cpu")
        with torch.device(device):
            value = recipe.build(mixer)
        if buffer is not None:
            value = value.to(dtype=buffer.dtype)
        owner.register_buffer(name, value, persistent=False)
