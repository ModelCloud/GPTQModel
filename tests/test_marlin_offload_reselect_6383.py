# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A meta Marlin layer must be reselected when Accelerate will place it on CPU.

``device_map="auto"`` resolves ``max_memory`` *after* the kernel was selected, so
at reselect time an offloaded layer is still a meta placeholder with no
layer-level hook and no ``hf_device_map``. ``_marlin_needs_offload_kernel`` used
to read the missing hook as "the bridge does not own the map" and decline the
reselect; ``_post_init_cpu_offloaded_marlin`` then ran Marlin's ``post_init`` on
CPU tensors, which raised

    ValueError: GPTQ Marlin requires CUDA tensors, got `cpu`.

That broke every published pre-7.3.4 GPTQ checkpoint loaded with
``device_map="auto"`` + ``max_memory`` once the per-layer dispatcher started
selecting the AUTO kernel for group-aligned layers (#6383).
"""

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from accelerate.utils import OffloadedWeightsLoader
from torch import nn

from gptqmodel.utils.model import (
    _is_cpu_execution_device,
    _marlin_needs_offload_kernel,
    _offload_execution_device,
)


class _MetaMarlin(nn.Module):
    """The parts of a Marlin layer the reselect decision reads."""

    def __init__(self, meta=True, device="cpu"):
        super().__init__()
        self._meta = meta
        self._device = torch.device(device)
        # The snapshot helpers read the persistent names that are still meta.
        if meta:
            self.qweight = nn.Parameter(
                torch.empty(0, dtype=torch.int32, device="meta"), requires_grad=False
            )

    def checkpoint_payload_is_meta(self):
        return self._meta

    def runtime_device(self):
        return self._device


class _Model(nn.Module):
    def __init__(self, layer, device_map=None):
        super().__init__()
        self.layer = layer
        if device_map is not None:
            self.hf_device_map = device_map


def test_meta_layer_without_a_hook_is_reselected_when_the_placement_is_cpu():
    """The exact state `max_memory` resolution leaves behind (#6383)."""

    layer = _MetaMarlin(meta=True, device="cpu")
    model = _Model(layer)

    assert _offload_execution_device(layer, None) == "cpu"
    assert _is_cpu_execution_device(_offload_execution_device(layer, None))
    assert _marlin_needs_offload_kernel(model, "layer", layer) is True


def test_meta_layer_with_a_writable_snapshot_keeps_marlin():
    """A dispatched layer with an in-memory map uses the #5022 refresh path."""

    layer = _MetaMarlin(meta=True, device="cpu")
    add_hook_to_module(
        layer,
        AlignDevicesHook(
            execution_device=0,
            offload=True,
            weights_map={"qweight": torch.zeros(1, dtype=torch.int32)},
        ),
    )
    model = _Model(layer)

    assert _marlin_needs_offload_kernel(model, "layer", layer) is False


def test_meta_layer_with_a_disk_backed_snapshot_is_reselected():
    layer = _MetaMarlin(meta=True, device="cpu")
    add_hook_to_module(
        layer,
        AlignDevicesHook(
            execution_device=0,
            offload=True,
            weights_map=OffloadedWeightsLoader(
                state_dict={}, index={"qweight": "/tmp/off"}
            ),
        ),
    )
    model = _Model(layer)

    assert _marlin_needs_offload_kernel(model, "layer", layer) is True


def test_resident_gpu_layer_is_left_alone():
    layer = _MetaMarlin(meta=False, device="cuda:0")
    model = _Model(layer, device_map={"layer": 0})

    assert _marlin_needs_offload_kernel(model, "layer", layer) is False


def test_resident_cpu_layer_is_reselected():
    """The all-CPU `device_map="auto"` result has no hook and no map."""

    layer = _MetaMarlin(meta=False, device="cpu")
    model = _Model(layer)

    assert _marlin_needs_offload_kernel(model, "layer", layer) is True
