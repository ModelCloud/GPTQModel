# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The HF bridge handles models Accelerate dispatched (#6499).

Optimum and PEFT load GPT-QModel checkpoints through plain Transformers, where
Accelerate places the model for ``device_map``. The bridge's offload handling
(``hf_gptqmodel_post_init`` -> Marlin reselection / CPU-offload repack) must
recognize Accelerate's hooks and weights maps, not only GPT-QModel's.
"""

import importlib.util

import pytest
import torch
from torch import nn

from gptqmodel.utils.model import (
    _cpu_offload_writable_storage,
    _layer_offload_hook,
    has_cpu_offload_hooks,
    hf_gptqmodel_post_init,
)


pytestmark = pytest.mark.skipif(importlib.util.find_spec("accelerate") is None, reason="needs Accelerate")


def _accelerate_cpu_offloaded():
    from accelerate import cpu_offload

    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    cpu_offload(model[1], execution_device=torch.device("cpu"))
    return model


def test_accelerate_offload_hook_is_recognized():
    model = _accelerate_cpu_offloaded()
    assert has_cpu_offload_hooks(model)
    hook = _layer_offload_hook(model[1])
    assert type(hook).__module__ == "accelerate.hooks"
    storage, prefix, disk_index = _cpu_offload_writable_storage(hook.weights_map)
    assert "weight" in {key[len(prefix):] for key in storage if key.startswith(prefix)}
    assert disk_index is None or isinstance(disk_index, dict)


def test_bridge_post_init_accepts_an_accelerate_dispatched_model():
    model = _accelerate_cpu_offloaded()
    assert hf_gptqmodel_post_init(model, use_act_order=False) is model
    out = model(torch.ones(1, 4))
    assert torch.isfinite(out).all()
