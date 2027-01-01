# SPDX-License-Identifier: Apache-2.0
"""Packed linear buffers must follow the active default device.

Checkpoint restore builds packed templates inside ``torch.device("meta")``.
Allocating persistent buffers on a hard-coded CPU device turns the lazy
template into real host memory before its checkpoint tensors are materialized.
"""

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper.checkpoint_modules import (
    packed_module_config,
    restore_packed_module,
)
from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import (
    FITQConfig,
    LLVQConfig,
    MacaqConfig,
    TetraConfig,
)


pytestmark = [pytest.mark.cpu]

_CASES = [
    pytest.param(
        MacaqLinear,
        MacaqConfig,
        {
            "bits": 4,
            "group_size": 32,
            "in_features": 64,
            "out_features": 8,
            "had_block": 64,
        },
        {"bits": 4, "group_size": 32, "offload": OffloadConfig(enabled=False)},
        id="macaq",
    ),
    pytest.param(
        MacaqLinear,
        MacaqConfig,
        {
            "bits": 4,
            "group_size": 32,
            "in_features": 64,
            "out_features": 8,
            "rotation": "none",
            "pre_mode": "none",
            "activation_precision": "w4a16",
        },
        {
            "bits": 4,
            "group_size": 32,
            "offload": OffloadConfig(enabled=False),
            "rotation": "none",
            "pre_mode": "none",
            "activation_precision": "w4a16",
        },
        id="macaq-plain-mxfp4",
    ),
    pytest.param(
        FITQLinear,
        FITQConfig,
        {"bits": 4, "in_features": 64, "out_features": 16},
        {"bits": 4, "offload": OffloadConfig(enabled=False)},
        id="fitq",
    ),
    pytest.param(
        TetraLinear,
        TetraConfig,
        {"bits": 2, "in_features": 64, "out_features": 8},
        {"bits": 2, "offload": OffloadConfig(enabled=False)},
        id="tetra",
    ),
    pytest.param(
        LLVQLinear,
        LLVQConfig,
        {"bits": 2, "in_features": 64, "out_features": 8},
        {"bits": 2, "offload": OffloadConfig(enabled=False)},
        id="llvq",
    ),
]


def _non_meta(state):
    return {
        key: value.device.type
        for key, value in state.items()
        if value.device.type != "meta"
    }


@pytest.mark.parametrize("module_cls,config_cls,module_kwargs,config_kwargs", _CASES)
@pytest.mark.parametrize("bias", [False, True])
def test_meta_context_construction_keeps_buffers_on_meta(
    module_cls, config_cls, module_kwargs, config_kwargs, bias
):
    del config_cls, config_kwargs
    with torch.device("meta"):
        module = module_cls(bias=bias, register_buffers=True, **module_kwargs)

    state = module.state_dict()
    assert state
    assert not _non_meta(state), _non_meta(state)


@pytest.mark.parametrize("module_cls,config_cls,module_kwargs,config_kwargs", _CASES)
@pytest.mark.parametrize("bias", [False, True])
def test_restore_packed_module_builds_meta_buffers(
    module_cls, config_cls, module_kwargs, config_kwargs, bias
):
    config = config_cls(**config_kwargs)
    source = module_cls(bias=bias, register_buffers=True, **module_kwargs)
    spec = packed_module_config(source, config, module_name="proj")

    restored = restore_packed_module(
        spec,
        name="proj",
        config=config,
        kernel=module_cls,
        lm_head_name="lm_head",
    )

    source_state = source.state_dict()
    restored_state = restored.state_dict()
    assert restored_state
    assert {
        key: (value.shape, value.dtype) for key, value in restored_state.items()
    } == {
        key: (value.shape, value.dtype) for key, value in source_state.items()
    }
    assert not _non_meta(restored_state), _non_meta(restored_state)


@pytest.mark.parametrize("module_cls,config_cls,module_kwargs,config_kwargs", _CASES)
def test_cpu_default_device_still_allocates_cpu_buffers(
    module_cls, config_cls, module_kwargs, config_kwargs
):
    del config_cls, config_kwargs
    with torch.device("cpu"):
        module = module_cls(bias=True, register_buffers=True, **module_kwargs)

    state = module.state_dict()
    assert state
    assert all(value.device.type == "cpu" for value in state.values())
