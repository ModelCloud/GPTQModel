# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned guarded initializers used by port ``_init_weights``."""

import pytest
import torch
import transformers.initialization as framework_init

from gptqmodel.models.ports.runtime import initialization as init


CASES = {
    "uniform_": (torch.empty(4, 4), {}),
    "normal_": (torch.empty(4, 4), {"std": 0.5}),
    "constant_": (torch.empty(4, 4), {"val": 0.25}),
    "ones_": (torch.empty(4, 4), {}),
    "zeros_": (torch.empty(4, 4), {}),
    "eye_": (torch.empty(4, 4), {}),
    "dirac_": (torch.empty(8, 4, 2, 2), {}),
    "xavier_uniform_": (torch.empty(4, 4), {}),
    "xavier_normal_": (torch.empty(8, 4), {}),
    "kaiming_uniform_": (torch.empty(8, 4), {"a": 0.1}),
    "kaiming_normal_": (torch.empty(8, 4), {"nonlinearity": "relu"}),
    "trunc_normal_": (torch.empty(8, 4), {"std": 0.5}),
    "orthogonal_": (torch.empty(8, 8), {}),
    "sparse_": (torch.empty(8, 8), {"sparsity": 0.5}),
    "lecun_normal_": (torch.empty(16, 16), {}),
    "default_flax_embed_init_": (torch.empty(16, 16), {}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_the_framework_initializer(name):
    shape, kwargs = CASES[name]
    torch.manual_seed(1234)
    expected = getattr(framework_init, name)(shape.clone(), **kwargs)
    torch.manual_seed(1234)
    actual = getattr(init, name)(shape.clone(), **kwargs)
    assert torch.equal(actual, expected), name


def test_copy_matches_the_framework():
    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    expected = framework_init.copy_(torch.zeros(4, 4), source)
    actual = init.copy_(torch.zeros(4, 4), source)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_loaded_parameter_is_never_overwritten(name):
    shape, kwargs = CASES[name]
    tensor = torch.full(shape.shape, 7.0)
    tensor._is_hf_initialized = True
    getattr(init, name)(tensor, **kwargs)
    assert torch.equal(tensor, torch.full(shape.shape, 7.0)), name


def test_torch_init_functions_are_snapshotted():
    # ``no_init_weights`` swaps torch.nn.init process-wide; the snapshot must not follow it.
    original = init.TORCH_INIT_FUNCTIONS["normal_"]
    torch.nn.init.normal_ = lambda *args, **kwargs: None
    try:
        assert init.TORCH_INIT_FUNCTIONS["normal_"] is original
    finally:
        torch.nn.init.normal_ = original
