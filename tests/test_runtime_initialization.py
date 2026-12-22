# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned guarded initializers used by port ``_init_weights``."""

import pytest
import torch
import transformers.initialization as framework_init
from torch import nn

from gptqmodel.models.ports.runtime import initialization as init
from gptqmodel.models.ports.runtime.model_base import PreTrainedModel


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
    # A process-wide ``torch.nn.init`` swap must not affect the snapshot.
    original = init.TORCH_INIT_FUNCTIONS["normal_"]
    torch.nn.init.normal_ = lambda *args, **kwargs: None
    try:
        assert init.TORCH_INIT_FUNCTIONS["normal_"] is original
    finally:
        torch.nn.init.normal_ = original


def test_multihead_attention_partial_load_keeps_loaded_tensors():
    from types import SimpleNamespace

    model = object.__new__(PreTrainedModel)
    model.config = SimpleNamespace(initializer_range=0.02)
    attention = nn.MultiheadAttention(embed_dim=8, num_heads=2)
    loaded_weight = 0.123
    with torch.no_grad():
        attention.in_proj_weight.fill_(loaded_weight)
        attention.in_proj_bias.fill_(0.456)
    attention.in_proj_weight._is_hf_initialized = True

    model._init_weights(attention)

    torch.testing.assert_close(attention.in_proj_weight, torch.full_like(attention.in_proj_weight, loaded_weight))
    torch.testing.assert_close(attention.in_proj_bias, torch.zeros_like(attention.in_proj_bias))
