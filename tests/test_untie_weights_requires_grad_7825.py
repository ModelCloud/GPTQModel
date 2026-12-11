# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""``untie_weights`` must not change a parameter's training state (#7825).

Cloning a tied alias into a fresh ``nn.Parameter`` defaulted to
``requires_grad=True``, silently unfreezing frozen weights and raising for
frozen integer tensors.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils.safetensor import untie_weights


pytestmark = [pytest.mark.cpu]


def test_frozen_aliases_stay_frozen():
    model = torch.nn.Module()
    model.a = model.b = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    untie_weights(model)

    assert model.a is not model.b
    assert model.a.requires_grad is False
    assert model.b.requires_grad is False
    assert torch.equal(model.a, model.b)


def test_trainable_aliases_stay_trainable():
    model = torch.nn.Module()
    model.a = model.b = torch.nn.Parameter(torch.ones(2), requires_grad=True)

    untie_weights(model)

    assert model.a is not model.b
    assert model.a.requires_grad is True
    assert model.b.requires_grad is True
    assert torch.equal(model.a, model.b)


def test_frozen_integer_aliases_do_not_raise():
    model = torch.nn.Module()
    model.a = model.b = torch.nn.Parameter(
        torch.ones(2, dtype=torch.int64), requires_grad=False
    )

    untie_weights(model)

    assert model.a is not model.b
    assert model.a.dtype == torch.int64
    assert model.a.requires_grad is False
    assert model.b.requires_grad is False
    assert torch.equal(model.a, model.b)
