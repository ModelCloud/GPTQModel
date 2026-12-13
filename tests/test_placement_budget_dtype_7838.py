# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A budget must size a meta shell at the dtype it will hold after loading (#7838).

``Placement.bind`` documents ``dtype`` as the loaded floating-point dtype, but
``plan_budget`` measured the shell's own element size. A downcast model was
rejected even when it fit exactly, and an upcast model was admitted over its
explicit byte limit.
"""

import pytest
import torch

from gptqmodel.weight_loader import Placement
from gptqmodel.weight_loader.placement import PlacementError


@pytest.mark.parametrize(
    ("shell", "loaded", "fits"),
    [
        (torch.float32, torch.float16, True),
        (torch.float16, torch.float32, False),
        (torch.float32, torch.float32, False),
        (torch.float16, torch.float16, True),
    ],
)
def test_budget_sizes_the_loaded_dtype(shell, loaded, fits):
    model = torch.nn.Linear(4, 4, bias=False, device="meta", dtype=shell)
    placement = Placement.budget({"cpu": 32})
    if fits:
        assert placement.bind(model, dtype=loaded).rules["weight"].storage.type == "cpu"
    else:
        with pytest.raises(PlacementError, match="has no device left"):
            placement.bind(model, dtype=loaded)


def test_budget_without_dtype_keeps_the_shell_width():
    model = torch.nn.Linear(4, 4, bias=False, device="meta", dtype=torch.float32)
    # 64 bytes of shell FP32 weights do not fit a 32-byte budget.
    with pytest.raises(PlacementError, match="has no device left"):
        Placement.budget({"cpu": 32}).bind(model)
    # ...and exactly fit a 64-byte one.
    assert Placement.budget({"cpu": 64}).bind(model).rules["weight"].storage.type == "cpu"


@pytest.mark.parametrize("already_tied", [False, True])
def test_budget_counts_tied_weight_once(already_tied):
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(2, 2, device="meta")
    model.head = torch.nn.Linear(2, 2, device="meta")
    if already_tied:
        model.head.weight = model.embed.weight
        ties = ()
    else:
        ties = (("embed.weight", "head.weight"),)

    bound = Placement.budget({"cpu": 24}).bind(model, tied_groups=ties)
    assert bound.resolve("embed.weight") == bound.resolve("head.weight")
    assert bound.resolve("head.bias").storage == torch.device("cpu")
    with pytest.raises(PlacementError, match="does not fit"):
        Placement.budget({"cpu": 23}).bind(model, tied_groups=ties)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two visible CUDA devices")
def test_budget_packs_tied_owners_before_enforcing_device_caps():
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(2, 2, device="meta")
    model.head = torch.nn.Linear(2, 2, device="meta")
    model.head.weight = model.embed.weight

    bound = Placement.budget({"cuda:0": 16, "cuda:1": 24}).bind(model)
    assert bound.resolve("embed.weight").storage == torch.device("cuda:1")
    assert bound.resolve("head.weight") == bound.resolve("embed.weight")
    assert bound.resolve("head.bias") == bound.resolve("embed.weight")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two visible CUDA devices")
@pytest.mark.parametrize("already_tied", [False, True])
def test_tensor_rules_respect_checkpoint_declared_ties(already_tied):
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(2, 2, device="meta")
    model.head = torch.nn.Linear(2, 2, device="meta")
    if already_tied:
        model.head.weight = model.embed.weight
        ties = ()
    else:
        ties = (("embed.weight", "head.weight"),)
    placement = Placement({"": "cpu", "embed.weight": "cuda:0", "head.weight": "cuda:1"})
    bound = placement.bind(model, tied_groups=ties)
    bound.check(model)
    assert bound.resolve("embed.weight").storage == torch.device("cuda:0")
    assert bound.resolve("head.weight") == bound.resolve("embed.weight")
