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
        (torch.float32, torch.float32, True),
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
