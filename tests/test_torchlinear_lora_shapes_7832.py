# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#7832: LoRA must preserve vector and singleton-batch input shapes."""

from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from gptqmodel.adapter.adapter import Lora  # noqa: E402
from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402


@pytest.mark.parametrize(
    "shape",
    [
        (32,),
        (1, 2, 3, 32),
        (2, 3, 32),
        (1, 32),
    ],
)
def test_lora_preserves_input_batch_dimensions(shape):
    layer = TorchLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=32,
        out_features=32,
        bias=False,
        compile=False,
    )
    layer.post_init()
    layer.adapter = Lora(
        rank=1,
        lora_A=torch.ones(32, 1),
        lora_B=torch.ones(1, 32),
    )

    out = layer(torch.ones(shape))

    assert out.shape == (*shape[:-1], 32)
