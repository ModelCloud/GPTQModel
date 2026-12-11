# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#7834: an empty inference batch must not decode the dense weight."""

from __future__ import annotations

from unittest import mock

import pytest


torch = pytest.importorskip("torch")

from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402


@pytest.mark.parametrize("shape", [(0, 1024), (2, 0, 1024), (0, 3, 1024)])
def test_empty_batch_skips_dense_decode(shape):
    layer = TorchLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=1024,
        out_features=2048,
        bias=False,
        compile=False,
    )
    layer.post_init()

    with mock.patch.object(
        layer, "dequantize_weight", side_effect=AssertionError("decoded empty batch")
    ) as decode:
        out = layer(torch.empty(shape))

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], 2048)
    assert out.dtype == torch.float32


def test_zero_width_input_raises_like_torch_linear():
    """#7902: ``[N, 0]`` is a shape error, not an empty batch."""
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

    with pytest.raises(RuntimeError):
        layer(torch.empty(2, 0))
