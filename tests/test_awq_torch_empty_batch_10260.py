# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10260: an empty AWQ Torch batch must not decode the dense weight."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear


def _layer(
    in_features: int = 1024,
    out_features: int = 1024,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> AwqTorchLinear:
    layer = AwqTorchLinear(
        bits=4,
        group_size=group_size,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        dtype=dtype,
        register_buffers=True,
    )
    layer.scales.fill_(1.0)
    layer.qweight.fill_(1)
    layer.qzeros.zero_()
    layer.post_init()
    return layer.eval()


@pytest.mark.parametrize(
    "shape",
    [(0, 1024), (2, 0, 1024), (0, 3, 1024), (2, 3, 0, 1024)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_empty_batch_skips_dense_decode(shape, dtype):
    layer = _layer(dtype=dtype)

    with mock.patch.object(
        layer,
        "_dequantize_weight_for_inference",
        side_effect=AssertionError("decoded empty batch"),
    ) as decode:
        out = layer(torch.empty(shape, dtype=dtype))

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], 1024)
    assert out.dtype == dtype


@pytest.mark.parametrize("shape", [(0, 32), (2, 0, 32), (1, 0, 3, 32)])
def test_empty_batch_keeps_adapter_in_graph(shape):
    a = torch.ones(32, 1, dtype=torch.bfloat16, requires_grad=True)
    b = torch.ones(1, 32, dtype=torch.bfloat16, requires_grad=True)
    layer = _layer(
        in_features=32,
        out_features=32,
        group_size=32,
        dtype=torch.bfloat16,
    )
    layer.adapter = Lora(rank=1, lora_A=a, lora_B=b)

    with mock.patch.object(
        layer,
        "_dequantize_weight_for_inference",
        side_effect=AssertionError("decoded empty batch"),
    ) as decode:
        out = layer(torch.empty(shape, dtype=torch.bfloat16))

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], 32)
    assert out.requires_grad

    out.sum().backward()
    assert a.grad is not None and torch.count_nonzero(a.grad) == 0
    assert b.grad is not None and torch.count_nonzero(b.grad) == 0


@pytest.mark.parametrize("shape", [(2, 0), (0, 16)])
def test_invalid_empty_shape_still_raises(shape):
    layer = _layer(in_features=32, out_features=32, group_size=32)

    with pytest.raises(RuntimeError):
        layer(torch.empty(shape, dtype=torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("in_features", [1024, 4096])
def test_empty_batch_allocates_no_weight_scratch(in_features):
    device = torch.device("cuda", 0)
    layer = _layer(in_features=in_features, out_features=in_features).to(device)
    x = torch.empty((0, in_features), dtype=torch.float16, device=device)

    # Warm the path before resetting the allocator peak for the measured call.
    layer(x)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)

    out = layer(x)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base

    assert out.shape == (0, in_features)
    assert peak < 1024 * 1024
