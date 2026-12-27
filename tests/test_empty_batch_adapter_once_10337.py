# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10337: an empty batch must apply a linear adapter exactly once."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear


IN_FEATURES = 64
OUT_FEATURES = 16
DTYPE = torch.float16

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]

KINDS = [
    "vptq",
    pytest.param(
        "vptq_cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available() or torch.version.hip is not None,
            reason="VPTQ_CUDA requires a CUDA build",
        ),
    ),
    "tetra",
    "fitq",
    "macaq",
]


class CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out


def _make(kind: str) -> torch.nn.Module:
    if kind == "vptq":
        return VPTQLinear(
            bits=3,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            bias=False,
            register_buffers=False,
        )
    if kind == "vptq_cuda":
        return VPTQCudaLinear(
            bits=3,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            bias=False,
            register_buffers=False,
        )
    if kind == "tetra":
        return TetraLinear(
            bits=2,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            bias=False,
            register_buffers=False,
        )
    if kind == "fitq":
        return FITQLinear(
            bits=4,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            bias=False,
            register_buffers=False,
        )
    if kind == "macaq":
        return MacaqLinear(
            bits=4,
            group_size=32,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            bias=False,
            register_buffers=False,
        )
    raise AssertionError(f"unknown kind: {kind}")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES)])
def test_empty_batch_applies_adapter_once(kind, device, shape):
    module = _make(kind).to(device)
    adapter = CountingAdapter()
    module.adapter = adapter
    x = torch.empty(shape, dtype=DTYPE, device=device)

    out = module(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == DTYPE
    assert out.device == x.device
    assert len(adapter.calls) == 1
