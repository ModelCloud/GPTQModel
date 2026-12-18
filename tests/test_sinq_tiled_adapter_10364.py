# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10364: tiled SINQ forwards must apply an attached adapter."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear


IN_FEATURES = 64
OUT_FEATURES = 32
DTYPE = torch.float16


class CountingAddOne:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out + 1


def _layer(*, codebook: str, tiling_mode: str, bias: bool, device: str) -> SinqLinear:
    layer = SinqLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=bias,
        codebook=codebook,
        tiling_mode=tiling_mode,
        compile=False,
    ).to(device=device)
    with torch.no_grad():
        layer.qweight.fill_(0)
        layer.qzeros.zero_()
        layer.scales.fill_(1.0)
        if hasattr(layer, "sinq_zero"):
            layer.sinq_zero.zero_()
        layer.sinq_scale.fill_(1.0)
        if bias:
            layer.bias.fill_(0.25)
    layer.post_init()
    return layer.eval()


@pytest.mark.parametrize(
    "codebook,tiling_mode",
    [
        ("uniform", "1d"),
        ("nf4", "1d"),
        ("uniform", "2d"),
        ("nf4", "2d"),
    ],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_forward_applies_attached_adapter_once(codebook, tiling_mode, device):
    layer = _layer(codebook=codebook, tiling_mode=tiling_mode, bias=True, device=device)
    x = torch.randn(2, 3, IN_FEATURES, dtype=DTYPE, device=device)
    with torch.no_grad():
        base = layer(x)

    adapter = CountingAddOne()
    layer.adapter = adapter
    out = layer(x)

    assert len(adapter.calls) == 1
    assert adapter.calls[0] == (
        (6, IN_FEATURES),
        (2, 3, OUT_FEATURES),
        DTYPE,
        x.device,
    )
    torch.testing.assert_close(out, base + 1, rtol=0, atol=0)
