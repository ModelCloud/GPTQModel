# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx_nvfp4 import MlxNVFP4Linear
from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(in_features, out_features, *, bias=True, seed=0):
    torch.manual_seed(seed)
    linear = NVFP4Linear(
        bits=4, in_features=in_features, out_features=out_features, bias=bias,
    )
    generator = torch.Generator().manual_seed(seed)
    linear.weight.copy_(
        torch.randint(
            0, 256, linear.weight.shape, dtype=torch.uint8, generator=generator,
        )
    )
    linear.weight_scale.copy_(
        torch.randint(
            1, 127, linear.weight_scale.shape,
            dtype=torch.uint8, generator=generator,
        )
    )
    linear.weight_scale_2.copy_(torch.tensor(0.01))
    if bias:
        linear.bias.copy_(torch.randn(out_features, generator=generator))
    return linear


def _mlx_linear(linear):
    return MlxNVFP4Linear(
        linear.in_features,
        linear.out_features,
        linear.weight.numpy(),
        linear.weight_scale.numpy(),
        float(linear.weight_scale_2),
        linear.bias.numpy() if linear.bias is not None else None,
    )


@pytest.mark.parametrize("in_features,out_features,bias", [
    (128, 5, True),
    (256, 7, False),
    (512, 33, True),
])
@pytest.mark.parametrize("rows", [1, 4, 17])
def test_mlx_nvfp4_forward_matches_torch(in_features, out_features, bias, rows):
    linear = _linear(in_features, out_features, bias=bias)
    x = torch.randn(rows, in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    tolerance = 3e-4 if rows <= 8 else 5e-1
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=tolerance,
    )


def test_mlx_nvfp4_fallback_prefill_matches_torch():
    linear = _linear(512, 640, bias=True)
    module = _mlx_linear(linear)
    module._native_nvfp4 = False
    x = torch.randn(128, 512)
    expected = linear(x)
    actual = module(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-1,
    )


def test_mlx_nvfp4_fallback_full_and_tiled_prefill_match(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_nvfp4

    linear = _linear(512, 640, bias=True)
    module = _mlx_linear(linear)
    module._native_nvfp4 = False
    x = mx.array(torch.randn(96, 512).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_nvfp4, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-6)


def test_mlx_nvfp4_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=4, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.NVFP4, quant_method=METHOD.NVFP4,
        device=DEVICE.MPS, pack_dtype=torch.uint8, dtype=torch.float16,
    )
    assert selected.__name__ == "NVFP4MlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=4, group_size=-1, desc_act=False, sym=True,
        pack_dtype=torch.uint8, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.NVFP4, FORMAT.NVFP4, None,
    ) == BACKEND.MLX


def test_mlx_nvfp4_custom_metal_fallback():
    linear = _linear(256, 7, bias=True)
    module = _mlx_linear(linear)
    x = torch.randn(4, 256)
    expected = linear(x)
    module._native_nvfp4 = False
    actual = module(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=3e-4,
    )
