# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SINQ packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx import SINQMlxQuantLinear
from gptqmodel.nn_modules.qlinear.mlx_sinq import MlxSINQLinear
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(bits, group_size, in_features, out_features, *, seed=0):
    torch.manual_seed(seed)
    linear = SinqLinear(
        bits=bits, group_size=group_size, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
    )
    generator = torch.Generator().manual_seed(seed)
    linear.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, linear.qweight.shape,
            dtype=torch.int32, generator=generator,
        )
    )
    linear.qzeros.copy_(
        torch.randint(
            0, 2**31 - 1, linear.qzeros.shape,
            dtype=torch.int32, generator=generator,
        )
    )
    linear.scales.copy_(
        torch.rand(linear.scales.shape, generator=generator) * 0.1 + 0.01
    )
    linear.sinq_scale.copy_(
        torch.rand(in_features, generator=generator) * 0.5 + 0.5
    )
    linear.bias.copy_(torch.randn(out_features, generator=generator))
    return linear


def _mlx_linear(linear):
    weight, scales, biases, params = SINQMlxQuantLinear.pack_source(linear)
    inner = nn.QuantizedLinear(
        linear.in_features,
        linear.out_features,
        bias=True,
        group_size=params["group_size"],
        bits=params["bits"],
    )
    inner.weight = mx.array(weight)
    inner.scales = mx.array(scales).astype(mx.float16)
    inner.biases = mx.array(biases).astype(mx.float16)
    inner.bias = mx.array(linear.bias.numpy()).astype(mx.float16)
    return MlxSINQLinear(inner, linear.sinq_scale.numpy())


@pytest.mark.parametrize("bits,group_size", [(2, 64), (4, 128), (8, 128)])
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_mlx_sinq_forward_matches_torch(bits, group_size, rows):
    linear = _linear(bits, group_size, 256, 64)
    x = torch.randn(rows, 256)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    atol = 0.5 if bits == 8 else 5e-2
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=2e-3, atol=atol,
    )


def test_mlx_sinq_rejects_2d_and_codebook_layouts():
    linear = _linear(4, 128, 256, 64)
    linear.sinq_scale = torch.ones(2, 256)
    assert not SINQMlxQuantLinear.source_compatible(linear)

    linear = _linear(4, 128, 256, 64)
    linear.codebook = "nf4"
    assert not SINQMlxQuantLinear.source_compatible(linear)


def test_mlx_sinq_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=4, group_size=128, desc_act=False, sym=False,
        backend=BACKEND.MLX, format=FORMAT.SINQ, quant_method=METHOD.SINQ,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "SINQMlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=4, group_size=128, desc_act=False, sym=False,
        pack_dtype=torch.int32, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.SINQ, FORMAT.SINQ, None,
    ) == BACKEND.MLX


def test_mlx_sinq_loader_wraps_quantized_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    linear = _linear(4, 128, 256, 64)

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.linear = nn.Linear(256, 64, bias=True)

        def __call__(self, x):
            return self.linear(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.linear = linear
    model, config = mlx_utils._packed_mlx_weights(holder, {}, "lm_head")
    assert isinstance(model.linear, MlxSINQLinear)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, 3, 256)
    expected = linear(x.reshape(-1, 256)).reshape(2, 3, 64)
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=2e-3, atol=5e-2,
    )
