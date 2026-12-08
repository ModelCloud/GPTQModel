# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TWLA ternary inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx import TWLAMlxQuantLinear
from gptqmodel.nn_modules.qlinear.mlx_twla import MlxTWLALinear
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.twla import kotms_factorize, pack_trits
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(
    in_features=256, out_features=64, *, group_size=128,
    kotms=False, act_bits=16, seed=0,
):
    torch.manual_seed(seed)
    linear = TwlaTorchLinear(
        bits=2, in_features=in_features, out_features=out_features, bias=True,
        group_size=group_size, sym=False, desc_act=False, dtype=torch.float32,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(seed)
    linear.qweight.copy_(
        pack_trits(
            torch.randint(-1, 2, (out_features, in_features), generator=generator)
        )
    )
    linear.scales.copy_(
        torch.rand(linear.scales.shape, generator=generator) * 0.2 + 0.05
    )
    linear.shifts.copy_(
        (torch.rand(linear.shifts.shape, generator=generator) - 0.5) * 0.1
    )
    linear.g_idx.copy_(
        torch.arange(in_features, dtype=torch.int32) // linear.group_size
        if linear.group_size > 0
        else torch.zeros(in_features, dtype=torch.int32)
    )
    dim_l, dim_r = kotms_factorize(in_features)
    linear.twla_l.copy_(
        torch.linalg.qr(torch.randn(dim_l, dim_l, generator=generator))[0]
    )
    linear.twla_r.copy_(
        torch.linalg.qr(torch.randn(dim_r, dim_r, generator=generator))[0]
    )
    linear.twla_enabled.fill_(1 if kotms else 0)
    linear.act_bits.fill_(act_bits)
    linear.act_clip.fill_(1.0)
    linear.bias.copy_(torch.randn(out_features, generator=generator))
    linear.post_init()
    return linear


def _mlx_linear(linear):
    payload = TWLAMlxQuantLinear.native_payload(linear)
    return MlxTWLALinear(
        linear.in_features,
        linear.out_features,
        payload["qweight"],
        payload["scales"],
        payload["shifts"],
        payload["twla_l"],
        payload["twla_r"],
        group_size=payload["group_size"],
        twla_enabled=payload["twla_enabled"],
        act_bits=payload["act_bits"],
        act_clip=payload["act_clip"],
        bias=payload["bias"],
    )


@pytest.mark.parametrize("kotms,act_bits,group_size", [
    (False, 16, 128),
    (True, 16, 128),
    (True, 4, 128),
    (True, 4, -1),
])
@pytest.mark.parametrize("rows", [1, 2, 5, 8, 16, 48, 64])
def test_mlx_twla_forward_matches_torch(kotms, act_bits, group_size, rows):
    linear = _linear(kotms=kotms, act_bits=act_bits, group_size=group_size)
    x = torch.randn(rows, linear.in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    if act_bits < 16:
        rtol, atol = 3e-2, 5e-1
    elif kotms:
        rtol, atol = 5e-3, 5e-2
    else:
        rtol, atol = 2e-3, 5e-2
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=rtol, atol=atol,
    )


def test_mlx_twla_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=2, group_size=128, desc_act=False, sym=False,
        backend=BACKEND.MLX, format=FORMAT.TWLA, quant_method=METHOD.TWLA,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "TWLAMlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=2, group_size=128, desc_act=False, sym=False,
        pack_dtype=torch.int32, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.TWLA, FORMAT.TWLA, None,
    ) == BACKEND.MLX


def test_mlx_twla_loader_builds_custom_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    linear = _linear()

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
    assert isinstance(model.linear, MlxTWLALinear)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, 256)
    expected = linear(x)
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=2e-3, atol=5e-2,
    )
