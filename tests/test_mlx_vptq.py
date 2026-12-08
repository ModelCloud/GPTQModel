# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VPTQ codebook decode and inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx import VPTQMlxQuantLinear
from gptqmodel.nn_modules.qlinear.mlx_vptq import MlxVPTQLinear
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(
    in_features=256, out_features=64, *, vec=(0, 8), cents=(0, 256),
    res=(-1, -1), group=128, norm=False, norm_dim=0, perm=False,
    npercent=0.0, seed=0,
):
    torch.manual_seed(seed)
    module = VPTQLinear(
        bits=2, in_features=in_features, out_features=out_features, bias=True,
        vector_lens=vec, num_centroids=cents, num_res_centroids=res,
        npercent=npercent, group_size=group, group_num=-1,
        enable_norm=norm, norm_dim=norm_dim, enable_perm=perm,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(seed)
    module.indices.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.indices.shape,
            dtype=torch.int32, generator=generator,
        )
    )
    module.centroids.weight.copy_(
        torch.randn(module.centroids.weight.shape, generator=generator)
    )
    if module.enable_residual:
        module.res_centroids.weight.copy_(
            torch.randn(module.res_centroids.weight.shape, generator=generator)
        )
    if module.enable_outlier:
        module.outlier_centroids.weight.copy_(
            torch.randn(module.outlier_centroids.weight.shape, generator=generator)
        )
        module.outlier_indices.copy_(
            torch.randint(
                0, module.outlier_num_centroids, module.outlier_indices.shape,
                dtype=torch.int32, generator=generator,
            )
        )
    if module.enable_norm:
        module.weight_scale.copy_(
            torch.randn(module.weight_scale.shape, generator=generator)
        )
        module.weight_bias.copy_(
            torch.randn(module.weight_bias.shape, generator=generator)
        )
    if module.enable_perm:
        permutation = torch.randperm(in_features, generator=generator)
        module.perm.copy_(permutation.to(torch.int32))
        inverse = torch.empty(in_features, dtype=torch.int32)
        inverse[permutation] = torch.arange(in_features, dtype=torch.int32)
        module.inverse_perm.copy_(inverse)
    module.bias.copy_(torch.randn(out_features, generator=generator))
    return module


def _mlx_linear(module):
    payload = VPTQMlxQuantLinear.native_payload(module)
    return MlxVPTQLinear(
        payload["in_features"],
        payload["out_features"],
        payload["indices"],
        payload["centroids"],
        group_num=payload["group_num"],
        num_centroids=payload["num_centroids"],
        num_indices=payload["num_indices"],
        group_size=payload["group_size"],
        vector_len=payload["vector_len"],
        index_bits=payload["index_bits"],
        row_padding=payload["row_padding"],
        res_centroids=payload["res_centroids"],
        num_res_centroids=payload["num_res_centroids"],
        res_index_bits=payload["res_index_bits"],
        outlier_centroids=payload["outlier_centroids"],
        outlier_indices=payload["outlier_indices"],
        outlier_num_centroids=payload["outlier_num_centroids"],
        outlier_num_indices=payload["outlier_num_indices"],
        outlier_size=payload["outlier_size"],
        outlier_vector_len=payload["outlier_vector_len"],
        outlier_row_padding=payload["outlier_row_padding"],
        inverse_perm=payload["inverse_perm"],
        weight_scale=payload["weight_scale"],
        weight_bias=payload["weight_bias"],
        norm_dim=payload["norm_dim"],
        bias=payload["bias"],
    )


@pytest.mark.parametrize("config", [
    {},
    {"res": (16, 16)},
    {"norm": True},
    {"norm": True, "norm_dim": 1},
    {"perm": True},
    {"vec": (4, 8), "cents": (16, 256), "npercent": 0.1},
    {
        "vec": (4, 8), "cents": (16, 256), "res": (16, 16),
        "npercent": 0.1, "norm": True, "perm": True,
    },
], ids=["plain", "residual", "norm0", "norm1", "perm", "outlier", "all"])
def test_mlx_vptq_decode_matches_torch(config):
    module = _linear(**config)
    expected = module.dequantize(torch.float32).detach().numpy()
    actual = _mlx_linear(module)._weight()
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected)


@pytest.mark.parametrize("config", [
    {},
    {"res": (16, 16)},
    {"norm": True},
    {"perm": True},
    {"vec": (4, 8), "cents": (16, 256), "npercent": 0.1},
], ids=["plain", "residual", "norm", "perm", "outlier"])
@pytest.mark.parametrize("rows", [1, 5, 17, 64])
def test_mlx_vptq_forward_matches_torch(config, rows):
    module = _linear(**config)
    x = torch.randn(rows, module.in_features)
    expected = module(x).detach().numpy()
    actual = _mlx_linear(module)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected, rtol=2e-3, atol=5e-2,
    )


@pytest.mark.parametrize("config", [
    {},
    {"res": (16, 16)},
    {"norm": True},
    {"norm": True, "norm_dim": 1},
    {"perm": True},
    {"vec": (4, 8), "cents": (16, 256), "npercent": 0.1},
    {
        "vec": (4, 8), "cents": (16, 256), "res": (16, 16),
        "npercent": 0.1, "norm": True, "perm": True,
    },
], ids=["plain", "residual", "norm0", "norm1", "perm", "outlier", "all"])
@pytest.mark.parametrize("rows", [1, 2, 5, 8, 48])
def test_mlx_vptq_gemv_matches_dense(config, rows):
    module = _linear(**config)
    linear = _mlx_linear(module)
    x = torch.randn(rows, module.in_features)
    flat = mx.array(x.numpy()).astype(mx.float32)
    expected = mx.matmul(flat, linear._weight().transpose())
    if "bias" in linear:
        expected = expected + linear.bias
    actual = linear(mx.array(x.numpy()))
    mx.eval(expected, actual)
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), rtol=2e-3, atol=5e-2,
    )


def test_mlx_vptq_gemv_falls_back_for_float32_codebooks():
    module = _linear()
    linear = _mlx_linear(module)
    linear.centroids = linear.centroids.astype(mx.float32)
    x = torch.randn(1, module.in_features)
    expected = (mx.matmul(
        mx.array(x.numpy()).astype(mx.float32),
        linear._weight().transpose(),
    ) + linear.bias)
    actual = linear(mx.array(x.numpy()))
    mx.eval(expected, actual)
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), rtol=2e-3, atol=5e-2,
    )


def test_mlx_vptq_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=2, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.VPTQ, quant_method=METHOD.VPTQ,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "VPTQMlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=2, group_size=-1, desc_act=False, sym=True,
        pack_dtype=torch.int32, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.VPTQ, FORMAT.VPTQ, None,
    ) == BACKEND.MLX


def test_mlx_vptq_loader_builds_custom_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    module = _linear()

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
    holder.linear = module
    model, config = mlx_utils._packed_mlx_weights(holder, {}, "lm_head")
    assert isinstance(model.linear, MlxVPTQLinear)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, 256)
    expected = module(x).detach().numpy()
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected, rtol=2e-3, atol=5e-2,
    )
