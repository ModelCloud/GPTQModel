# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tetra packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx_tetra import MlxTetraLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.mlx_tetra import tetra_decode_mlx, tetra_metal_tables
from gptqmodel.quantization.tetra_codec import tetra_decode_words, tetra_tables
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _words(count):
    return (
        torch.randint(0, 1 << 47, (count,), dtype=torch.int64)
        | (torch.randint(0, 2, (count,), dtype=torch.int64) << 47)
    )


def _codes(words):
    codes = torch.zeros((*words.shape, 6), dtype=torch.uint8)
    for index in range(6):
        codes[..., index] = ((words >> (8 * index)) & 0xFF).to(torch.uint8)
    return codes


def _torch_linear(in_features, out_features, *, tail=True, bias=True, seed=9):
    torch.manual_seed(seed)
    linear = TetraLinear(
        2, in_features, out_features, bias=bias, backend=BACKEND.TETRA_TORCH,
    )
    words = _words(out_features * linear.nblocks).reshape(out_features, linear.nblocks)
    linear.codes.copy_(_codes(words))
    linear.row_scales.copy_(torch.rand(out_features) * 1.5 + 0.2)
    linear.gain_centroids.copy_(torch.tensor([1.1, 1.7]))
    linear.rotation_signs.copy_(torch.randn(in_features).sign())
    if linear.rotation_k > 1:
        linear.rotation_small.copy_(
            torch.linalg.qr(torch.randn(linear.rotation_k, linear.rotation_k))[0]
        )
    if tail and linear.tail_len:
        linear.tail.copy_(torch.randn(out_features, linear.tail_len) * 0.1)
    if bias:
        linear.bias.copy_(torch.randn(out_features))
    return linear


def _mlx_linear(linear):
    return MlxTetraLinear(
        linear.in_features,
        linear.out_features,
        linear.codes.numpy(),
        linear.row_scales.numpy(),
        linear.gain_centroids.numpy(),
        linear.rotation_signs.numpy(),
        linear.rotation_small.numpy(),
        linear.tail.numpy() if linear.tail_len else None,
        linear.bias.numpy() if linear.bias is not None else None,
    )


def test_mlx_tetra_decode_matches_torch():
    words = _words(37)
    scales = torch.rand(37) + 0.5
    gains = torch.tensor([1.1, 1.7])
    expected, _ = tetra_decode_words(words, scales, gains, tetra_tables("cpu"))
    actual = tetra_decode_mlx(
        mx.array(_codes(words).reshape(37, 1, 6).numpy()),
        mx.array(scales.numpy()),
        mx.array(gains.numpy()),
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected.numpy(), rtol=0, atol=2e-6)


@pytest.mark.parametrize("in_features,out_features", [
    (24, 5),
    (96, 7),
    (384, 9),
])
def test_mlx_tetra_forward_matches_torch(in_features, out_features):
    linear = _torch_linear(in_features, out_features)
    x = torch.randn(4, in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-5,
    )


def test_mlx_tetra_wide_gemv_matches_torch():
    # A layer twice as wide as it is deep keeps the fused GEMV in play.
    linear = _torch_linear(192, 384, tail=False, bias=False, seed=13)
    x = torch.randn(8, 192)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-5,
    )


def test_mlx_tetra_square_layer_skips_gemv(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_tetra

    linear = _torch_linear(192, 192, tail=False, bias=False, seed=29)
    module = _mlx_linear(linear)
    calls = []
    gemv = mlx_tetra.tetra_gemv_mlx

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return gemv(*args, **kwargs)

    monkeypatch.setattr(mlx_tetra, "tetra_gemv_mlx", counted)
    mx.eval(module(mx.array(torch.randn(32, 192).numpy())))
    assert calls == []


def test_mlx_tetra_prefill_matches_torch():
    linear = _torch_linear(384, 33, tail=False, bias=False, seed=17)
    x = torch.randn(128, 384)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-2,
    )


def test_mlx_tetra_dense_prefill_path_matches_torch(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_tetra

    linear = _torch_linear(384, 33, tail=False, bias=False, seed=11)
    x = torch.randn(17, 384)
    expected = linear(x)
    monkeypatch.setattr(mlx_tetra, "gemv_applies", lambda *a, **k: False)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-2,
    )


def test_mlx_tetra_full_and_tiled_prefill_match(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_tetra

    linear = _torch_linear(384, 33, tail=False, bias=False, seed=19)
    module = _mlx_linear(linear)
    x = mx.array(torch.randn(96, 384).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_tetra, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-6)


def test_mlx_tetra_wide_tiled_prefill_matches_full(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_tetra

    # 4160 outputs span two 2048-row tiles plus a remainder tile.
    linear = _torch_linear(128, 4160, tail=False, bias=False, seed=23)
    module = _mlx_linear(linear)
    x = mx.array(torch.randn(64, 128).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_tetra, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-5)


def test_mlx_tetra_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=2, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.TETRA, quant_method=METHOD.TETRA,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "TetraMlxQuantLinear"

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
        METHOD.TETRA, FORMAT.TETRA, None,
    ) == BACKEND.MLX


def test_mlx_tetra_tables_are_uploaded_once():
    first = tetra_metal_tables()
    second = tetra_metal_tables()
    assert all(left is right for left, right in zip(first, second))
