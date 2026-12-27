# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLVQ packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.nn_modules.qlinear.mlx_llvq import MlxLLVQLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.llvq_codec import SHAPE_COUNT, llvq_decode_words, llvq_tables
from gptqmodel.quantization.mlx_llvq import (
    llvq_decode_mlx,
    llvq_gemv_mlx,
    llvq_metal_tables,
    llvq_rotate_mlx,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _words(count):
    shapes = torch.randint(0, SHAPE_COUNT, (count,), dtype=torch.int64)
    gains = torch.randint(0, 2, (count,), dtype=torch.int64) << 47
    return shapes | gains


def _codes(words):
    codes = torch.zeros((*words.shape, 6), dtype=torch.uint8)
    for index in range(6):
        codes[..., index] = ((words >> (8 * index)) & 0xFF).to(torch.uint8)
    return codes


def _torch_linear(in_features, out_features, *, tail=True, bias=True, seed=7):
    torch.manual_seed(seed)
    linear = LLVQLinear(
        2, in_features, out_features, bias=bias, backend=BACKEND.LLVQ_TORCH,
    )
    words = _words(out_features * linear.nblocks).reshape(out_features, linear.nblocks)
    linear.shell_codes.copy_(_codes(words))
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
    return MlxLLVQLinear(
        linear.in_features,
        linear.out_features,
        linear.shell_codes.numpy(),
        linear.row_scales.numpy(),
        linear.gain_centroids.numpy(),
        linear.rotation_signs.numpy(),
        linear.rotation_small.numpy(),
        linear.tail.numpy() if linear.tail_len else None,
        linear.bias.numpy() if linear.bias is not None else None,
    )


def test_mlx_llvq_decode_matches_torch():
    words = _words(37)
    scales = torch.rand(37) + 0.5
    gains = torch.tensor([1.1, 1.7])
    expected, _ = llvq_decode_words(words, scales, gains, llvq_tables("cpu"))
    actual = llvq_decode_mlx(
        mx.array(_codes(words).reshape(37, 1, 6).numpy()),
        mx.array(scales.numpy()),
        mx.array(gains.numpy()),
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected.numpy(), rtol=0, atol=2e-6)


def test_mlx_llvq_gemv_matches_decoded_matmul():
    words = _words(37)
    scales = torch.rand(37) + 0.5
    gains = torch.tensor([1.1, 1.7])
    expected, _ = llvq_decode_words(words, scales, gains, llvq_tables("cpu"))
    x = torch.randn(3, 24)
    actual = llvq_gemv_mlx(
        mx.array(x.numpy()),
        mx.array(_codes(words).reshape(37, 1, 6).numpy()),
        mx.array(scales.numpy()),
        mx.array(gains.numpy()),
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), (x @ expected.T).numpy(), rtol=0, atol=2e-6)


@pytest.mark.parametrize("in_features,out_features", [
    (24, 5),
    (96, 7),
    (128, 8),
    (384, 9),
])
def test_mlx_llvq_forward_matches_torch(in_features, out_features):
    linear = _torch_linear(in_features, out_features)
    x = torch.randn(4, in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-5,
    )


def test_mlx_llvq_dense_prefill_path_matches_torch(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_llvq

    linear = _torch_linear(384, 33, tail=False, bias=False, seed=11)
    x = torch.randn(17, 384)
    expected = linear(x)
    monkeypatch.setattr(mlx_llvq, "gemv_applies", lambda *a, **k: False)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    # MLX's matrix units reduce FP32 products; compare the dense path with the
    # same tolerance used by the other packed MLX prefill kernels.
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-2,
    )


def test_mlx_llvq_wide_gemv_matches_torch():
    # A layer twice as wide as it is deep keeps the fused GEMV in play.
    linear = _torch_linear(192, 384, tail=False, bias=False, seed=13)
    x = torch.randn(8, 192)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-5,
    )


def test_mlx_llvq_square_layer_skips_gemv(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_llvq

    linear = _torch_linear(192, 192, tail=False, bias=False, seed=29)
    module = _mlx_linear(linear)
    calls = []
    gemv = mlx_llvq.llvq_gemv_mlx

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return gemv(*args, **kwargs)

    monkeypatch.setattr(mlx_llvq, "llvq_gemv_mlx", counted)
    mx.eval(module(mx.array(torch.randn(32, 192).numpy())))
    assert calls == []


def test_mlx_llvq_prefill_matches_torch():
    linear = _torch_linear(384, 33, tail=False, bias=False, seed=17)
    x = torch.randn(128, 384)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=2e-2,
    )


def test_mlx_llvq_full_and_tiled_prefill_match(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_llvq

    linear = _torch_linear(384, 33, tail=False, bias=False, seed=19)
    module = _mlx_linear(linear)
    x = mx.array(torch.randn(96, 384).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_llvq, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-6)


def test_mlx_llvq_wide_tiled_prefill_matches_full(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_llvq

    # 4160 outputs span two 2048-row tiles plus a remainder tile.
    linear = _torch_linear(128, 4160, tail=False, bias=False, seed=23)
    module = _mlx_linear(linear)
    x = mx.array(torch.randn(64, 128).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_llvq, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-5)


def test_mlx_llvq_empty_input_preserves_shape_and_dtype():
    linear = _torch_linear(96, 7)
    mlx_linear = _mlx_linear(linear)
    out = mlx_linear(mx.zeros((0, 96), dtype=mx.float16))
    mx.eval(out)
    assert out.shape == (0, 7)
    assert out.dtype == mx.float16


def test_mlx_llvq_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=2, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.LLVQ, quant_method=METHOD.LLVQ,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "LLVQMlxQuantLinear"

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
        METHOD.LLVQ, FORMAT.LLVQ, None,
    ) == BACKEND.MLX


def test_mlx_llvq_tables_are_uploaded_once():
    first = llvq_metal_tables()
    second = llvq_metal_tables()
    assert all(left is right for left, right in zip(first, second))


def _host_rotate(values, signs, *, width, blocks):
    """Signed Walsh-Hadamard rotation in the kernel's butterfly order."""

    rows = values.size // values.shape[-1]
    rotated = (
        values.reshape(rows, blocks, width) * signs.reshape(blocks, width)
    ).astype(np.float32)
    stride = 1
    while stride < width:
        rotated = rotated.reshape(rows, blocks, width // (2 * stride), 2, stride)
        left = rotated[:, :, :, 0, :]
        right = rotated[:, :, :, 1, :]
        rotated = np.stack((left + right, left - right), axis=3).reshape(
            rows, blocks, width
        )
        stride *= 2
    return (rotated * np.float32(1.0 / np.sqrt(width))).reshape(
        rows, values.shape[-1]
    )


@pytest.mark.parametrize(("rows", "width"), ((1, 128), (7, 128), (64, 256), (33, 64)))
def test_mlx_llvq_rotate_matches_the_host_butterfly(rows, width):
    columns = 4096
    generator = torch.Generator().manual_seed(rows * 97 + width)
    source = (
        torch.randn(rows, columns, generator=generator, dtype=torch.float32) * 0.2
    )
    signs = torch.ones(columns, dtype=torch.float32)
    signs[::3] = -1.0
    blocks = columns // width

    actual = np.asarray(
        llvq_rotate_mlx(
            mx.array(source.numpy()),
            mx.array(signs.numpy()),
            width=width,
            blocks=blocks,
        )
    )
    expected = _host_rotate(source.numpy(), signs.numpy(), width=width, blocks=blocks)

    # ``metal::rsqrt`` is not correctly rounded, so the scale can sit a few ULP
    # away from the host value; a changed butterfly order moves it much further.
    np.testing.assert_allclose(
        actual, expected, rtol=4.0 * np.finfo(np.float32).eps, atol=1e-30
    )
