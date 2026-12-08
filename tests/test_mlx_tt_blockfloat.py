# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent block-float decode and inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mlx import TTBlockfloatMlxQuantLinear
from gptqmodel.nn_modules.qlinear.mlx_tt_blockfloat import (
    MlxTTBlockfloatEmbedding,
    MlxTTBlockfloatLinear,
)
from gptqmodel.nn_modules.qlinear.tt_blockfloat import (
    TTBlockfloatEmbedding,
    TTBlockfloatLinear,
)
from gptqmodel.quantization import mlx_tt_blockfloat as mlx_bf
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear
from gptqmodel.utils.tt_blockfloat_quant import (
    decompose_blockfloat,
    quantize_blockfloat,
)


def _grid_weight(out_features, in_features, bits, block_axis, seed=0):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, generator=generator) * 0.02
    stored = weight.T.contiguous() if block_axis == "out" else weight
    grid = quantize_blockfloat(stored, bits)[0]
    return weight, grid


def _linear(bits=4, in_features=128, out_features=64, block_axis="in", seed=0):
    module = TTBlockfloatLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        backend=BACKEND.TT_BLOCKFLOAT,
        block_axis=block_axis,
    )
    weight, grid = _grid_weight(out_features, in_features, bits, block_axis, seed)
    module.load_codes_from(grid.T if block_axis == "out" else grid)
    generator = torch.Generator().manual_seed(seed + 1)
    module.bias.copy_(torch.randn(out_features, generator=generator))
    return module


def _mlx_linear(module):
    payload = TTBlockfloatMlxQuantLinear.native_payload(module)
    return MlxTTBlockfloatLinear(
        payload["in_features"],
        payload["out_features"],
        payload["codes"],
        payload["exponents"],
        payload["code_shape"],
        bits=payload["bits"],
        block=payload["block"],
        block_axis=payload["block_axis"],
        bias=payload["bias"],
    )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("block_axis", ["in", "out"])
def test_mlx_blockfloat_decode_is_exact(bits, block_axis):
    module = _linear(bits=bits, block_axis=block_axis)
    expected = module.dequantize(dtype=torch.float32).numpy()
    actual = _mlx_linear(module)._weight()
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("block_axis", ["in", "out"])
@pytest.mark.parametrize("rows", [1, 5, 16, 17, 48, 64])
def test_mlx_blockfloat_forward_matches_torch(bits, block_axis, rows):
    module = _linear(bits=bits, block_axis=block_axis)
    x = torch.randn(rows, module.in_features)
    expected = module(x).detach().numpy()
    actual = _mlx_linear(module)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=1e-3)


@pytest.mark.parametrize("bits", [4, 8])
def test_mlx_blockfloat_gemv_handles_ragged_output_width(bits):
    module = _linear(bits=bits, out_features=70)
    x = torch.randn(3, module.in_features)
    # The fused GEMV has no bias epilogue; the module adds it separately.
    expected = (
        x.to(torch.float32) @ module.dequantize(dtype=torch.float32).T
    ).numpy()
    payload = TTBlockfloatMlxQuantLinear.native_payload(module)
    actual = mlx_bf.blockfloat_gemv_mlx(
        mx.array(x.numpy()).astype(mx.float32),
        mx.array(payload["codes"]).astype(mx.uint8),
        mx.array(payload["exponents"]).astype(mx.int8),
        bits=bits,
        in_features=module.in_features,
        out_features=module.out_features,
    )
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=1e-3)


def _embedding(bits=4, num_embeddings=112, embedding_dim=128, block_axis="in", seed=0):
    table = TTBlockfloatEmbedding(
        num_embeddings, embedding_dim, bits=bits, block_axis=block_axis,
        dtype=torch.float32,
    )
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(num_embeddings, embedding_dim, generator=generator) * 0.02
    stored = weight.T.contiguous() if block_axis == "out" else weight
    codes, exponents = decompose_blockfloat(quantize_blockfloat(stored, bits)[0], bits=bits)
    table.set_quantized_state(codes, exponents)
    return table


def _mlx_embedding(table):
    payload = TTBlockfloatMlxQuantLinear.embedding_payload(table)
    return MlxTTBlockfloatEmbedding(
        payload["num_embeddings"],
        payload["embedding_dim"],
        payload["codes"],
        payload["exponents"],
        payload["code_shape"],
        bits=payload["bits"],
        block=payload["block"],
        block_axis=payload["block_axis"],
        dtype=mx.float32,
    )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "block_axis,num_embeddings", [("in", 100), ("out", 112)]
)
def test_mlx_blockfloat_embedding_gather_matches_torch(bits, block_axis, num_embeddings):
    table = _embedding(bits=bits, num_embeddings=num_embeddings, block_axis=block_axis)
    ids = torch.tensor([[0, 5, num_embeddings - 1], [7, 7, 3]])
    expected = table(ids).numpy()
    actual = _mlx_embedding(table)(mx.array(ids.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "bits,block_axis,num_embeddings", [(4, "in", 100), (8, "out", 112)]
)
def test_mlx_blockfloat_tied_head_as_linear(bits, block_axis, num_embeddings):
    table = _embedding(bits=bits, num_embeddings=num_embeddings, block_axis=block_axis)
    x = torch.randn(4, table.embedding_dim)
    expected = torch.nn.functional.linear(
        x, table.dequantize(dtype=torch.float32)
    ).numpy()
    actual = _mlx_embedding(table).as_linear(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=1e-3)


@pytest.mark.parametrize(
    "bits,block_axis,in_features,out_features",
    [(4, "in", 128, 64), (8, "in", 128, 70), (4, "out", 128, 80), (8, "out", 128, 96)],
)
def test_mlx_blockfloat_payload_roundtrip(bits, block_axis, in_features, out_features):
    module = _linear(
        bits=bits, block_axis=block_axis,
        in_features=in_features, out_features=out_features,
    )
    payload = TTBlockfloatMlxQuantLinear.native_payload(module)
    assert payload["code_shape"] == tuple(int(v) for v in module.code_shape)
    assert payload["codes"].dtype == np.uint8
    assert payload["exponents"].dtype == np.int8


@pytest.mark.parametrize(
    "bits,block_axis,in_features,out_features",
    [(4, "in", 128, 64), (8, "out", 128, 80)],
)
def test_mlx_blockfloat_source_compatibility(bits, block_axis, in_features, out_features):
    module = _linear(
        bits=bits, block_axis=block_axis,
        in_features=in_features, out_features=out_features,
    )
    assert TTBlockfloatMlxQuantLinear.source_compatible(module)
    module.block = 32
    assert not TTBlockfloatMlxQuantLinear.source_compatible(module)


def test_mlx_blockfloat_registry_and_auto_selection():
    for bits in (4, 8):
        selected = select_quant_linear(
            bits=bits, group_size=-1, desc_act=False, sym=True,
            backend=BACKEND.MLX, format=FORMAT.TT_BLOCKFLOAT,
            quant_method=METHOD.TT_BLOCKFLOAT, device=DEVICE.MPS,
            pack_dtype=torch.uint8, dtype=torch.float16,
        )
        assert selected.__name__ == "TTBlockfloatMlxQuantLinear"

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
        METHOD.TT_BLOCKFLOAT, FORMAT.TT_BLOCKFLOAT, None,
    ) == BACKEND.MLX


def test_mlx_blockfloat_loader_builds_custom_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    module = _linear(bits=4, in_features=128, out_features=64)

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.linear = nn.Linear(128, 64, bias=True)

        def __call__(self, x):
            return self.linear(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.linear = module
    model, config = mlx_utils._packed_mlx_weights(holder, {}, "lm_head")
    assert isinstance(model.linear, MlxTTBlockfloatLinear)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, 128)
    expected = module(x).detach().numpy()
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=1e-3)


def test_mlx_blockfloat_loader_builds_embedding(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    table = _embedding(bits=8, num_embeddings=112, embedding_dim=128)

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.embed_tokens = nn.Embedding(112, 128)

        def __call__(self, x):
            return self.embed_tokens.as_linear(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.embed_tokens = table
    model, config = mlx_utils._packed_mlx_weights(
        holder, {"tie_word_embeddings": True}, "lm_head"
    )
    assert isinstance(model.embed_tokens, MlxTTBlockfloatEmbedding)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(4, 128)
    expected = torch.nn.functional.linear(
        x.to(torch.float32), table.dequantize(dtype=torch.float32)
    ).numpy()
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=1e-3)
