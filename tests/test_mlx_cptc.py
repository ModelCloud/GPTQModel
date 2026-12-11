# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPTC packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.mlx import CPTCMlxQuantLinear
from gptqmodel.nn_modules.qlinear.mlx_cptc import MlxCPTCLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.cptc import CPTC_CODEBOOK_BF16, CPTC_CODEBOOK_E2M5, CPTC_CODEBOOK_INSTREAM, CPTCSpec
from gptqmodel.quantization.cptc_hessian import HessianSketch
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(in_features, out_features, *, bits=4, block_size=128, bias=True, seed=3, codebook=CPTC_CODEBOOK_E2M5):
    torch.manual_seed(seed)
    linear = CPTCLinear(
        bits, in_features, out_features, bias=bias, backend=BACKEND.CPTC,
        trellis_depth=16, table_q=6, block_size=block_size, codebook_format=codebook,
    )
    spec = CPTCSpec(bits=bits, trellis_depth=16, table_q=6, block_size=block_size)
    linear.cptc_packed.copy_(
        torch.randint(0, 256, linear.cptc_packed.shape, dtype=torch.uint8)
    )
    if codebook == CPTC_CODEBOOK_BF16:
        table = (torch.randn(64) / 8).bfloat16().view(torch.int16)
    else:
        table = torch.randint(0, 127, (64,), dtype=torch.uint8)
        if codebook == CPTC_CODEBOOK_INSTREAM:
            linear.cptc_scale_anchor_bits.view(torch.float32).fill_(0.25)
        else:
            linear.cptc_scale_bits.view(torch.float32).copy_(
                torch.rand(linear.cptc_scale_bits.shape) * 0.5 + 0.1
            )
    table[-1] = 0
    linear.cptc_table.copy_(table)
    linear.cptc_coeffs.copy_(torch.tensor(spec.coefficients(), dtype=torch.int32))
    if bias:
        linear.bias.copy_(torch.randn(out_features))
    return linear


@pytest.mark.parametrize("rows", (4, 17))
@pytest.mark.parametrize("codebook", (CPTC_CODEBOOK_BF16, CPTC_CODEBOOK_INSTREAM))
def test_mlx_cptc_compact_codebook_forward(rows, codebook):
    linear = _linear(145, 32, codebook=codebook)
    payload = CPTCMlxQuantLinear.native_payload(linear)
    if codebook == CPTC_CODEBOOK_INSTREAM:
        assert payload["scales"].shape == ()
    else:
        assert payload["scales"] is None
    x = torch.randn(rows, linear.in_features)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), linear(x).detach().numpy(), rtol=2e-5, atol=5e-5)


def _mlx_linear(linear):
    payload = CPTCMlxQuantLinear.native_payload(linear)
    return MlxCPTCLinear(
        payload["in_features"],
        payload["out_features"],
        payload["packed"],
        payload["table"],
        payload["coefficients"],
        payload["scales"],
        bits=payload["bits"],
        trellis_depth=payload["trellis_depth"],
        table_q=payload["table_q"],
        block_size=payload["block_size"],
        bias=payload["bias"],
        yaqa=payload["yaqa"],
        input_signs=payload["input_signs"],
        output_signs=payload["output_signs"],
        tile_rows=payload["tile_rows"],
        tile_columns=payload["tile_columns"],
    )


@pytest.mark.parametrize("in_features,out_features,bits,block_size", [
    (128, 5, 4, 128),
    (256, 7, 3, 128),
    (300, 6, 4, 128),
    (256, 8, 2, 256),
])
def test_mlx_cptc_forward_matches_torch(
    in_features, out_features, bits, block_size,
):
    linear = _linear(
        in_features, out_features, bits=bits, block_size=block_size,
    )
    x = torch.randn(4, in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-5,
    )


def test_mlx_cptc_prefill_path_matches_torch():
    linear = _linear(512, 33, bits=4, block_size=128, bias=False)
    x = torch.randn(17, 512)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=1e-1,
    )


def test_mlx_cptc_wide_gemv_matches_torch():
    # A layer twice as wide as it is deep keeps the fused GEMV in play.
    linear = _linear(256, 512, bits=4, block_size=128, bias=False)
    x = torch.randn(8, 256)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-4,
    )


def test_mlx_cptc_square_layer_skips_gemv(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_cptc

    linear = _linear(256, 256, bits=4, block_size=128, bias=False)
    module = _mlx_linear(linear)
    calls = []
    gemv = mlx_cptc.cptc_gemv_mlx

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return gemv(*args, **kwargs)

    monkeypatch.setattr(mlx_cptc, "cptc_gemv_mlx", counted)
    mx.eval(module(mx.array(torch.randn(32, 256).numpy())))
    assert calls == []


def test_mlx_cptc_prefill_matches_torch():
    linear = _linear(512, 33, bits=4, block_size=128, bias=False)
    x = torch.randn(128, 512)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=1e-1,
    )


def test_mlx_cptc_dense_prefill_path_matches_torch(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_cptc

    linear = _linear(512, 33, bits=4, block_size=128, bias=False)
    x = torch.randn(17, 512)
    expected = linear(x)
    monkeypatch.setattr(mlx_cptc, "gemv_applies", lambda *a, **k: False)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=1e-1,
    )


@pytest.mark.parametrize("codebook", (CPTC_CODEBOOK_E2M5, CPTC_CODEBOOK_INSTREAM))
def test_mlx_cptc_full_and_tiled_prefill_match(monkeypatch, codebook):
    from gptqmodel.nn_modules.qlinear import mlx_cptc

    linear = _linear(512, 33, bits=4, block_size=128, bias=False, codebook=codebook)
    if codebook == CPTC_CODEBOOK_INSTREAM:
        linear.cptc_scale_anchor_bits.view(torch.float32).fill_(0.0025)
    module = _mlx_linear(linear)
    source = torch.randn(96, 512)
    x = mx.array(source.numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_cptc, "_FULL_DECODE_VALUES", 0)
    if codebook == CPTC_CODEBOOK_INSTREAM:
        monkeypatch.setattr(mlx_cptc, "_PREFILL_ROWS", 16)
    tiled = np.array(module(x))
    if codebook == CPTC_CODEBOOK_INSTREAM:
        expected = linear(source).detach().numpy()
        np.testing.assert_allclose(full, expected, rtol=2e-5, atol=5e-5)
        np.testing.assert_allclose(tiled, expected, rtol=2e-5, atol=5e-5)
    else:
        np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-6)


def test_mlx_cptc_wide_tiled_prefill_matches_full(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_cptc

    # 4160 outputs span two 2048-row tiles plus a remainder tile.
    linear = _linear(128, 4160, bits=4, block_size=128, bias=False)
    module = _mlx_linear(linear)
    x = mx.array(torch.randn(64, 128).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_cptc, "_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))

    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-5)


def test_mlx_cptc_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=4, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.CPTC, quant_method=METHOD.CPTC,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "CPTCMlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=4, group_size=-1, desc_act=False, sym=True,
        pack_dtype=torch.int32, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.CPTC, FORMAT.CPTC, None,
    ) == BACKEND.MLX


def _yaqa_linear(in_features=64, out_features=32, *, bits=4, block_size=128, seed=0):
    torch.manual_seed(seed)
    source = torch.nn.Linear(in_features, out_features, bias=True, dtype=torch.float32)
    sketch = HessianSketch.empty(in_features, out_features, "cpu")
    generator = torch.Generator().manual_seed(seed + 1)
    sketch.add(
        torch.randn((2, 23, in_features), generator=generator),
        torch.randn((2, 23, out_features), generator=generator),
    )
    linear = CPTCLinear(
        bits, in_features, out_features, bias=True, backend=BACKEND.CPTC,
        block_size=block_size, yaqa=True,
    )
    linear.pack_original(source, sketch=sketch, device=torch.device("cpu"))
    linear.post_init()
    return linear


@pytest.mark.parametrize("bits,block_size", [(3, 128), (4, 128), (4, 256)])
def test_mlx_cptc_yaqa_weight_matches_torch(bits, block_size):
    linear = _yaqa_linear(bits=bits, block_size=block_size)
    expected = linear.dequantize_weight(dtype=torch.float32).numpy()
    actual = _mlx_linear(linear)._weight()
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected)


@pytest.mark.parametrize("bits,block_size", [(3, 128), (4, 128), (4, 256)])
@pytest.mark.parametrize("rows", [1, 4, 17])
def test_mlx_cptc_yaqa_forward_matches_torch(bits, block_size, rows):
    linear = _yaqa_linear(bits=bits, block_size=block_size)
    x = torch.randn(rows, linear.in_features)
    expected = linear(x).detach().numpy()
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=0, atol=3e-3)


def test_mlx_cptc_yaqa_source_compatibility_and_payload():
    linear = _yaqa_linear()
    assert CPTCMlxQuantLinear.source_compatible(linear)
    payload = CPTCMlxQuantLinear.native_payload(linear)
    assert payload["yaqa"] is True
    assert payload["input_signs"].shape == (linear.in_features,)
    assert payload["output_signs"].shape == (linear.out_features,)
    assert payload["tile_rows"] == linear.tile_rows


def test_mlx_cptc_yaqa_loader_builds_custom_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    linear = _yaqa_linear()

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.linear = nn.Linear(linear.in_features, linear.out_features, bias=True)

        def __call__(self, x):
            return self.linear(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.linear = linear
    model, config = mlx_utils._packed_mlx_weights(holder, {}, "lm_head")
    assert isinstance(model.linear, MlxCPTCLinear)
    assert model.linear.yaqa
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, linear.in_features)
    expected = linear(x).detach().numpy()
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=0, atol=3e-3)
