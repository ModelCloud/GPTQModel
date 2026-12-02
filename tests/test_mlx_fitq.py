# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# FITQ reference: Morrowmake, CC BY 4.0, https://github.com/Morrowmake/fitq
"""Packed FITQ MLX decode checked against the portable Torch module."""

import numpy as np
import pytest
import torch

from tests import accelerator_gates


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

_METAL_SKIP_REASON = accelerator_gates.mlx_metal_skip_reason()
requires_metal = pytest.mark.skipif(
    _METAL_SKIP_REASON is not None,
    reason=_METAL_SKIP_REASON or "MLX Metal backend is unavailable",
)


def _result(name, n, k, seed=0):
    from gptqmodel.quantization import fitq_codec as codec
    from gptqmodel.quantization.fitq import FITQQuantResult, fitq_rotation_blocks, fitq_signs

    code = codec.get_code(name)
    generator = torch.Generator().manual_seed(seed)
    rot_in, rot_out = fitq_rotation_blocks(n, k)
    return FITQQuantResult(
        code=name,
        unit=code.default_unit,
        streams=torch.randint(
            -2**31, 2**31 - 1, ((n // 16) * (k // 16), code.W),
            generator=generator, dtype=torch.int64,
        ).to(torch.int32),
        s_row=(torch.rand(n, generator=generator) * 0.05 + 0.01).to(torch.float16),
        sign_in=codec.pack_signs(fitq_signs(k, seed, "in")),
        sign_out=codec.pack_signs(fitq_signs(n, seed, "out")),
        rot_in=rot_in,
        rot_out=rot_out,
    )


def _source(name="t3", n=64, k=128, seed=0):
    from gptqmodel.nn_modules.qlinear.fitq import FITQLinear

    result = _result(name, n, k, seed)
    linear = torch.nn.Linear(k, n, bias=True)
    source = FITQLinear(bits=codec_bits(name), in_features=k, out_features=n, bias=True)
    source.pack(linear, fitq_result=result)
    return source, result, linear


def codec_bits(name):
    from gptqmodel.quantization import fitq_codec as codec

    return codec.get_code(name).bits


def _transfer(monkeypatch, source):
    from gptqmodel.utils import mlx as mlx_utils

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.proj = nn.Linear(source.in_features, source.out_features, bias=True)

        def __call__(self, x):
            return self.proj(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.proj = source
    return mlx_utils._packed_mlx_weights(holder, {}, "lm_head")


@requires_metal
def test_fitq_holder_validates_shape_and_bits():
    from gptqmodel.models._const import DEVICE
    from gptqmodel.nn_modules.qlinear.mlx import FITQMlxQuantLinear

    params = {
        "group_size": -1, "desc_act": False, "sym": True,
        "in_features": 128, "out_features": 32, "pack_dtype": torch.int32,
        "dtype": torch.float16, "device": DEVICE.MPS,
    }
    for bits in (2, 2.5, 3, 3.5, 4, 5, 6):
        assert FITQMlxQuantLinear.validate(bits=bits, **params)[0]
    assert not FITQMlxQuantLinear.validate(bits=8, **params)[0]
    assert not FITQMlxQuantLinear.validate(
        bits=3, **{**params, "in_features": 100},
    )[0]


def test_fitq_mlx_selects_fractional_code_rates():
    from gptqmodel.models._const import DEVICE
    from gptqmodel.quantization import FORMAT, METHOD
    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.importer import select_quant_linear

    for bits in (2.5, 3.5):
        assert select_quant_linear(
            bits=bits, group_size=-1, desc_act=False, sym=True,
            device=DEVICE.MPS, backend=BACKEND.MLX, format=FORMAT.FITQ,
            quant_method=METHOD.FITQ, pack_dtype=torch.int32,
        ).__name__ == "FITQMlxQuantLinear"


@pytest.mark.parametrize("name", ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"))
@pytest.mark.parametrize("shape", ((16, 16), (48, 80), (64, 128)))
@pytest.mark.parametrize("rows", (1, 2, 5, 8, 9, 33))
@requires_metal
def test_fitq_mlx_forward_matches_torch(monkeypatch, name, shape, rows):
    n, k = shape
    source, _, _ = _source(name, n, k)
    model, config = _transfer(monkeypatch, source)
    assert type(model.proj).__name__ == "MlxFITQLinear"
    assert config["_gptqmodel_custom_mlx_runtime"]

    rng = np.random.default_rng(17)
    x = rng.normal(0, 0.2, (rows, source.in_features)).astype(np.float32)
    expected = source(torch.from_numpy(x)).detach().numpy()
    actual = model(mx.array(x))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected, rtol=5e-3, atol=5e-4,
    )


@pytest.mark.parametrize("dtype", (mx.float16, mx.bfloat16))
@requires_metal
def test_fitq_mlx_preserves_activation_dtype(monkeypatch, dtype):
    source, _, _ = _source()
    model, _ = _transfer(monkeypatch, source)
    rng = np.random.default_rng(19)
    x = mx.array(rng.normal(0, 0.2, (2, 3, source.in_features)).astype(np.float32)).astype(dtype)
    output = model(x)
    mx.eval(output)
    assert output.dtype == dtype
    assert output.shape == (2, 3, source.out_features)


@requires_metal
def test_fitq_mlx_rejects_a_foreign_packed_layout(monkeypatch):
    from gptqmodel.nn_modules.qlinear.mlx import FITQMlxQuantLinear

    source, _, _ = _source()
    assert FITQMlxQuantLinear.source_compatible(source)
    source.fitq_sign_in = torch.zeros((2,), dtype=torch.int32)
    assert not FITQMlxQuantLinear.source_compatible(source)
    with pytest.raises(ValueError):
        FITQMlxQuantLinear.native_payload(source)


@requires_metal
def test_fitq_mlx_converts_a_llama_layer_end_to_end(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel import FITQConfig
    from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
    from gptqmodel.utils.mlx import _convert_gptq_to_mlx_weights

    torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config)
    source = FITQLinear(bits=3, in_features=64, out_features=64, bias=True)
    source.pack(
        torch.nn.Linear(64, 64, bias=True),
        fitq_result=_result("t3", 64, 64),
    )
    model.model.layers[0].self_attn.q_proj = source
    config.save_pretrained(tmp_path)

    mlx_model, mlx_config = _convert_gptq_to_mlx_weights(
        tmp_path, model, FITQConfig(bits=3).to_dict(), "lm_head",
    )
    assert mlx_config["_gptqmodel_custom_mlx_runtime"]
    output = mlx_model(mx.array([[1, 2, 3]]))
    mx.eval(output)
    assert output.shape == (1, 3, config.vocab_size)


def test_fitq_mlx_gemv_split_target_is_device_aware(monkeypatch):
    import gptqmodel.nn_modules.qlinear.mlx_fitq as mlx_fitq

    # N=4096 -> 64 tile blocks; M5 Ultra targets 160 threadgroups (4 splits),
    # while M6 keeps its 64-threadgroup target (1 split).
    monkeypatch.setattr(mlx_fitq, "_is_m5_ultra", lambda: True)
    assert mlx_fitq._gemv_splits(256, 256) == 4
    monkeypatch.setattr(mlx_fitq, "_is_m5_ultra", lambda: False)
    assert mlx_fitq._gemv_splits(256, 256) == 1


@requires_metal
def test_fitq_mlx_m5_ultra_split_plan_matches_torch(monkeypatch):
    import gptqmodel.nn_modules.qlinear.mlx_fitq as mlx_fitq

    monkeypatch.setattr(mlx_fitq, "_is_m5_ultra", lambda: True)
    source, _, _ = _source("t3", 64, 128)
    model, _ = _transfer(monkeypatch, source)
    rng = np.random.default_rng(23)
    x = rng.normal(0, 0.2, (8, source.in_features)).astype(np.float32)
    expected = source(torch.from_numpy(x)).detach().numpy()
    actual = model(mx.array(x))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=5e-3, atol=5e-4)
