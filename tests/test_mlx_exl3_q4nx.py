# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Q4NX and R4NX EXL3 trellis decode on MLX Metal."""

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from gptqmodel.nn_modules.qlinear.mlx_exl3 import MlxEXL3Linear
from gptqmodel.quantization.mlx_exl3_q4nx import (
    decode_inner_weight,
    decode_q4nx_states,
    decode_r4nx_states,
)


_CASES = (
    ("q4nx", 40, 2.5),
    ("q4nx", 48, 3.0),
    ("q4nx", 56, 3.5),
    ("r4nx", 40, 2.5),
    ("r4nx", 48, 3.0),
    ("r4nx", 56, 3.5),
    ("r4nx", 64, 4.0),
)


def _linear(codebook, words, in_features=256, out_features=128, *, seed=0):
    torch.manual_seed(seed)
    trellis = torch.randint(
        -(2**15), 2**15 - 1,
        (in_features // 16, out_features // 16, words), dtype=torch.int16,
    )
    tensors = {
        "trellis": trellis,
        "suh": torch.randn(in_features).half(),
        "svh": torch.randn(out_features).half(),
        "su": None,
        "sv": None,
        "bias": torch.randn(out_features).half(),
        "mcg": None,
        "mul1": None,
        "q4nx": torch.tensor([0], dtype=torch.int32) if codebook == "q4nx" else None,
        "r4nx": torch.tensor([0], dtype=torch.int32) if codebook == "r4nx" else None,
    }
    return ExllamaV3TorchLinear.from_tensors(
        in_features=in_features, out_features=out_features, name="x", tensors=tensors,
    )


def _mlx_linear(linear, codebook, words, bits):
    module = MlxEXL3Linear(
        linear.in_features, linear.out_features, bits, codebook, bias=True,
    )
    module.trellis = mx.array(linear.trellis.numpy())
    module.suh = mx.array(linear.suh.numpy())
    module.svh = mx.array(linear.svh.numpy())
    module.bias = mx.array(linear.bias.numpy())
    return module


@pytest.mark.parametrize("codebook,words,bits", _CASES)
def test_mlx_q4nx_inner_weight_matches_torch(codebook, words, bits):
    linear = _linear(codebook, words)
    expected = linear.get_inner_weight_tensor(torch.float32).numpy()
    actual = decode_inner_weight(
        mx.array(linear.trellis.numpy()), words // 4, codebook=codebook,
    )
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected)


@pytest.mark.parametrize("codebook", ["q4nx", "r4nx"])
def test_mlx_q4nx_state_lut_is_bit_exact(codebook):
    """Pin the byte lookup against the Torch decoder on arbitrary states."""

    from gptqmodel.exllamav3.q4nx import decode_q4nx_states as torch_q4nx
    from gptqmodel.exllamav3.r4nx import decode_r4nx_states as torch_r4nx

    rng = np.random.default_rng(11)
    raw = rng.integers(0, 1 << 22, (64, 4)).astype(np.uint32)
    states = mx.array(raw)
    if codebook == "q4nx":
        expected = torch_q4nx(torch.from_numpy(raw.astype(np.int64)))
        actual = decode_q4nx_states(states)
    else:
        expected = torch_r4nx(torch.from_numpy(raw.astype(np.int64)))
        actual = decode_r4nx_states(states)
    mx.eval(actual)
    np.testing.assert_array_equal(
        np.array(actual).reshape(expected.shape), expected.numpy(),
    )


@pytest.mark.parametrize("codebook,words,bits", _CASES)
@pytest.mark.parametrize("rows", [1, 5])
def test_mlx_q4nx_forward_matches_torch(codebook, words, bits, rows):
    linear = _linear(codebook, words)
    x = torch.randn(rows, linear.in_features)
    with torch.no_grad():
        expected = linear(x).float().numpy()
    actual = _mlx_linear(linear, codebook, words, bits)(mx.array(x.numpy()))
    mx.eval(actual)
    tolerance = 1e-4 if rows == 1 else 2e-1
    np.testing.assert_allclose(
        np.array(actual), expected, rtol=0, atol=tolerance,
    )


@pytest.mark.parametrize("codebook,words,bits", _CASES)
@pytest.mark.parametrize("rows", [48, 128])
def test_mlx_q4nx_prefill_matches_torch(codebook, words, bits, rows):
    linear = _linear(codebook, words)
    x = torch.randn(rows, linear.in_features)
    with torch.no_grad():
        expected = linear(x).float().numpy()
    actual = _mlx_linear(linear, codebook, words, bits)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected, rtol=0, atol=2e-1,
    )


def test_mlx_q4nx_full_and_tiled_prefill_match(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_exl3

    linear = _linear("q4nx", 40, in_features=256, out_features=640)
    x = torch.randn(96, linear.in_features)
    module = _mlx_linear(linear, "q4nx", 40, 2.5)
    full = np.array(module(mx.array(x.numpy())))
    monkeypatch.setattr(mlx_exl3, "_Q4NX_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(mx.array(x.numpy())))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-6)


def test_mlx_q4nx_gemv_covers_short_prefill(monkeypatch):
    from gptqmodel.quantization import mlx_exl3_q4nx

    linear = _linear("q4nx", 40, in_features=256, out_features=640)
    module = _mlx_linear(linear, "q4nx", 40, 2.5)
    calls = []
    gemv = mlx_exl3_q4nx.q4nx_gemv_mlx

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return gemv(*args, **kwargs)

    monkeypatch.setattr(mlx_exl3_q4nx, "q4nx_gemv_mlx", counted)
    for rows in (32, 48):
        calls.clear()
        mx.eval(module(mx.array(torch.randn(rows, 256).numpy())))
        assert calls == ([32] if rows == 32 else [])


def test_mlx_q4nx_gemv_prefill_matches_full_decode(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_exl3

    linear = _linear("r4nx", 64, in_features=256, out_features=640)
    x = torch.randn(32, linear.in_features)
    module = _mlx_linear(linear, "r4nx", 64, 4.0)
    fused = np.array(module(mx.array(x.numpy())))
    monkeypatch.setattr(mlx_exl3._q4nx, "GEMV_MAX_TOKENS", 0)
    decoded = np.array(module(mx.array(x.numpy())))
    reference = np.linalg.norm(decoded)
    rel = np.linalg.norm(fused - decoded) / reference
    assert rel < 2e-3


def test_mlx_q4nx_wide_tiled_prefill_matches_full(monkeypatch):
    from gptqmodel.nn_modules.qlinear import mlx_exl3

    # 8320 outputs span two 4096-column tiles plus a 128-column remainder.
    linear = _linear("q4nx", 40, in_features=256, out_features=8320)
    module = _mlx_linear(linear, "q4nx", 40, 2.5)
    x = mx.array(torch.randn(96, 256).numpy())
    full = np.array(module(x))
    monkeypatch.setattr(mlx_exl3, "_Q4NX_FULL_DECODE_VALUES", 0)
    tiled = np.array(module(x))
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-5)


def test_mlx_q4nx_rejects_unsupported_rate():
    with pytest.raises(ValueError):
        MlxEXL3Linear(256, 128, 4.5, "q4nx")
    with pytest.raises(ValueError):
        MlxEXL3Linear(256, 128, 4.0, "q4nx")
    with pytest.raises(ValueError):
        MlxEXL3Linear(256, 128, 1.5, "r4nx")


def test_mlx_q4nx_padded_output_width():
    module = MlxEXL3Linear(256, 128, 2.5, "q4nx", bias=True)
    assert module.stored_out_features == 128
    assert module.trellis.shape == (16, 8, 40)


def test_mlx_q4nx_padded_forward_matches_torch():
    in_features, out_features = 256, 64
    torch.manual_seed(3)
    trellis = torch.randint(
        -(2**15), 2**15 - 1,
        (in_features // 16, 128 // 16, 40), dtype=torch.int16,
    )
    linear = ExllamaV3TorchLinear.from_tensors(
        in_features=in_features, out_features=out_features, name="x",
        tensors={
            "trellis": trellis,
            "suh": torch.randn(in_features).half(),
            "svh": torch.randn(128).half(),
            "su": None, "sv": None,
            "bias": torch.randn(out_features).half(),
            "mcg": None, "mul1": None,
            "q4nx": torch.tensor([0], dtype=torch.int32), "r4nx": None,
        },
    )
    module = MlxEXL3Linear(in_features, out_features, 2.5, "q4nx", bias=True)
    module.trellis = mx.array(linear.trellis.numpy())
    module.suh = mx.array(linear.suh.numpy())
    module.svh = mx.array(linear.svh.numpy())
    module.bias = mx.array(linear.bias.numpy())

    x = torch.randn(3, in_features)
    with torch.no_grad():
        expected = linear(x).float().numpy()
    actual = module(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=0, atol=2e-1)


def test_mlx_q4nx_loader_builds_custom_linear(monkeypatch):
    from gptqmodel.utils import mlx as mlx_utils

    linear = _linear("q4nx", 40)

    class Args:
        @classmethod
        def from_dict(cls, _config):
            return cls()

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.linear = nn.Linear(256, 128, bias=True)

        def __call__(self, x):
            return self.linear(x)

    monkeypatch.setattr(mlx_utils, "_get_classes", lambda config: (Tiny, Args))
    holder = torch.nn.Module()
    holder.linear = linear
    model, config = mlx_utils._packed_mlx_weights(holder, {}, "lm_head")
    assert isinstance(model.linear, MlxEXL3Linear)
    assert config["_gptqmodel_custom_mlx_runtime"]

    x = torch.randn(2, 256)
    with torch.no_grad():
        expected = linear(x).float().numpy()
    actual = model(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=5e-2)
