# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX / Metal NF28 (FP32) and NF57 (FP64) decode and inference tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

requires_metal = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="MLX Metal backend is unavailable",
)


def _bits(t: torch.Tensor) -> np.ndarray:
    dtype = np.uint32 if t.dtype == torch.float32 else np.uint64
    return t.detach().cpu().numpy().view(dtype)


@requires_metal
def test_nf28_mlx_decode_is_bit_exact():
    from gptqmodel_nfx.mlx import MlxNF28Linear

    torch.manual_seed(0)
    weight = torch.randn(16, 64, dtype=torch.float32)
    layer = MlxNF28Linear.from_torch(weight)
    decoded = np.array(layer.decode())
    assert np.array_equal(decoded.view(np.uint32), _bits(weight))


@requires_metal
def test_nf28_mlx_linear_is_fp32_accurate():
    from gptqmodel_nfx.mlx import MlxNF28Linear

    torch.manual_seed(1)
    weight = torch.randn(32, 64, dtype=torch.float32)
    bias = torch.randn(32, dtype=torch.float32)
    x = torch.randn(4, 64, dtype=torch.float32)
    layer = MlxNF28Linear.from_torch(weight, bias)
    y = np.array(layer(mx.array(x.numpy())))
    ref = (x @ weight.T + bias).numpy()
    # fp32 FMA in a different reduction order, not TF32.
    assert np.allclose(y, ref, rtol=1e-5, atol=1e-5)


@requires_metal
def test_nf28_mlx_handles_escapes():
    from gptqmodel_nfx.mlx import MlxNF28Linear

    weight = torch.ones(2, 16, dtype=torch.float32)
    weight[0, 0] = 2.0**-100
    weight[0, 1] = 2.0**100
    layer = MlxNF28Linear.from_torch(weight)
    assert np.array_equal(np.array(layer.decode()).view(np.uint32), _bits(weight))


@requires_metal
def test_nf28_mlx_gemv_option_matches_default():
    from gptqmodel_nfx.mlx import MlxNF28Linear

    torch.manual_seed(7)
    weight = torch.randn(16, 64, dtype=torch.float32)
    bias = torch.randn(16, dtype=torch.float32)
    x = torch.randn(2, 64, dtype=torch.float32)
    layer = MlxNF28Linear.from_torch(weight, bias)
    default = np.array(layer(mx.array(x.numpy())))
    gemv = np.array(layer(mx.array(x.numpy()), gemv=True))
    # Both consume bit-exact weights; only the reduction order differs.
    assert np.allclose(gemv, default, rtol=1e-5, atol=1e-5)


@requires_metal
def test_nf57_mlx_decode_is_bit_exact():
    from gptqmodel_nfx.mlx import MlxNF57Linear

    torch.manual_seed(2)
    weight = torch.randn(16, 64, dtype=torch.float64)
    layer = MlxNF57Linear.from_torch(weight)
    decoded = np.array(layer.decode())
    assert np.array_equal(decoded.view(np.uint64), _bits(weight))


@requires_metal
def test_nf57_mlx_emulated_linear_matches_fp64():
    from gptqmodel_nfx.mlx import MlxNF57Linear

    torch.manual_seed(3)
    weight = torch.randn(32, 64, dtype=torch.float64)
    bias = torch.randn(32, dtype=torch.float64)
    x = torch.randn(4, 64, dtype=torch.float64)
    layer = MlxNF57Linear.from_torch(weight, bias)
    y = np.array(layer(mx.array(x.numpy(), dtype=mx.float64)))
    ref = (x @ weight.T + bias).numpy()
    # Emulated fp64 on Metal: three fp32 limbs + double-double accumulation.
    assert np.allclose(y, ref, rtol=1e-11, atol=1e-12)


@requires_metal
def test_nf57_mlx_cpu_fp64_path_matches_torch():
    from gptqmodel_nfx.mlx import MlxNF57Linear

    torch.manual_seed(4)
    weight = torch.randn(16, 32, dtype=torch.float64)
    bias = torch.randn(16, dtype=torch.float64)
    x = torch.randn(3, 32, dtype=torch.float64)
    layer = MlxNF57Linear.from_torch(weight, bias)
    y = np.array(layer(mx.array(x.numpy(), dtype=mx.float64), emulate=False))
    ref = (x @ weight.T + bias).numpy()
    assert np.allclose(y, ref, rtol=1e-14, atol=1e-14)


@requires_metal
def test_nf57_mlx_three_limb_mode_is_accurate():
    from gptqmodel_nfx.mlx import MlxNF57Linear

    torch.manual_seed(8)
    weight = torch.randn(16, 32, dtype=torch.float64)
    bias = torch.randn(16, dtype=torch.float64)
    x = torch.randn(3, 32, dtype=torch.float64)
    layer = MlxNF57Linear.from_torch(weight, bias)
    y = np.array(layer(mx.array(x.numpy(), dtype=mx.float64), backend="gpu", limbs=3))
    ref = (x @ weight.T + bias).numpy()
    assert np.allclose(y, ref, rtol=1e-11, atol=1e-12)


@requires_metal
def test_nf57_mlx_handles_escapes():
    from gptqmodel_nfx.mlx import MlxNF57Linear

    weight = torch.zeros(2, 16, dtype=torch.float64) + 1.0
    weight[0, 0] = torch.finfo(torch.float64).tiny
    weight[0, 1] = torch.finfo(torch.float64).max
    layer = MlxNF57Linear.from_torch(weight)
    assert np.array_equal(np.array(layer.decode()).view(np.uint64), _bits(weight))


@requires_metal
@pytest.mark.parametrize("mode", ["fp32", "gemv", "cpu", "gpu", "three", "fast"])
def test_mlx_panel_projection_preserves_full_k_and_escape_indices(monkeypatch, mode):
    from gptqmodel_nfx import mlx as backend

    fp32 = mode in ("fp32", "gemv")
    cls = backend.MlxNF28Linear if fp32 else backend.MlxNF57Linear
    dtype = torch.float32 if fp32 else torch.float64
    rng = torch.Generator().manual_seed(31)
    weight = torch.randn(7, 64, dtype=dtype, generator=rng)
    # Force escaped groups in multiple panels and a final partial panel.
    weight[::2, 0] = 2.0**-40
    bias = torch.randn(7, dtype=dtype, generator=rng)
    m = 19 if mode in ("gpu", "three", "fast") else 3
    x = torch.randn(m, 64, dtype=dtype, generator=rng)
    with mx.stream(mx.cpu):
        a = mx.array(x.numpy(), dtype=mx.float32 if fp32 else mx.float64)
    layer = cls.from_torch(weight, bias)
    options = {
        "fp32": {}, "gemv": {"gemv": True}, "cpu": {"backend": "cpu"}, "gpu": {"backend": "gpu"},
        "three": {"backend": "gpu", "limbs": 3}, "fast": {"fast": True},
    }[mode]
    reference = np.array(layer(a, **options))
    monkeypatch.setattr(backend, "_PANEL_BYTES", 512)
    result = np.array(layer(a, **options))
    tolerance = 2e-5 if fp32 or mode == "fast" else 1e-11
    np.testing.assert_allclose(result, reference, rtol=tolerance, atol=tolerance)
