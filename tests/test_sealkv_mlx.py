# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV codec and MPS cache integration on MLX/Metal."""

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel import SealKVConfig
from gptqmodel.utils.sealkv import _codec_tables, _encode
from gptqmodel.utils.sealkv_mlx import encode, replay
from gptqmodel.utils.turboquant import _rotate, _unpack_codes, make_kv_quant_cache


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("width", [8, 32, 64])
def test_sealkv_mlx_encode_matches_torch(bits, width):
    torch.manual_seed(100 + bits + width)
    rows = torch.randn(3, 2, 16, width)
    signs, book = _codec_tables(width, 0, "cptc")
    expected = _encode(rows.float(), bits, book)
    actual = encode(mx.array(rows.numpy()), bits, mx.array(book.numpy()))
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected.numpy())


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("width", [8, 32, 64])
def test_sealkv_mlx_replay_matches_torch(bits, width):
    torch.manual_seed(200 + bits + width)
    codes = torch.randint(0, 256, (3, 2, 16, width * bits // 8), dtype=torch.uint8)
    mean = torch.randint(0, 256, (3, 2, 1, width // 2), dtype=torch.uint8)
    scale = torch.rand(3, 2, 16, 1) * 0.1 + 0.01
    step = torch.rand(3, 2, 1, 1) * 0.1 + 0.01
    signs, book = _codec_tables(width, 0, "cptc")

    symbols = _unpack_codes(codes, bits, width)
    index = symbols.clone()
    for offset in range(1, (10 + bits - 1) // bits):
        index |= symbols.roll(-offset, -1) << (offset * bits)
    levels = _unpack_codes(mean, 4, width) - 8
    expected = _rotate(book[index & 1023] * scale + levels * step, signs)

    actual = replay(
        mx.array(codes.numpy()),
        mx.array(mean.numpy()),
        mx.array(scale.numpy()),
        mx.array(step.numpy()),
        mx.array(book.numpy()),
        mx.array(signs.numpy()),
        bits=bits,
        dtype=mx.float32,
    )
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.numpy(), rtol=0, atol=2e-6,
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_sealkv_mps_cache_uses_mlx_backend():
    from transformers import LlamaConfig

    config = LlamaConfig(
        hidden_size=32, head_dim=32, num_attention_heads=1, num_hidden_layers=1,
    )
    x = torch.randn(1, 1, 401, 32, device="mps")
    fused = make_kv_quant_cache(config, SealKVConfig(4, 2)).layers[0]
    reference = make_kv_quant_cache(config, SealKVConfig(4, 2)).layers[0]
    reference.mlx_backend = None
    fused.update(x, -x)
    reference.update(x, -x)
    assert fused.mlx_backend is not None
    fused_k, fused_v = fused.materialize()
    reference_k, reference_v = reference.materialize()
    torch.testing.assert_close(fused_k, reference_k, rtol=0, atol=2e-6)
    torch.testing.assert_close(fused_v, reference_v, rtol=0, atol=2e-6)
