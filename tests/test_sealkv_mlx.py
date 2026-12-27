# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV codec and MPS cache integration on MLX/Metal."""

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel.utils.sealkv import _codec_tables, _encode
from gptqmodel.utils.sealkv_mlx import encode, replay
from gptqmodel.utils.turboquant import _rotate, _unpack_codes, make_kv_quant_cache


@pytest.mark.parametrize(
    "bits,width,codebook",
    [(bits, width, "cptc") for width in (8, 32, 64, 128, 256) for bits in (2, 3, 4)]
    + [(2, 128, "cptc-rate2"), (2, 128, "cptc-rate3"), (3, 128, "cptc-rate3")],
)
def test_sealkv_mlx_encode_matches_torch(bits, width, codebook):
    torch.manual_seed(100 + bits + width)
    rows = torch.randn(3, 2, 16, width)
    rows[0, 0, 0].zero_()
    rows[0, 0, 1].fill_(1.0)
    _, book = _codec_tables(width, 0, codebook)
    expected = _encode(rows.float(), bits, book)
    actual = encode(mx.array(rows.numpy()), bits, mx.array(book.numpy()))
    mx.eval(actual)
    np.testing.assert_array_equal(np.array(actual), expected.numpy())


@pytest.mark.parametrize("bits,codebook", [(2, "cptc-rate2"), (3, "cptc-rate3"), (4, "cptc")])
def test_sealkv_mlx_encode_fuses_row_normalization(bits, codebook):
    _, book = _codec_tables(128, 0, codebook)
    generator = torch.Generator().manual_seed(64)
    rows = torch.randn(51, 128, generator=generator)
    rho = rows.std(dim=-1, correction=0, keepdim=True).clamp_min(1e-12)
    expected = _encode(2 * rows / rho, bits, book)
    actual = encode(mx.array(rows.numpy()), bits, mx.array(book.numpy()), rho=mx.array(rho.numpy()))
    np.testing.assert_array_equal(np.array(actual), expected.numpy())


@pytest.mark.parametrize(
    "bits,width,dtype",
    [(bits, width, torch.float32) for width in (8, 32, 64) for bits in (2, 3, 4)]
    + [
        (2, 128, torch.bfloat16),
        (3, 128, torch.bfloat16),
        (4, 256, torch.float16),
        (3, 512, torch.float32),
    ],
)
def test_sealkv_mlx_replay_matches_torch(bits, width, dtype):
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

    inputs = [mx.array(t.numpy()) for t in (codes, mean, scale, step, book, signs)]
    wide = replay(*inputs, bits=bits, dtype=mx.float32)
    np.testing.assert_allclose(np.array(wide), expected.numpy(), rtol=0, atol=2e-6)
    if dtype != torch.float32:
        mlx_dtype = getattr(mx, str(dtype).removeprefix("torch."))
        actual = replay(*inputs, bits=bits, dtype=mlx_dtype)
        assert actual.dtype == mlx_dtype
        np.testing.assert_array_equal(
            np.array(actual.astype(mx.float32)), np.array(wide.astype(mlx_dtype).astype(mx.float32)),
        )


def test_sealkv_mlx_empty_codec():
    signs = mx.ones((128,))
    book = mx.zeros((1024,))
    codes = encode(mx.zeros((0, 16, 128)), 3, book)
    assert codes.shape == (0, 16, 48)
    decoded = replay(
        codes, mx.zeros((0, 1, 64), dtype=mx.uint8), mx.zeros((0, 16, 1)), mx.zeros((0, 1, 1)),
        book, signs, bits=3, dtype=mx.bfloat16,
    )
    assert decoded.shape == (0, 16, 128)
    assert decoded.dtype == mx.bfloat16


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_sealkv_mps_cache_uses_mlx_backend():
    from transformers import LlamaConfig

    config = LlamaConfig(
        hidden_size=32, head_dim=32, num_attention_heads=1, num_hidden_layers=1,
    )
    x = torch.randn(1, 1, 401, 32, device="mps")
    fused = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    reference = make_kv_quant_cache(config, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    reference.mlx_backend = None
    fused.update(x, -x)
    reference.update(x, -x)
    assert fused.mlx_backend is not None
    fused_k, fused_v = fused.materialize()
    reference_k, reference_v = reference.materialize()
    torch.testing.assert_close(fused_k, reference_k, rtol=0, atol=2e-6)
    torch.testing.assert_close(fused_v, reference_v, rtol=0, atol=2e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_sealkv_torch_wrappers_stay_on_metal(monkeypatch):
    """The MPS-facing codec wrappers return Metal tensors through DLPack."""

    from gptqmodel.utils import sealkv_mlx
    from gptqmodel.utils.sealkv import _codec_tables
    from gptqmodel_torch.linalg import _bridge

    def fail(*args, **kwargs):
        raise AssertionError("MPS codec outputs must not be copied through the host")

    monkeypatch.setattr(_bridge, "array_to_torch", fail)
    width, bits = 128, 2
    signs, book = _codec_tables(width, 0, "cptc")
    rows = torch.randn(1, 2, 16, width, device="mps", dtype=torch.float16)
    book_mps = book.float().to("mps")
    codes = sealkv_mlx.encode_torch(rows, bits, book_mps)
    assert codes.device.type == "mps"
    chunk = {
        "k_codes": codes,
        "k_mean": torch.zeros(1, 2, 1, width // 2, dtype=torch.uint8, device="mps"),
        "k_scale": torch.ones(1, 2, 16, 1, dtype=torch.float16, device="mps"),
        "k_step": torch.ones(1, 2, 1, 1, dtype=torch.float16, device="mps"),
    }
    decoded = sealkv_mlx.replay_torch(
        chunk, "k", bits, book_mps, signs.float().to("mps"), torch.float16
    )
    assert decoded.device.type == "mps"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_sealkv_torch_wrappers_match_cpu_values_on_metal():
    """The MPS wrappers must feed real device values into MLX, not stale host bytes."""

    from gptqmodel.utils import sealkv_mlx
    from gptqmodel.utils.sealkv import _codec_tables

    width, bits = 128, 2
    signs, book = _codec_tables(width, 0, "cptc")
    rows = torch.randn(1, 2, 16, width, dtype=torch.float16)

    codes_cpu = sealkv_mlx.encode_torch(rows, bits, book.float())
    codes_mps = sealkv_mlx.encode_torch(
        rows.to("mps"), bits, book.float().to("mps")
    )
    assert torch.equal(codes_cpu, codes_mps.cpu())

    chunk_cpu = {
        "k_codes": codes_cpu,
        "k_mean": torch.zeros(1, 2, 1, width // 2, dtype=torch.uint8),
        "k_scale": torch.ones(1, 2, 16, 1, dtype=torch.float16),
        "k_step": torch.ones(1, 2, 1, 1, dtype=torch.float16),
    }
    chunk_mps = {name: value.to("mps") for name, value in chunk_cpu.items()}
    replay_cpu = sealkv_mlx.replay_torch(
        chunk_cpu, "k", bits, book.float(), signs.float(), torch.float16
    )
    replay_mps = sealkv_mlx.replay_torch(
        chunk_mps,
        "k",
        bits,
        book.float().to("mps"),
        signs.float().to("mps"),
        torch.float16,
    )
    assert torch.equal(replay_cpu, replay_mps.cpu())
