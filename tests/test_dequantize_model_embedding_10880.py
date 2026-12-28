# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #10880: in-memory dequantization must preserve quantized embeddings.

``TorchQuantEmbeddings`` is a ``TorchLinear`` subclass, but its weight table is
``[vocab, hidden]`` and its forward accepts integer token IDs. Dequantizing it
into ``nn.Linear`` transposes the table and breaks the next lookup.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.torch import (
    TorchLinear,
    TorchQuantEmbeddings,
    dequantize_model,
)
from gptqmodel.quantization import FORMAT


VOCAB = 64
HIDDEN = 32
IN_FEATURES = 32
OUT_FEATURES = 32
GROUP_SIZE = 32
BITS = 4
QUANT_FORMAT = FORMAT.GPTQ_V2


def _packed_embedding() -> tuple[TorchQuantEmbeddings, torch.Tensor]:
    generator = torch.Generator().manual_seed(10880)
    zero = 1 << (BITS - 1)
    high = (1 << BITS) - 1 - zero
    source = torch.randint(
        -zero, high + 1, (VOCAB, HIDDEN), generator=generator, dtype=torch.int32
    ).to(torch.float32)
    embedding = nn.Embedding(VOCAB, HIDDEN)
    with torch.no_grad():
        embedding.weight.copy_(source)

    groups = (VOCAB + GROUP_SIZE - 1) // GROUP_SIZE
    module = TorchQuantEmbeddings(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=VOCAB,
        out_features=HIDDEN,
        pack_dtype=torch.int32,
        bias=False,
        format=QUANT_FORMAT,
    )
    module.pack_original(
        embedding,
        scales=torch.ones(HIDDEN, groups, dtype=torch.float32),
        zeros=torch.full((HIDDEN, groups), zero, dtype=torch.int32),
        g_idx=torch.arange(VOCAB, dtype=torch.int32) // GROUP_SIZE,
    )
    return module, source


def _packed_linear() -> tuple[TorchLinear, torch.Tensor]:
    generator = torch.Generator().manual_seed(10881)
    zero = 1 << (BITS - 1)
    high = (1 << BITS) - 1 - zero
    source = torch.randint(
        -zero, high + 1, (OUT_FEATURES, IN_FEATURES), generator=generator, dtype=torch.int32
    ).to(torch.float32)
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        linear.weight.copy_(source)

    groups = (IN_FEATURES + GROUP_SIZE - 1) // GROUP_SIZE
    module = TorchLinear(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        pack_dtype=torch.int32,
        bias=False,
        format=QUANT_FORMAT,
    )
    module.pack_original(
        linear,
        scales=torch.ones(OUT_FEATURES, groups, dtype=torch.float32),
        zeros=torch.full((OUT_FEATURES, groups), zero, dtype=torch.int32),
        g_idx=torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP_SIZE,
    )
    return module, source


DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_dequantize_model_embedding_preserves_token_lookup(device):
    embedding, source = _packed_embedding()
    model = nn.Sequential(embedding).to(device)
    ids = torch.tensor([[0, 1, 2, 5]], device=device)
    expected = source.to(device)[ids]

    dequantize_model(model, dtype=torch.float32)

    dense = model[0]
    assert type(dense) is nn.Embedding
    assert dense.weight.device == embedding.qweight.device
    assert tuple(dense.weight.shape) == (VOCAB, HIDDEN)
    assert dense.weight.dtype is torch.float32
    torch.testing.assert_close(dense.weight, source.to(device), rtol=0, atol=0)
    out = dense(ids)
    assert tuple(out.shape) == (1, 4, HIDDEN)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_dequantize_model_embedding_preserves_output_dtype():
    embedding, source = _packed_embedding()
    embedding.set_embedding_output_dtype(torch.bfloat16)
    model = nn.Sequential(embedding)
    ids = torch.tensor([[0, 1, 2, 5]])

    dequantize_model(model)

    dense = model[0]
    assert type(dense) is nn.Embedding
    assert dense.weight.dtype is torch.bfloat16
    out = dense(ids)
    assert out.dtype is torch.bfloat16
    torch.testing.assert_close(out, source.to(torch.bfloat16)[ids], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_dequantize_model_explicit_dtype_overrides_embedding_output_dtype(dtype):
    embedding, _ = _packed_embedding()
    embedding.set_embedding_output_dtype(torch.bfloat16)
    model = nn.Sequential(embedding)
    ids = torch.tensor([[0, 1, 2, 5]])

    dequantize_model(model, dtype=dtype)

    dense = model[0]
    assert type(dense) is nn.Embedding
    assert dense.weight.dtype is dtype
    out = dense(ids)
    assert out.dtype is dtype


def test_dequantize_model_mixed_embedding_and_linear_control():
    embedding, embedding_source = _packed_embedding()
    linear, linear_source = _packed_linear()
    model = nn.Sequential(embedding, linear)
    ids = torch.tensor([[0, 1, 2, 5]])

    dequantize_model(model, dtype=torch.float32)

    dense_embedding, dense_linear = model[0], model[1]
    assert type(dense_embedding) is nn.Embedding
    assert type(dense_linear) is nn.Linear
    assert tuple(dense_embedding.weight.shape) == (VOCAB, HIDDEN)
    assert tuple(dense_linear.weight.shape) == (OUT_FEATURES, IN_FEATURES)
    torch.testing.assert_close(dense_embedding.weight, embedding_source, rtol=0, atol=0)
    torch.testing.assert_close(dense_linear.weight, linear_source, rtol=0, atol=0)
    hidden = dense_embedding(ids)
    out = dense_linear(hidden)
    assert tuple(out.shape) == (1, 4, OUT_FEATURES)
    expected = torch.nn.functional.linear(embedding_source[ids], linear_source)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
