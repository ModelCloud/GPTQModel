# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression for #10248: accelerator embedding row decode scales with vocabulary.

The accelerator gate used an absolute 1024-token cutoff. A 1025-token lookup on
a 128 MiB table therefore decoded and wrote the whole table (132 MiB peak)
instead of gathering the requested rows (14 MiB). The gate now keeps row decode
while the query is small relative to the vocabulary, and accelerator row decode
bounds its transient scratch with chunks. CPU keeps the #5772 policy.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT


VOCAB = 65536
DIM = 1024
TABLE_MIB = VOCAB * DIM * 2 / 2**20


def _pattern_module(device: torch.device | str = "cpu") -> TorchQuantEmbeddings:
    """Build the issue's GPTQ v2 fixture without packing a dense table."""
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=VOCAB,
        out_features=DIM,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).to(device).eval()
    with torch.no_grad():
        module.qweight.fill_(0x1234567)
        module.qzeros.zero_()
        module.scales.fill_(0.5)
    module.post_init()
    return module


def _accelerator_gate_module(
    *, in_features: int = VOCAB, out_features: int = DIM
) -> TorchQuantEmbeddings:
    """A tiny CPU module whose gate sees an accelerator-resident table."""
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=64,
        out_features=128,
        bias=False,
        format=FORMAT.GPTQ_V2,
    ).eval()
    module.in_features = in_features
    module.out_features = out_features
    module.qweight = torch.empty(1, device="meta")
    return module


def _meta_ids(count: int, dtype: torch.dtype = torch.int64) -> torch.Tensor:
    return torch.empty(count, dtype=dtype, device="meta")


def test_accelerator_row_decode_policy_scales_with_vocabulary():
    module = _accelerator_gate_module()
    assert module.in_features == VOCAB and module.out_features == DIM

    # The old absolute 1024-token cutoff rejected 1025; the vocabulary-relative
    # gate keeps the row path through in_features / 12.
    assert module._embedding_row_decode_eligible(_meta_ids(1025))
    assert module._embedding_row_decode_eligible(_meta_ids(VOCAB // 12))
    assert not module._embedding_row_decode_eligible(_meta_ids(VOCAB // 12 + 1))
    assert not module._embedding_row_decode_eligible(_meta_ids(8192))

    # Controls: dtype, device, training, and the 64 MiB table minimum.
    assert not module._embedding_row_decode_eligible(_meta_ids(1025, torch.int16))
    assert not module._embedding_row_decode_eligible(
        torch.empty(1025, dtype=torch.int64, device="cpu")
    )
    module.training = True
    assert not module._embedding_row_decode_eligible(_meta_ids(1))
    module.training = False

    below = _accelerator_gate_module(in_features=32767, out_features=DIM)
    assert not below._embedding_row_decode_eligible(_meta_ids(1))
    at_limit = _accelerator_gate_module(in_features=32768, out_features=DIM)
    assert at_limit._embedding_row_decode_eligible(_meta_ids(1))


def _track_dequantize(monkeypatch, module):
    calls = []
    original = module.dequantize_weight

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize_weight", tracked)
    return calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
@pytest.mark.parametrize("tokens", [1025, 2048])
def test_gpu_prefill_uses_row_decode_and_bounds_peak_memory(monkeypatch, tokens):
    device = torch.device("cuda")
    module = _pattern_module(device)
    module._triton_dequant_enabled = False
    reference = module.dequantize_weight(dtype=torch.float16)
    calls = _track_dequantize(monkeypatch, module)

    # Warm the row-decode state so the measurement isolates the forward scratch.
    warmup_ids = torch.arange(1025, device=device, dtype=torch.int64) % VOCAB
    module(warmup_ids)
    torch.cuda.synchronize()
    calls.clear()

    input_ids = torch.arange(tokens, device=device, dtype=torch.int64) % VOCAB
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = module(input_ids)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before

    assert calls == [], "accelerator prefill must not decode the whole table"
    assert peak < TABLE_MIB * 2**20 / 2, (
        f"{tokens} tokens allocated {peak / 2**20:.2f} MiB; the whole-table "
        f"path allocates the {TABLE_MIB:.0f} MiB table"
    )
    torch.testing.assert_close(
        result, F.embedding(input_ids, reference), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_gpu_query_above_vocab_ratio_uses_whole_table(monkeypatch):
    device = torch.device("cuda")
    module = _pattern_module(device)
    module._triton_dequant_enabled = False
    reference = module.dequantize_weight(dtype=torch.float16)
    calls = _track_dequantize(monkeypatch, module)

    count = VOCAB // module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR + 1
    input_ids = torch.randint(
        0, VOCAB, (count,), device=device, dtype=torch.int64
    )
    result = module(input_ids)

    assert len(calls) == 1, (
        "a query wider than the vocabulary ratio uses one whole-table decode"
    )
    torch.testing.assert_close(
        result, F.embedding(input_ids, reference), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_gpu_row_decode_chunks_match_full_decode(monkeypatch):
    device = torch.device("cuda")
    module = _pattern_module(device)
    module._triton_dequant_enabled = False
    reference = module.dequantize_weight(dtype=torch.float16)
    module.EMBEDDING_GPU_ROW_DECODE_CHUNK = 256
    calls = _track_dequantize(monkeypatch, module)

    sizes = []
    original_chunk = module._dequantize_embedding_row_chunk

    def tracked_chunk(rows, state, dtype):
        sizes.append(rows.numel())
        return original_chunk(rows, state, dtype)

    monkeypatch.setattr(module, "_dequantize_embedding_row_chunk", tracked_chunk)

    input_ids = torch.randint(0, VOCAB, (2048,), device=device, dtype=torch.int64)
    result = module(input_ids)

    assert calls == []
    assert sizes == [256] * 8
    torch.testing.assert_close(
        result, F.embedding(input_ids, reference), rtol=0, atol=0
    )
