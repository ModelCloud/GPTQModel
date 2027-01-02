# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.runtime.model_base import ModelBase
from gptqmodel.utils.sealkv_trellis import CudaPageCodec, driver
from gptqmodel_torch import BatchConfig, KVCacheConfig, SealKVConfig
from gptqmodel_torch.dispatch import ContinuousDispatch
from gptqmodel_torch.paged_kv import PageCodec, SealedRows


def test_parameterless_inference_uses_config_and_buffer_device():
    model = ModelBase.__new__(ModelBase)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(dtype=torch.bfloat16)
    model.register_buffer("codes", torch.zeros(4, dtype=torch.uint8))
    model.register_buffer("scales", torch.zeros(1, dtype=torch.float16))
    assert model.dtype == torch.bfloat16
    assert model.device == model.codes.device


def test_chunked_requests_seal_before_decode_and_regroup():
    calls = []
    bounds = []

    def projections(prefill, rows):
        bounds.append((prefill, rows))
        return nullcontext()

    def forward(input_ids, cache, logits_to_keep, **kwargs):
        calls.append(tuple(input_ids.shape))
        assert logits_to_keep == 1
        hidden = input_ids.float()[:, None, :, None].expand(-1, 1, -1, 8)
        cache.update(hidden, hidden, 0)
        return SimpleNamespace(logits=torch.ones(len(input_ids), 1, 4))

    dispatcher = ContinuousDispatch(
        forward, device="cpu", dtype=torch.float32, layer_count=1, prefill_chunk_size=3,
        batching=BatchConfig(batch=2), projection_context=projections,
        kv=KVCacheConfig(backend="paged", tokens_per_page=4, quantization=SealKVConfig(), attn="gather"),
    )
    for i in range(2):
        dispatcher.submit(i, [1, 2, 3, 4, 5, 6], max_new_tokens=2)
    assert dispatcher.step() == []
    assert dispatcher.step() == []
    for request in dispatcher._active.values():
        assert isinstance(request.pages[0].layers[0, 0], SealedRows)
    assert dispatcher.step() == [(0, 0, False), (1, 0, False)]
    assert dispatcher.step() == [(0, 0, True), (1, 0, True)]
    assert calls == [(1, 3)] * 2 + [(1, 1)] * 2 + [(1, 2)] * 2 + [(2, 1)]
    assert bounds == [(True, 3)] * 2 + [(True, 1)] * 2 + [(True, 2)] * 2 + [(False, 2)]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip or driver is None, reason="CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [16, 257])
def test_cuda_paged_codec_matches_reference(dtype, length):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    torch.manual_seed(209)
    rows = torch.randn(2, length, 64, dtype=dtype, device="cuda")
    backend = CudaPageCodec()
    native = PageCodec(SealKVConfig(), rows.device, backend)
    reference = PageCodec(SealKVConfig(), rows.device)
    assert not backend.supports(rows, 3)
    assert not backend.supports(rows[..., :32], 4)
    for slot, x in enumerate((rows, -rows)):
        expected = reference.pack(x, slot)
        actual = native.pack(x, slot)
        assert actual.decoder is not None
        for lhs, rhs in zip(actual.fields, expected.fields, strict=True):
            assert torch.equal(lhs, rhs)
        torch.testing.assert_close(actual.read(), expected.read())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip or driver is None, reason="CUDA")
@torch.inference_mode()
def test_packed_decoder_keeps_tied_storage_and_gain_precision():
    from gptqmodel.utils.nf12_serving import pack_tied_bf16
    from tests.test_llama_local_port import local_model

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    model = local_model("llama", hidden_size=1024, intermediate_size=1024, num_hidden_layers=1,
                        num_attention_heads=16, num_key_value_heads=2, vocab_size=128, head_dim=64,
                        dtype=torch.bfloat16).cuda().eval()
    model.lm_head.weight = model.get_input_embeddings().weight
    ids = torch.tensor([[0, 1, 127]], device="cuda")
    expected = model.get_input_embeddings()(ids)
    norm = model.model.norm(expected)
    logits = model.lm_head(norm)
    pack_tied_bf16(model)
    embedding = model.get_input_embeddings()
    assert embedding.nf12_packed.data_ptr() == model.lm_head.nf12_packed.data_ptr()
    assert embedding.nf12_escapes.data_ptr() == model.lm_head.nf12_escapes.data_ptr()
    assert torch.equal(expected, embedding(ids))
    assert torch.equal(norm, model.model.norm(expected))
    torch.testing.assert_close(model.lm_head(norm), logits)


@pytest.mark.parametrize("page,batch,free,expected", [
    (4096, 1, 1 << 30, 2048),
    (4096, 2, 1 << 30, 1024),
    (4096, 2, 0, 1),
    (300, 1, None, 256),
    (4096, 2, None, 2048),
])
def test_auto_prefill_budget(page, batch, free, expected):
    from gptqmodel_torch.dispatch import _prefill_width

    assert _prefill_width(page, batch, free) == expected


def test_auto_prefill_stops_at_partial_page(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: pytest.fail("CPU dispatch queried CUDA"))
    widths = []

    def forward(input_ids, cache, **kwargs):
        widths.append(input_ids.shape[1])
        hidden = input_ids.float()[:, None, :, None]
        cache.update(hidden, hidden, 0)
        return SimpleNamespace(logits=torch.ones(1, 1, 4))

    dispatcher = ContinuousDispatch(
        forward, device="cpu", dtype=torch.float32, layer_count=1, prefill_chunk_size="auto",
        kv=KVCacheConfig(backend="paged", tokens_per_page=5, attn="gather"),
    )
    dispatcher.submit(0, list(range(8)), max_new_tokens=1)
    assert dispatcher.step() == []
    assert dispatcher.step() == []
    assert dispatcher.step() == [(0, 0, True)]
    assert widths == [4, 1, 3]
