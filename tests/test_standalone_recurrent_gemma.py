# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify packed Griffin inference across segment and cache boundaries."""

import json
from hashlib import sha256

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from tests.test_standalone_llama import convert_sharded


_DEVICES = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


def test_released_9b_checkpoint_layout():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.recurrent_gemma import StandaloneRecurrentGemma

    with torch.device("meta"):
        model = StandaloneRecurrentGemma({
            "model_type": "recurrent_gemma",
            "hidden_size": 4096, "intermediate_size": 24576, "lru_width": 4096,
            "num_hidden_layers": 38, "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 256,
            "vocab_size": 256000,
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "format": "gemm"},
        })
    shapes, packed = _source_shapes(model)
    assert len(shapes) == 705 and len(packed) == 240
    digest = sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "94b5ef112e509001cce3a913ba4b4275f1f0f75d328adfffe60edbe233f20c7f"


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"], ids=["awq", "calibrated-gptq"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.recurrent_gemma import RecurrentGemmaConfig, RecurrentGemmaForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("recurrent_gemma")
    source = root / "source"
    config = RecurrentGemmaConfig(
        hidden_size=32, vocab_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, lru_width=64, head_dim=8,
        block_types=["recurrent", "attention", "recurrent"], attention_window_size=4,
        conv1d_width=3, bos_token_id=2, logits_soft_cap=1.5,
    )
    torch.manual_seed(427)
    model = RecurrentGemmaForCausalLM(config).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            if layer.recurrent:
                layer.temporal_block.conv_1d.weight.uniform_(-0.4, 0.4)
                layer.temporal_block.conv_1d.bias.uniform_(-0.1, 0.1)
            else:
                layer.temporal_block.out.bias.uniform_(-0.1, 0.1)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="12KB")))
    save_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


def _check(x, y):
    torch.testing.assert_close(x.float(), y.float(), atol=1e-3, rtol=4e-3)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_recurrent_gemma_matches_native_packed_prefill(packed, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

    oracle = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
    ).model.eval()
    model = load_checkpoint(packed, device=device)
    ids = torch.tensor([[2, 5, 7, 8, 11, 3, 4, 9], [2, 6, 12, 5, 13, 15, 8, 19]], device=device)
    expected = oracle(ids, use_cache=False).logits
    result = model(ids).logits
    _check(result, expected)
    first = model(ids[:, :5], use_cache=True)
    last = model(ids[:, 5:], cache=first.cache)
    _check(last.logits, expected[:, 5:])
    assert last.cache.layers[1][0].shape == (2, 2, 3, 8)
    assert last.cache.get_conv_state(0).shape == (2, 64, 3)
    assert last.cache.get_recurrent_state(2).dtype == torch.float32
    assert model.model.token_embedding.weight is model.lm_head.weight


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_segmented_convolution_attention_and_recurrent_cache(packed, device):
    model = load_checkpoint(packed, device=device)
    ids = torch.tensor([[0, 2, 7, 9, 3, 12, 5, 8], [2, 5, 11, 8, 6, 5, 4, 13]], device=device)
    positions = torch.tensor([[-1, 0, 1, 2, 0, 1, 2, 3], [0, 1, 0, 1, 2, 3, 4, 5]], device=device)
    combined = model(ids, position_ids=positions).logits
    for row, spans in enumerate((((1, 4), (4, 8)), ((0, 2), (2, 8)))):
        for begin, end in spans:
            _check(combined[row : row + 1, begin:end], model(ids[row : row + 1, begin:end]).logits)

    # Cross a segment start in one row, continue the other, and let the next
    # cache call continue from the two distinct positions automatically.
    cache = None
    pieces = []
    for start, stop in ((0, 3), (3, 5), (5, 8)):
        chunk_pos = positions[:, start:stop] if start < 5 else None
        output = model(ids[:, start:stop], position_ids=chunk_pos, cache=cache, use_cache=True)
        cache = output.cache
        pieces.append(output.logits)
    valid = positions.ge(0)
    _check(torch.cat(pieces, dim=1)[valid], combined[valid])
    assert cache.next_position[:, 0].tolist() == [4, 6]
    assert cache.get_seq_length() == 8
    for row, start in enumerate((4, 2)):
        independent = model(ids[row : row + 1, start:], use_cache=True).cache
        for layer in (0, 2):
            _check(cache.get_recurrent_state(layer)[row], independent.get_recurrent_state(layer)[0])
            _check(cache.get_conv_state(layer)[row], independent.get_conv_state(layer)[0])

    left_pad = torch.tensor([[0, 0, 7, 9, 3], [2, 5, 11, 8, 6]], device=device)
    result = model(left_pad, attention_mask=left_pad.ne(0), use_cache=True)
    _check(result.logits[0, 2:], model(left_pad[0:1, 2:]).logits[0])
    next_ids = torch.tensor([[15], [17]], device=device)
    appended = model(next_ids, cache=result.cache).logits
    _check(appended[0], model(torch.cat((left_pad[0:1, 2:], next_ids[0:1]), dim=-1)).logits[0, -1:])


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_radix_branch_restores_recurrent_and_sliding_cache(packed, device):
    from gptqmodel_torch.dispatch import _BatchCache

    model = load_checkpoint(packed, device=device)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=4)), batching=BatchingConfig(max_batch_size=2))
    prefix = [2, 5, 9, 17]
    dispatcher.submit("seed", prefix + [7], max_new_tokens=1)
    for _ in range(5):
        dispatcher.step()
    shared = tuple(dispatcher._prefix.values())
    assert len(shared) == 2 and all(page.sequence_state for page in shared)

    saved = []

    def capture(*, cache, **kwargs):
        for request in cache.requests:
            if request.position == len(prefix):
                assert tuple(request.pages[:2]) == shared
        result = model(cache=cache, **kwargs)
        saved.append((cache.requests, result.logits))
        return result

    dispatcher.forward = capture
    dispatcher.submit("first", prefix + [13], max_new_tokens=5)
    dispatcher.submit("second", prefix + [15, 6], max_new_tokens=4)
    shared_batch = False
    for _ in range(8):
        dispatcher.step()
        for requests, logits in saved:
            shared_batch |= len(requests) == 2
            for row, request in enumerate(requests):
                inputs = torch.tensor([request.tokens[:request.position]], device=device)
                expected = model(inputs, use_cache=True)
                _check(logits[row, -1], expected.logits[0, -1])
                batch = _BatchCache([request], 2, 3, 4)
                for layer in (0, 2):
                    _check(batch.get_conv_state(layer), expected.cache.get_conv_state(layer))
                    _check(batch.get_recurrent_state(layer), expected.cache.get_recurrent_state(layer))
                keys = batch.layers[1].keys
                assert keys.size(-2) <= 4
                _check(keys[:, :, -3:], expected.cache.layers[1][0])
        saved.clear()
    assert shared_batch and dispatcher.step() == []
