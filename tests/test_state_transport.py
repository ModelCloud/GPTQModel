# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.runtime.cache import (
    Cache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    EncoderDecoderCache,
    LinearAttnLayer,
    StaticCompressedLayer,
)
from gptqmodel.models.ports.runtime.generation_mixin import DeferredStopCheck
from gptqmodel.models.ports.rwkv import RwkvForCausalLM
from gptqmodel.models.ports.xlnet_decoder import XLNetConfig, XLNetLMHeadModel


@pytest.mark.parametrize("head,key,axis,container", [
    (RwkvForCausalLM, "state", 0, list),
    (XLNetLMHeadModel, "mems", 1, tuple),
])
def test_tensor_state_branches_and_reorders(head, key, axis, container):
    state = container([torch.arange(12).view(2, 2, 3)])
    kwargs = {key: state}
    head.cache_traits.transport.expand(kwargs, 2)
    head.cache_traits.transport.reorder(kwargs, torch.tensor([3, 0, 1]))
    torch.testing.assert_close(kwargs[key][0], state[0].index_select(axis, torch.tensor([1, 0, 0])))
    assert type(kwargs[key]) is container


@torch.inference_mode()
def test_recurrent_generation_updates_supplied_memory():
    torch.manual_seed(123)
    model = XLNetLMHeadModel(XLNetConfig(
        d_model=32, n_head=4, n_layer=2, d_inner=64, vocab_size=48, mem_len=8,
        attn_type="uni", dropout=0., eos_token_id=None,
    )).eval()
    ids = torch.tensor([[4, 9, 8], [7, 10, 15]])
    prior = model(ids).mems
    expected = ids
    memory = prior
    for _ in range(3):
        batch = model.prepare_inputs_for_generation(expected, mems=memory, use_mems=True)
        step = model(**batch)
        memory = step.mems
        expected = torch.cat([expected, step.logits[:, -1:].argmax(-1)], dim=1)
    actual = model.generate(ids, mems=prior, max_new_tokens=3, return_dict_in_generate=True)
    torch.testing.assert_close(actual.sequences, expected)
    torch.testing.assert_close(actual.cache, memory)


def _supports(cache):
    return DeferredStopCheck.is_supported(torch.device("cuda"), cache, True, is_assistant=False, is_compiled=True)


def test_deferred_capture_checks_all_rollback_declarations():
    class Compatible:
        is_croppable = True
        rollback = DynamicLayer.rollback

    assert _supports(Cache(layers=[Compatible(), DynamicLayer()]))
    unknown = SimpleNamespace(is_croppable=True)
    for layer in [unknown, LinearAttnLayer(), StaticCompressedLayer(max_cache_len=32)]:
        assert not _supports(Cache(layers=[Compatible(), layer]))


@pytest.mark.parametrize("wrapped", [False, True])
def test_recording_scope_preserves_existing_history_on_error(wrapped):
    first, second = DynamicSlidingWindowLayer(4), DynamicSlidingWindowLayer(4)
    first.activate_past_recording()
    cache = Cache(layers=[first, second])
    if wrapped:
        cache = EncoderDecoderCache(cache, Cache(layers=[DynamicLayer()]))
    assert _supports(cache)
    with pytest.raises(RuntimeError, match="decode"):
        with cache.deferred_recording():
            assert first.record_past and second.record_past
            raise RuntimeError("decode")
    assert first.record_past and not second.record_past
