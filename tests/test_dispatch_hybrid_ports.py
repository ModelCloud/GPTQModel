# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from importlib import import_module
from pathlib import Path

import pytest
import torch

from gptqmodel import KVCacheConfig, RadixConfig
from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel_torch import BatchingConfig
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


def build(family, layout):
    if family == "bailing_native":
        from gptqmodel.models.ports.native.bailing_hybrid.configuration_bailing_hybrid import BailingHybridConfig
        from gptqmodel.models.ports.native.bailing_hybrid.modeling_bailing_hybrid import BailingHybridForCausalLM

        spec = json.loads((Path(__file__).parent / "fixtures/ports/native_parity/bailing_hybrid.json").read_text())
        return BailingHybridForCausalLM(BailingHybridConfig.from_dict(spec["config"])).eval()
    fixture = import_module("test_" + family + "_local_port")
    if family == "brumby":
        options = {"bounded": {}, "unbounded": {"chunk_size": None}, "exp": {"use_exp": True}}[layout]
        return fixture.BrumbyForCausalLM(fixture.tiny_config(**options)).eval()
    if family == "agnes":
        return fixture.AgnesForConditionalGeneration(fixture.tiny_config()).eval()
    if family == "nanbeige":
        options = {
            "ngram": {"emb_neighbor_num": 3, "emb_split_num": 2, "ngram_vocab_size_ratio": 1, "emb_tp_num": 1},
            "split": {
                "enable_double_loop_split": True,
                "num_hidden_layers": 4,
                "loop_middle_layers": 2,
                "loop_share_kv": True,
            },
        }[layout]
        return fixture.model(**options)
    if family == "bailing_moe":
        return fixture.BailingForCausalLM(fixture.tiny_config(layout)).eval()
    if family == "nemotron_h_puzzle":
        config = (
            fixture.tiny_config()
            if layout == "hybrid"
            else fixture.tiny_config(block_configs=[{"block_type": "mamba"}])
        )
        return fixture.varied_model(config)
    if family == "decilm":
        return fixture.tiny("nemotron-nas")
    return fixture.tiny_model()


@pytest.mark.parametrize(
    ("family", "layout"),
    [
        ("brumby", "bounded"),
        ("brumby", "unbounded"),
        ("brumby", "exp"),
        ("bailing_native", "hybrid"),
        ("bailing_moe", "dense"),
        ("bailing_moe", "mla"),
        ("bailing_moe", "hybrid"),
        ("sensenova_loop", "repeated"),
        ("agnes", "hybrid"),
        ("nanbeige", "ngram"),
        ("nanbeige", "split"),
        ("nemotron_h_puzzle", "hybrid"),
        ("nemotron_h_puzzle", "recurrent"),
        ("decilm", "nas"),
    ],
)
@torch.inference_mode()
def test_reordered_paged_tokens_match_dense_logits(family, layout):
    torch.manual_seed(419)
    model = build(family, layout)
    call = resolve_dispatch_model(model)
    assert not call.replay_prefix
    ids = torch.tensor([[1, 4, 7, 13, 2, 6], [1, 5, 3, 4, 9, 8]])
    rows = [_Request(row.tolist(), 1, frozenset(), prompt_length=3) for row in ids]
    depth = model.config.get_text_config().num_hidden_layers
    for i in range(ids.shape[1]):
        order = [0, 1] if i % 2 == 0 else [1, 0]
        for req in rows:
            req.position = i
            if i % 2 == 0:
                req.pages.append(_Page())
        cache = _BatchCache([rows[j] for j in order], 2, depth)
        actual = call(
            ids[order, i : i + 1], cache=cache, attention_mask=torch.ones_like(ids[:, : i + 1]), use_cache=True
        )
        reference = model(input_ids=ids[order, : i + 1], use_cache=False)
        torch.testing.assert_close(actual.logits[:, -1], reference.logits[:, -1], rtol=2e-4, atol=5e-6)
    assert all(req.sequence_state or any(page.layers for page in req.pages) for req in rows)


@pytest.mark.parametrize("family", ["sensenova_loop", "agnes"])
@torch.inference_mode()
def test_conditioned_late_join_preserves_generated_logits(family):
    from gptqmodel.models.base import BaseQModel

    model = build(family, "hybrid")
    fixture = import_module("test_" + family + "_local_port")
    inputs = []
    for i in range(2):
        if family == "agnes":
            ids, media = fixture.media_chunk([("image", (1, 4, 4 if i else 2))])
        else:
            media = fixture.media_inputs()
            ids = media.pop("input_ids")
            media["pixel_values"] = media["pixel_values"] * (1 + i)
        inputs.append((ids, media))
    expected = [
        model.generate(
            input_ids=ids,
            **media,
            max_new_tokens=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            eos_token_id=None,
        )
        for ids, media in inputs
    ]
    wrapper = BaseQModel.__new__(BaseQModel)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = model
    dispatcher = wrapper.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    events = []
    seen = []

    def capture(module, args, kwargs, output):
        seen.append((kwargs["input_ids"].shape[1], output.logits[:, -1].clone()))

    handle = model.register_forward_hook(capture, with_kwargs=True)
    try:
        for i, (ids, media) in enumerate(inputs):
            dispatcher.submit(i, ids[0].tolist(), processor_inputs=media, max_new_tokens=3)
            events.extend(dispatcher.step())
        while len(events) < 6:
            events.extend(dispatcher.step())
    finally:
        handle.remove()
    assert len(seen) == len(events) == 6
    steps = [0, 0]
    for (key, token, _), (length, scores) in zip(events, seen):
        step = steps[key]
        assert length == (inputs[key][0].shape[1] if step == 0 else 1)
        assert token == expected[key].sequences[0, inputs[key][0].shape[1] + step].item()
        torch.testing.assert_close(scores, expected[key].logits[step], rtol=2e-4, atol=5e-6)
        steps[key] += 1


@pytest.mark.parametrize(
    ("family", "layout"),
    [
        ("brumby", "bounded"),
        ("sensenova_loop", "repeated"),
        ("bailing_moe", "hybrid"),
        ("nanbeige", "ngram"),
        ("agnes", "hybrid"),
        ("nemotron_h_puzzle", "hybrid"),
    ],
)
@torch.inference_mode()
def test_shared_pages_restart_with_the_matching_recurrent_state(family, layout):
    from gptqmodel.models.base import BaseQModel

    torch.manual_seed(37)
    model = build(family, layout)
    wrapper = BaseQModel.__new__(BaseQModel)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = model
    dispatcher = wrapper.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    shared = [1, 3, 4, 7]
    dispatcher.submit("seed", shared + [5], max_new_tokens=1)
    for _ in range(5):
        dispatcher.step()
    traces = []

    def capture(module, args, kwargs, out):
        traces.append((kwargs["input_ids"].clone(), out.logits[:, -1].clone()))

    hook = model.register_forward_hook(capture, with_kwargs=True)
    try:
        for name, tail in (("a", 8), ("b", 9)):
            dispatcher.submit(name, shared + [tail], max_new_tokens=2)
        events = dispatcher.step()
        assert [key for key, _, _ in events] == ["a", "b"]
        assert traces[0][0].tolist() == [[8], [9]]
        dispatcher.cancel("a")
        assert dispatcher.step()[0][0] == "b"
    finally:
        hook.remove()
    reference = model(torch.tensor([shared + [8], shared + [9]]), use_cache=False).logits[:, -1]
    torch.testing.assert_close(traces[0][1], reference, rtol=2e-4, atol=5e-6)
    next_id = events[1][1]
    reference = model(torch.tensor([shared + [9, next_id]]), use_cache=False).logits[:, -1]
    torch.testing.assert_close(traces[1][1], reference, rtol=2e-4, atol=5e-6)
