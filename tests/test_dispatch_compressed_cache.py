# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from transformers.cache_utils import DynamicCompressedLayer

from gptqmodel_torch.compressed_cache import update_dense_compressed_states
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


def request(pages=None, *, source=None):
    row = _Request([], 1, frozenset(), pages=[_Page()] if pages is None else list(pages))
    if source is not None:
        row.sequence_state.update(source.sequence_state)
    return row


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_dense_compression_replaces_ragged_groups_and_handles_empty_updates(device):
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 2, 3, 4]], device=device)
    previous = torch.tensor([[[10.0]], [[11.0]]], device=device)
    states = torch.tensor([[[20.0], [21.0]], [[30.0], [31.0]]], device=device)
    history = update_dense_compressed_states(previous, states, counts, 2, 3)
    torch.testing.assert_close(history, states.new_tensor([[[10.0], [20.0]], [[30.0], [31.0]]]))
    empty = update_dense_compressed_states(history, states[:, :0], counts, 2, 3)
    torch.testing.assert_close(empty, history)
    torch.testing.assert_close(previous, states.new_tensor([[[10.0]], [[11.0]]]))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize("group_size", [1, 3, 8])
def test_grouped_streams_across_pages_and_shared_prefix(group_size, device):
    page_size = 2
    root = request()
    # Use independent cache objects to retain the exact per-branch reference
    # throughout mixed batches that cross incomplete-group and page boundaries.
    refs = [DynamicCompressedLayer(), DynamicCompressedLayer()]
    for pos in range(1, 13):
        if pos == 5:
            branches = [request(root.pages, source=root), request(root.pages, source=root)]
        rows = [root] if pos <= 4 else branches
        if pos > 1 and (pos - 1) % page_size == 0:
            for row in rows:
                row.pages.append(_Page())
        cache = _BatchCache(rows, page_size)
        candidates = torch.tensor([[[pos + branch * 100.0]] for branch in range(len(rows))], device=device)
        tails = candidates.expand(-1, group_size, -1).clone()
        counts = torch.arange(pos + 1, device=device).expand(len(rows), -1)
        previous = cache.get_compression_tail(4)
        if pos > 1:
            expected = torch.cat([ref.compression_tails["indexer"] for ref in refs[: len(rows)]])
            torch.testing.assert_close(previous, expected)
        got = cache.update_compressed_states(candidates, 4, counts, 1, group_size, tail=tails)
        other = cache.update_compressed_states(candidates + 30, 4, counts, 1, group_size, name="kv")
        torch.testing.assert_close(other, got + 30)
        assert cache.get_compression_tail(4, "kv") is None
        for idx, ref in enumerate(refs):
            row = min(idx, len(rows) - 1)
            want = ref.update_compressed_states(
                candidates[row : row + 1].clone(), counts[row : row + 1], 1, group_size, tail=tails[row : row + 1]
            )
            torch.testing.assert_close(got[row : row + 1], want)
        if pos >= 5:
            torch.testing.assert_close(
                _BatchCache([root], page_size).get_compression_tail(4),
                torch.full((1, group_size, 1), 4.0, device=device),
            )


def test_padding_overwrites_partial_groups_by_token_count():
    rows = [request(), request()]
    cache = _BatchCache(rows, 4)
    ref = DynamicCompressedLayer()
    # First row has three valid tokens. The second has just one. The new
    # candidates therefore replace different groups on the next call.
    masks = torch.tensor([[0, 0, 1, 2, 3], [0, 0, 0, 0, 1]])
    states = torch.tensor([[[10.0], [20.0]], [[30.0], [0.0]]])
    for qlen in [4, 1, 1]:
        if qlen == 1:
            masks = torch.cat((masks, masks[:, -1:] + 1), 1)
            states = torch.tensor([[[100.0]], [[200.0]]]) + masks.size(1)
            if masks.size(1) == 6:
                for row in rows:
                    row.pages.append(_Page())
        got = cache.update_compressed_states(states, 0, masks, qlen, group_size=2)
        want = ref.update_compressed_states(states, masks, qlen, group_size=2)
        torch.testing.assert_close(got, want)


def test_linear_and_optional_tails_mix_new_rows_and_private_branches():
    shared = request()
    seed = _BatchCache([shared], 2)
    memory = torch.arange(8.0).reshape(1, 2, 2, 2)
    seed.set_linear_cache(1, memory)
    seed.update_compressed_states(torch.ones(1, 1, 1), 1, torch.tensor([[0, 1]]), 1, tail=memory)
    memory.zero_()
    fork = request(shared.pages + [_Page()], source=shared)
    fresh = request()
    cache = _BatchCache([fresh, fork], 2)
    expected = torch.stack([torch.zeros(2, 2, 2), torch.arange(8.0).reshape(2, 2, 2)])
    torch.testing.assert_close(cache.get_linear_cache(1), expected)
    torch.testing.assert_close(cache.get_compression_tail(1), expected)
    assert cache.get_linear_cache(0) is None
    cache.set_linear_cache(1, expected + 7)
    fork.pages.extend([_Page(), _Page()])
    torch.testing.assert_close(cache.get_compression_tail(1), expected)
    torch.testing.assert_close(seed.get_linear_cache(1), expected[1:])


@pytest.mark.parametrize(("family", "prefill_length"), [("deepseek_v4", 127), ("dots3_note", 11), ("minimax", 11)])
@torch.no_grad()
def test_multitoken_prefill_and_decode_past_page_and_window_boundaries(family, prefill_length):
    from gptqmodel.models.ports.native.auto import (
        CONFIG_MAPPING,
        NativeForCausalLM,
        NativeForImageTextToText,
    )

    fixtures = Path(__file__).parent / "fixtures" / "ports" / "native_parity"
    settings = json.loads((fixtures / f"{family}.json").read_text())["config"]
    model_class = NativeForCausalLM
    if family == "deepseek_v4":
        settings["max_position_embeddings"] = 160
        settings["sliding_window"] = 5
    elif family == "dots3_note":
        settings["text_config"]["sliding_window"] = 5
        model_class = NativeForImageTextToText
    config = CONFIG_MAPPING[family](**settings)
    torch.manual_seed(731)
    model = model_class.from_config(config, attn_implementation="eager").eval()
    page_size = 3
    row = request([])
    native_cache = None
    for length in [prefill_length] + [1] * 12:
        end = row.position + length
        row.pages.extend(_Page() for _ in range((end + page_size - 1) // page_size - len(row.pages)))
        tokens = torch.randint(12, 40, (1, length))
        kwargs = {"input_ids": tokens, "attention_mask": torch.ones(1, end, dtype=torch.long), "use_cache": True}
        if row.position == 0 and family == "dots3_note":
            tokens[:, 2:4] = config.audio_token_id
            kwargs.update(input_features=torch.randn(1, 8, 16), chunk_sample_lengths=torch.tensor([64]))
        expected = model(**kwargs, cache=native_cache)
        actual = model(**kwargs, cache=_BatchCache([row], page_size))
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
        native_cache = expected.cache
        row.position = end
