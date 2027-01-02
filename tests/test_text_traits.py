# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel_torch.media_config import ConditionalInputTraits
from gptqmodel_torch.text_traits import PAGED_TEXT, StateLayout, TextTraits


class Example:
    config = SimpleNamespace(model_type="rwkv", architectures=["BertForSequenceClassification"])

    def forward(self, input_ids, cache, attention_mask):
        return SimpleNamespace(logits=input_ids.float().clone(), mask=attention_mask, cache=cache)


@pytest.mark.parametrize("name", ["Renamed", "ExampleForSequenceClassification"])
def test_combined_traits_ignore_checkpoint_and_class_names(name):
    traits = TextTraits(full_prefill=True, query_only_mask=True)
    cls = type(name, (Example,), {
        "text_traits": traits, "conditional_input_traits": ConditionalInputTraits(suppress_token_ids=(1,)),
    })
    model = cls()
    adapter = resolve_dispatch_model(model, forward=model.forward)
    model.config = SimpleNamespace(model_type="blt")
    cache = object()
    out = adapter(torch.tensor([[3, 4]]), cache=cache, attention_mask=torch.tensor([[0, 1, 1]]))
    assert adapter.full_prefill and not adapter.replay_prefix
    assert out.mask.tolist() == [[1, 1]] and out.cache is cache
    assert out.logits.tolist() == [[3.0, -float("inf")]]


def test_declaration_controls_dispatch_even_when_identity_is_identical():
    model = Example()
    assert resolve_dispatch_model(model) is None
    model.text_traits = PAGED_TEXT
    assert not resolve_dispatch_model(model).full_prefill
    model.text_traits = TextTraits(full_prefill=True)
    assert resolve_dispatch_model(model).full_prefill
    model.text_traits = "paged"
    with pytest.raises(TypeError):
        resolve_dispatch_model(model)


@pytest.mark.parametrize("options", [
    {"full_prefill": True, "paged_prompt_chunks": True},
    {"scheduler_mask": True, "query_only_mask": True},
    {"state": StateLayout.TENSOR_LIST},
    {"replay_prefix": True, "device_paged_decode": True},
    {"state": StateLayout.REQUEST_CACHE, "track_ntk_alpha": True},
    {"independent_prefix_replay": True},
    {"prompt_length": 4, "track_ntk_alpha": True},
])
def test_conflicting_contracts_fail_before_forward(options):
    with pytest.raises(ValueError):
        TextTraits(**options)


@pytest.mark.parametrize("query_only", [False, True])
@pytest.mark.parametrize("layout", ["paged", "request", "prefix", "separate_prefix"])
def test_cache_paths_preserve_mask_and_forward_options(layout, query_only):
    model = Example()
    model.config = SimpleNamespace(return_dict=False)
    model.text_traits = TextTraits(
        state=StateLayout.REQUEST_CACHE if layout == "request" else StateLayout.PAGED,
        prompt_length=2 if layout.endswith("prefix") else 0,
        separate_prefix=layout == "separate_prefix",
        query_only_mask=query_only,
        full_prefill=True,
    )
    seen = []

    def forward(input_ids, cache, attention_mask, position_ids=None, return_dict=False, use_cache=False):
        assert return_dict and use_cache
        seen.append((attention_mask, position_ids))
        return SimpleNamespace(logits=input_ids, cache=input_ids)

    model.forward = forward
    adapter = resolve_dispatch_model(model, forward=forward)
    requests = [SimpleNamespace(model_state={}) for _ in range(2)]
    ids = torch.tensor([[1], [2]])
    mask = torch.tensor([[1, 0], [0, 1]])
    output = adapter(
        ids, cache=SimpleNamespace(requests=requests, get_seq_length=lambda: 0),
        attention_mask=mask, position_ids=ids, use_cache=True, ignored=True,
    )
    assert len(seen) == (2 if layout == "request" else 1)
    torch.testing.assert_close(torch.cat([m for m, _ in seen]), mask[:, -1:] if query_only else mask)
    torch.testing.assert_close(torch.cat([p for _, p in seen]), ids)
    torch.testing.assert_close(output.logits, ids)
