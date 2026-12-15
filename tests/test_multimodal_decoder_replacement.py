# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multimodal wrappers replace the registered decoder used by forward."""

from copy import deepcopy

import pytest
import torch
from test_locateanything_cleanroom_fixtures import load


def _openvla(llm):
    pytest.importorskip("timm")
    from test_openvla_local_port import _model

    return _model(llm=llm)


def _kimi_k3():
    from test_kimi_k3_local_port import KimiK3ForConditionalGeneration, tiny_k3

    return KimiK3ForConditionalGeneration(tiny_k3(mode="mla")).eval()


@pytest.fixture(params=[
    "qwen2_gqa", "qwen3_bias", "kimi_k3", "llama2-7b-pure", "mistral-v0.1-7b-pure", "phi-2-3b",
])
def model(request):
    name = request.param
    if name == "kimi_k3":
        return _kimi_k3()
    if name.startswith("qwen"):
        return load(name, "eager")
    return _openvla(name)


@torch.no_grad()
def test_set_decoder_replaces_registered_decoder_used_by_forward(model):
    input_ids = torch.tensor([[1, 4, 7]])
    original_logits = model(input_ids=input_ids, use_cache=False).logits
    original = model.get_decoder()
    replacement = deepcopy(original)
    replacement.token_embedding.weight.zero_()

    model.set_decoder(replacement)

    assert model.get_decoder() is replacement, "decoder accessor still returns the old module"
    assert model.get_submodule("language_model.model") is replacement
    replacement_logits = model(input_ids=input_ids, use_cache=False).logits
    assert not torch.allclose(replacement_logits, original_logits)

    model.set_decoder(original)
    torch.testing.assert_close(model(input_ids=input_ids, use_cache=False).logits, original_logits)
