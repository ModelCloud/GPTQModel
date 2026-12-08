# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots 3 Note AWQ: every reader of the attention input norm is folded with it.

Dots attention reads the ``input_layernorm`` output in ``q_a_proj``,
``kv_a_proj_with_mqa``, the per-head sigmoid gate ``g_proj`` and, on indexed
layers, the DSA indexer's ``wk`` and ``weights_proj``. Folding the norm scale
into only some of them changes the model output.
"""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.dots3_note import Dots3NoteQModel
from gptqmodel.models.ports.native.dots3_note.configuration_dots3_note import Dots3NoteTextConfig
from gptqmodel.models.ports.native.dots3_note.modeling_dots3_note import Dots3NoteForCausalLM


FIXTURE = Path(__file__).parents[1] / "fixtures/ports/native_parity/dots3_note.json"


def _tiny_dense_model():
    text = dict(json.loads(FIXTURE.read_text())["config"]["text_config"])
    # Dense MLPs keep this test on the attention fold; layer 0 is indexed, layer 1 sliding.
    text["mlp_layer_types"] = ["dense", "dense"]
    assert text["layer_types"] == ["indexed_attention", "sliding_attention"]
    torch.manual_seed(0)
    return Dots3NoteForCausalLM._from_config(Dots3NoteTextConfig(**text), attn_implementation="eager").eval()


def _native_norm_readers(model, layer, forward):
    """Names of the layer's linears whose native input is exactly the input_layernorm output."""

    captured, inputs, handles = {}, {}, []
    handles.append(layer.input_layernorm.register_forward_hook(lambda m, a, out: captured.update(norm=out)))
    for name, module in layer.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_pre_hook(lambda m, a, n=name: inputs.update({n: a[0]})))
    try:
        with torch.inference_mode():
            forward()
    finally:
        for handle in handles:
            handle.remove()
    return {name for name, value in inputs.items() if torch.equal(value, captured["norm"])}


@pytest.mark.parametrize("index", [0, 1], ids=["indexed_attention", "sliding_attention"])
def test_awq_input_layernorm_fold_covers_every_native_reader(index):
    from awq_neutrality import assert_awq_folds_neutral

    model = _tiny_dense_model()
    layer = model.model.layers[index]
    ids = torch.tensor([[1, 7, 4, 11, 3, 9, 5, 2, 8, 6, 12, 13]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    readers = _native_norm_readers(model, layer, forward)
    expected = {"self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.g_proj"}
    if index == 0:
        expected |= {"self_attn.indexer.wk", "self_attn.indexer.weights_proj"}
    assert readers == expected

    checked = assert_awq_folds_neutral(Dots3NoteQModel, model, layer, forward)
    folded = [set(targets) | set(consumers) for source, targets, consumers in checked if source == "input_layernorm"]
    assert folded == [readers]
