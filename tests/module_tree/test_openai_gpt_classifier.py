# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.ports.openai_gpt import OpenAIGPTConfig, OpenAIGPTForSequenceClassification
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.test_openai_gpt_local_port import _local_state_from_reference, _options
from tests.tiny_tokenizer import write_tiny_tokenizer


def _inputs():
    ids = torch.tensor([[6, 3, 5, 0, 0], [0, 0, 7, 9, 4], [8, 11, 7, 9, 4]])
    return {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@torch.inference_mode()
def test_openai_gpt_classifier_pooling():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(_options(), num_labels=3, pad_token_id=0)
    oracle = reference.OpenAIGPTForSequenceClassification(reference.OpenAIGPTConfig(**options)).eval()
    model = OpenAIGPTForSequenceClassification(OpenAIGPTConfig(**options)).eval()
    model.load_state_dict(_local_state_from_reference(oracle))
    inputs = dict(_inputs(), labels=torch.tensor([2, 0, 1]), output_hidden_states=True)
    actual = model(**inputs)
    expected = oracle(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    model.config.pad_token_id = None
    with pytest.raises(ValueError, match="padding token"):
        model(**inputs)
    torch.testing.assert_close(model(inputs["input_ids"][-1:]).logits, expected.logits[-1:])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_openai_gpt_classifier_offline_reload(tmp_path, method):
    source = tmp_path / "source"
    model = OpenAIGPTForSequenceClassification(OpenAIGPTConfig(**_options(), num_labels=3, pad_token_id=0)).eval()
    state = model.state_dict()
    state["transformer.h.0.attn.c_attn.weight"] = state.pop("transformer.h.0.self_attn.fused_qkv.weight")
    model.save(source, state_dict=state)
    write_tiny_tokenizer(source)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    recipe = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(source, quantization=recipe, **options)
    inputs = _inputs()
    rows = [{name: value[i:i + 1] for name, value in inputs.items()} for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapper.save(packed)
    restored = GPTQModel.load(packed, placement=cpu, **options)
    assert type(restored.model) is OpenAIGPTForSequenceClassification
    assert {name for name, layer in restored.model.named_modules() if isinstance(layer, BaseQuantLinear)} == {
        f"transformer.h.0.{leaf}" for leaf in ("self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down")
    }
    torch.testing.assert_close(restored.model.score.weight, model.score.weight.bfloat16(), rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(**inputs).logits, wrapper.model(**inputs).logits, rtol=0, atol=0)
