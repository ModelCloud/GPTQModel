# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.bert_decoders import ErnieDecoderQModel
from gptqmodel.models.definitions.ernie import (
    ErnieEncoderQModel,
    ErnieMaskedQModel,
    ErnieMultipleChoiceQModel,
    ErnieNextSentencePredictionQModel,
    ErnieQuestionAnsweringQModel,
    ErnieSequenceQModel,
    ErnieTokenQModel,
    ernie_definition,
)
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.ernie.modeling import (
    ErnieConfig,
    ErnieForMaskedLM,
    ErnieForMultipleChoice,
    ErnieForNextSentencePrediction,
    ErnieForQuestionAnswering,
    ErnieForSequenceClassification,
    ErnieForTokenClassification,
    ErnieModel,
)
from gptqmodel.models.ports.native.auto import MODEL_MAPPING
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_ernie_encoder_selection():
    assert ernie_definition(["ErnieForCausalLM"]) is ErnieDecoderQModel
    assert ernie_definition(["ErnieModel"]) is ErnieEncoderQModel
    assert MODEL_MAPPING["ernie"] is ErnieModel
    with pytest.raises(ValueError, match="Bidirectional"):
        ErnieModel(ErnieConfig(is_decoder=True))
    with pytest.raises(ValueError, match="two labels"):
        ErnieForQuestionAnswering(ErnieConfig(num_labels=3))


@pytest.fixture(params=[
    (ErnieModel, ErnieEncoderQModel),
    (ErnieForMaskedLM, ErnieMaskedQModel),
    (ErnieForMultipleChoice, ErnieMultipleChoiceQModel),
    (ErnieForNextSentencePrediction, ErnieNextSentencePredictionQModel),
    (ErnieForQuestionAnswering, ErnieQuestionAnsweringQModel),
    (ErnieForSequenceClassification, ErnieSequenceQModel),
    (ErnieForTokenClassification, ErnieTokenQModel),
])
def reference(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ErnieConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, use_task_id=True, attn_implementation="eager",
    )
    native, definition = request.param
    model = getattr(oracle, native.__name__)(config).eval()
    model.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path)
    return model, native, definition


def _batch(definition=None):
    if definition is ErnieMultipleChoiceQModel:
        return {k: torch.stack((v, v.flip(0), v), dim=1) for k, v in _batch().items()}
    ids = torch.tensor([[2, 6, 5, 3, 7, 3], [2, 4, 3, 8, 3, 0]])
    return {"input_ids": ids, "attention_mask": ids.ne(0).long(),
            "token_type_ids": torch.tensor([[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0]]),
            "task_type_ids": torch.tensor([[1] * 6, [2] * 6])}


@torch.inference_mode()
def test_ernie_tasks_and_bidirectional_attention(tmp_path, reference):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                             dtypes=DtypeConfig(compute=torch.float32), hub=HubConfig(offline=True), attn=EagerAttn())
    reference, native, definition = reference
    assert type(wrapper) is definition
    assert type(wrapper.model) is native
    batch = _batch(definition)
    options = {"output_attentions": True, "output_hidden_states": True}
    if definition in (ErnieSequenceQModel, ErnieMultipleChoiceQModel, ErnieNextSentencePredictionQModel):
        batch["labels"] = torch.tensor([0, 1])
    elif definition is ErnieTokenQModel:
        assert wrapper.model.ernie.pooler is None
        batch["labels"] = torch.tensor([[-100, 1, 0, -100, 1, -100], [-100, 0, -100, 1, -100, -100]])
    elif definition is ErnieQuestionAnsweringQModel:
        assert wrapper.model.ernie.pooler is None
        batch["start_positions"] = torch.tensor([[3], [8]])
        batch["end_positions"] = torch.tensor([[4], [9]])
    elif definition is ErnieMaskedQModel:
        batch["labels"] = torch.tensor([[-100, 9, -100, -100, -100, -100], [-100, -100, -100, 7, -100, -100]])
    if definition is ErnieMultipleChoiceQModel:
        shaped = wrapper.model(**batch).logits
        batch["task_type_ids"] = batch["task_type_ids"].flatten(0, 1)
        torch.testing.assert_close(shaped, wrapper.model(**batch).logits)
    expected = reference(**batch, **options)
    actual = wrapper.model(**batch, **options)
    torch.testing.assert_close(dict(actual), dict(expected))
    assert actual.attentions[0][0, 0, 0, -1] > 0
    embeds = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    output = wrapper.model(**batch, inputs_embeds=embeds, return_dict=False)
    torch.testing.assert_close(output, reference(**batch, inputs_embeds=embeds, return_dict=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ernie_encoder_reload(tmp_path, reference, method):
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "hub": HubConfig(offline=True)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    reference, native, definition = reference
    batch = _batch(definition)
    wrapper.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed) is definition
    assert type(packed.model) is native
    if definition is ErnieMaskedQModel:
        decoder = packed.model.get_output_embeddings()
        assert decoder.weight is packed.model.get_input_embeddings().weight
        assert decoder.bias is packed.model.cls.predictions.bias
    prefix = "" if definition is ErnieEncoderQModel else "ernie."
    leaves = ("attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
              "intermediate.up", "output.down")
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in leaves}
    assert {k for k, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == targets
    state = packed.model.state_dict()
    for key, value in reference.state_dict().items():
        name = checkpoint_key(key)
        if name.rpartition(".")[0] not in targets:
            torch.testing.assert_close(state[name], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(dict(packed(**batch)), dict(wrapper(**batch)), atol=0, rtol=0)


@pytest.mark.parametrize("labels", [torch.tensor([0.25, -0.4]), torch.tensor([[1., 0., 1.], [1., 1., 0.]])])
def test_ernie_sequence_loss(labels):
    config = ErnieConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        intermediate_size=64, num_labels=1 if labels.ndim == 1 else 3, classifier_dropout=0.0,
    )
    model = ErnieForSequenceClassification(config).eval()
    assert model.dropout.p == 0
    output = model(**_batch(), labels=labels)
    if labels.ndim == 1:
        expected = torch.nn.functional.mse_loss(output.logits.squeeze(-1), labels)
    else:
        expected = torch.nn.functional.binary_cross_entropy_with_logits(output.logits, labels)
    torch.testing.assert_close(output.loss, expected)
