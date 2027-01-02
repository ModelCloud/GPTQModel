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
from gptqmodel.models.definitions.deberta import (
    DebertaMaskedQModel,
    DebertaQModel,
    DebertaQuestionAnsweringQModel,
    DebertaSequenceQModel,
    DebertaTokenQModel,
)
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deberta.modeling import (
    DebertaConfig,
    DebertaForMaskedLM,
    DebertaForQuestionAnswering,
    DebertaForSequenceClassification,
    DebertaForTokenClassification,
    DebertaModel,
)
from gptqmodel.models.ports.deberta_v2.checkpoint import checkpoint_key


def test_deberta_plan():
    with torch.device("meta"):
        model = DebertaModel(DebertaConfig())
    plan = ModulePlan.from_tree(DebertaQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict() if key.endswith(".weight")}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.in_proj", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, relative=True, architecture=DebertaModel, **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DebertaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, relative_attention=relative,
        pos_att_type=["p2c", "c2p"] if relative else None, position_biased_input=not relative,
        **settings,
    )
    reference = getattr(oracle, architecture.__name__)(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("relative", [True, False])
@torch.inference_mode()
def test_deberta_features(tmp_path, relative):
    reference, batch = checkpoint(tmp_path, relative)
    model = DebertaQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture, definition, settings", [
    (DebertaModel, DebertaQModel, {}),
    (DebertaForQuestionAnswering, DebertaQuestionAnsweringQModel, {}),
    (DebertaForSequenceClassification, DebertaSequenceQModel, {"num_labels": 3}),
    (DebertaForTokenClassification, DebertaTokenQModel, {"num_labels": 4}),
    (DebertaForMaskedLM, DebertaMaskedQModel, {"legacy": True}),
    (DebertaForMaskedLM, DebertaMaskedQModel, {"legacy": False}),
])
def test_deberta_packed(tmp_path, method, architecture, definition, settings):
    _, batch = checkpoint(tmp_path, architecture=architecture, **settings)
    prefix = "" if architecture is DebertaModel else "deberta."
    fields = ("last_hidden_state",) if architecture is DebertaModel else ("logits",)
    if architecture is DebertaForQuestionAnswering:
        fields = ("start_logits", "end_logits")
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is definition
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is architecture
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 8
    assert all(name.startswith(prefix + "encoder.layer.") for name in targets)
    with torch.inference_mode():
        before, after = wrapped(**batch), packed(**batch)
        for field in fields:
            assert torch.isfinite(after[field]).all()
            torch.testing.assert_close(after[field], before[field], atol=0, rtol=0)


@pytest.mark.parametrize("legacy", [True, False])
@torch.inference_mode()
def test_deberta_masked_lm(tmp_path, legacy):
    reference, batch = checkpoint(tmp_path, architecture=DebertaForMaskedLM, legacy=legacy)
    payload = {"model_type": "deberta", "architectures": ["DebertaForMaskedLM"]}
    assert local_model_loader_for_config(payload) is DebertaMaskedQModel.loader
    native = DebertaMaskedQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    if legacy:
        assert native.get_output_embeddings().weight is native.get_input_embeddings().weight
        assert native.cls.predictions.decoder.bias is native.cls.predictions.bias
    labels = batch["input_ids"].masked_fill(batch["input_ids"].ne(5), -100)
    batch["input_ids"].masked_fill_(labels.ne(-100), 4)
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), native(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("count, problem, labels", [
    (1, None, torch.tensor([0.4, -0.1])),
    (3, None, torch.tensor([2, -1])),
    (3, None, torch.tensor([[0.5, 0.2, 0.3], [0.0, 1.0, 0.0]])),
    (2, "multi_label_classification", torch.tensor([[1.0, 1.0], [0.0, 1.0]])),
])
@torch.inference_mode()
def test_deberta_sequence_classification(tmp_path, count, problem, labels):
    reference, batch = checkpoint(
        tmp_path, architecture=DebertaForSequenceClassification, num_labels=count, problem_type=problem,
    )
    native = DebertaSequenceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    torch.testing.assert_close(native(**batch).logits, reference(**batch).logits)
    expected, actual = reference(**batch, labels=labels), native(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
def test_deberta_token_classification(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=DebertaForTokenClassification, num_labels=4)
    native = DebertaTokenQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    labels = (batch["input_ids"] % 4).masked_fill(batch["attention_mask"] == 0, -100)
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), native(**batch, **options)
    assert actual.logits.shape == (*labels.shape, 4)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = native.get_input_embeddings()(batch["input_ids"])
    result = native(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], expected.logits)


@torch.inference_mode()
def test_deberta_question_answering(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=DebertaForQuestionAnswering)
    native = DebertaQuestionAnsweringQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    options = {
        "start_positions": torch.tensor([[1], [12]]), "end_positions": torch.tensor([[3], [12]]),
        "output_hidden_states": True, "output_attentions": True,
    }
    expected, actual = reference(**batch, **options), native(**batch, **options)
    for key in ("start_logits", "end_logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = native.get_input_embeddings()(batch["input_ids"])
    result = native(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result, (expected.start_logits, expected.end_logits))
