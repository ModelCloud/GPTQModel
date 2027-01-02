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
from gptqmodel.models.definitions.deberta_v2 import (
    DebertaV2MaskedQModel,
    DebertaV2MultipleChoiceQModel,
    DebertaV2QModel,
    DebertaV2QuestionAnsweringQModel,
    DebertaV2SequenceQModel,
    DebertaV2TokenQModel,
)
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deberta_v2.checkpoint import checkpoint_key
from gptqmodel.models.ports.deberta_v2.modeling import (
    DebertaV2Config,
    DebertaV2ForMaskedLM,
    DebertaV2ForMultipleChoice,
    DebertaV2ForQuestionAnswering,
    DebertaV2ForSequenceClassification,
    DebertaV2ForTokenClassification,
    DebertaV2Model,
)


def test_deberta_v2_plan():
    with torch.device("meta"):
        model = DebertaV2Model(DebertaV2Config())
    plan = ModulePlan.from_tree(DebertaV2QModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.q", "attn.self.k", "attn.self.v", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, shared=True, relative=True, architecture=DebertaV2Model, **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DebertaV2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, relative_attention=relative, position_buckets=4, norm_rel_ebd="layer_norm",
        share_att_key=shared, pos_att_type=["p2c", "c2p"] if relative else None, position_biased_input=not relative,
        **settings,
    )
    reference = getattr(oracle, architecture.__name__)(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    if architecture is DebertaV2ForMultipleChoice:
        ids = torch.stack((ids, ids.flip(0), ids.roll(1, dims=1)), dim=1)
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("shared,relative", [(True, True), (False, True), (False, False)])
@torch.inference_mode()
def test_deberta_v2_features(tmp_path, shared, relative):
    reference, batch = checkpoint(tmp_path, shared, relative)
    model = DebertaV2QModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture, definition, settings", [
    (DebertaV2Model, DebertaV2QModel, {}),
    (DebertaV2ForMultipleChoice, DebertaV2MultipleChoiceQModel, {}),
    (DebertaV2ForQuestionAnswering, DebertaV2QuestionAnsweringQModel, {}),
    (DebertaV2ForMaskedLM, DebertaV2MaskedQModel, {"legacy": True}),
    (DebertaV2ForMaskedLM, DebertaV2MaskedQModel, {"legacy": False}),
    (DebertaV2ForSequenceClassification, DebertaV2SequenceQModel, {"num_labels": 3}),
    (DebertaV2ForTokenClassification, DebertaV2TokenQModel, {"num_labels": 4}),
])
def test_deberta_v2_packed(tmp_path, method, architecture, definition, settings):
    _, batch = checkpoint(tmp_path, architecture=architecture, **settings)
    prefix = "" if architecture is DebertaV2Model else "deberta."
    fields = ("last_hidden_state",) if architecture is DebertaV2Model else ("logits",)
    if architecture is DebertaV2ForQuestionAnswering:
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
    assert len(targets) == 12
    assert all(name.startswith(prefix + "encoder.layer.") for name in targets)
    with torch.inference_mode():
        before, after = wrapped(**batch), packed(**batch)
        for field in fields:
            assert torch.isfinite(after[field]).all()
            torch.testing.assert_close(after[field], before[field], atol=0, rtol=0)


@pytest.mark.parametrize("legacy", [True, False])
@torch.inference_mode()
def test_deberta_v2_masked_lm(tmp_path, legacy):
    reference, batch = checkpoint(tmp_path, architecture=DebertaV2ForMaskedLM, legacy=legacy)
    payload = {"model_type": "deberta-v2", "architectures": ["DebertaV2ForMaskedLM"]}
    assert local_model_loader_for_config(payload) is DebertaV2MaskedQModel.loader
    native = DebertaV2MaskedQModel.loader.load(tmp_path, attn_implementation="eager").eval()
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
def test_deberta_v2_sequence_classification(tmp_path, count, problem, labels):
    reference, batch = checkpoint(
        tmp_path, architecture=DebertaV2ForSequenceClassification, num_labels=count, problem_type=problem,
    )
    native = DebertaV2SequenceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    torch.testing.assert_close(native(**batch).logits, reference(**batch).logits)
    expected, actual = reference(**batch, labels=labels), native(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
def test_deberta_v2_token_classification(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=DebertaV2ForTokenClassification, num_labels=4)
    native = DebertaV2TokenQModel.loader.load(tmp_path, attn_implementation="eager").eval()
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
def test_deberta_v2_question_answering(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=DebertaV2ForQuestionAnswering)
    native = DebertaV2QuestionAnsweringQModel.loader.load(tmp_path, attn_implementation="eager").eval()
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


@torch.inference_mode()
def test_deberta_v2_multiple_choice(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=DebertaV2ForMultipleChoice, type_vocab_size=2)
    native = DebertaV2MultipleChoiceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    batch["token_type_ids"] = batch["input_ids"] % 2
    options = {"labels": torch.tensor([2, 0]), "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), native(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    smaller = {k: v[:, ::2] for k, v in batch.items()}
    embeds = native.get_input_embeddings()(smaller.pop("input_ids"))
    torch.testing.assert_close(native(inputs_embeds=embeds, **smaller).logits, expected.logits[:, ::2])
    with pytest.raises(ValueError, match="choices"):
        native(batch["input_ids"][:, 0])
