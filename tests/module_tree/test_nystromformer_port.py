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
from gptqmodel.models.definitions.nystromformer import (
    NystromformerMaskedQModel,
    NystromformerMultipleChoiceQModel,
    NystromformerQModel,
    NystromformerQuestionAnsweringQModel,
    NystromformerSequenceQModel,
    NystromformerTokenQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.nystromformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.nystromformer.modeling import (
    NystromformerConfig,
    NystromformerForMaskedLM,
    NystromformerForMultipleChoice,
    NystromformerForQuestionAnswering,
    NystromformerForSequenceClassification,
    NystromformerForTokenClassification,
    NystromformerModel,
)


def test_nystromformer_plan():
    with pytest.raises(ValueError, match="full attention"):
        NystromformerModel(NystromformerConfig(num_landmarks=8))
    with torch.device("meta"):
        model = NystromformerModel(NystromformerConfig())
    plan = ModulePlan.from_tree(NystromformerQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.q", "attn.self.k", "attn.self.v", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, kernel=3, architecture=NystromformerModel, **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.NystromformerConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, conv_kernel_size=kernel, pad_token_id=0, attn_implementation="eager", **settings,
    )
    reference = getattr(oracle, architecture.__name__)(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    if architecture is NystromformerForMultipleChoice:
        ids = torch.stack((ids, ids.flip(0), ids.roll(1, dims=1)), dim=1)
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("kernel", [1, 3])
@torch.inference_mode()
def test_nystromformer_features(tmp_path, kernel):
    reference, batch = checkpoint(tmp_path, kernel)
    model = NystromformerQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture, definition", [
    (NystromformerModel, NystromformerQModel),
    (NystromformerForMaskedLM, NystromformerMaskedQModel),
    (NystromformerForMultipleChoice, NystromformerMultipleChoiceQModel),
    (NystromformerForQuestionAnswering, NystromformerQuestionAnsweringQModel),
    (NystromformerForSequenceClassification, NystromformerSequenceQModel),
    (NystromformerForTokenClassification, NystromformerTokenQModel),
])
def test_nystromformer_packed(tmp_path, method, architecture, definition):
    _, batch = checkpoint(tmp_path, architecture=architecture)
    prefix = "" if architecture is NystromformerModel else "nystromformer."
    fields = ("last_hidden_state",) if architecture is NystromformerModel else ("logits",)
    if architecture is NystromformerForQuestionAnswering:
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
    if architecture is NystromformerForMaskedLM:
        assert packed.model.get_output_embeddings().bias is packed.model.cls.predictions.bias
        assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith(prefix + "encoder.layer.") for name in targets)
    with torch.inference_mode():
        before, after = wrapped(**batch), packed(**batch)
        for field in fields:
            assert torch.isfinite(after[field]).all()
            torch.testing.assert_close(after[field], before[field], atol=0, rtol=0)


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_nystromformer_masked_lm(tmp_path, tied):
    reference, batch = checkpoint(tmp_path, architecture=NystromformerForMaskedLM, tie_word_embeddings=tied)
    model = NystromformerMaskedQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) == tied
    assert model.get_output_embeddings().bias is model.cls.predictions.bias
    labels = batch["input_ids"].masked_fill(batch["input_ids"].ne(5), -100)
    batch["input_ids"].masked_fill_(labels.ne(-100), 4)
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("count, labels", [
    (1, torch.tensor([0.2, -0.5])),
    (3, torch.tensor([1, 2])),
    (2, torch.tensor([[1.0, 1.0], [0.0, 1.0]])),
])
@torch.inference_mode()
def test_nystromformer_sequence_classification(tmp_path, count, labels):
    reference, batch = checkpoint(
        tmp_path, architecture=NystromformerForSequenceClassification, num_labels=count, hidden_act="relu",
    )
    model = NystromformerSequenceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@torch.inference_mode()
def test_nystromformer_token_classification(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=NystromformerForTokenClassification, num_labels=5)
    native = NystromformerTokenQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    labels = (batch["input_ids"] % 5).masked_fill(batch["attention_mask"] == 0, -100)
    batch["token_type_ids"] = batch["input_ids"] % 2
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), native(**batch, **options)
    assert actual.logits.shape == (*labels.shape, 5)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = native.get_input_embeddings()(batch.pop("input_ids"))
    result = native(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result[0], expected.logits)


@torch.inference_mode()
def test_nystromformer_question_answering(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=NystromformerForQuestionAnswering)
    native = NystromformerQuestionAnsweringQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    batch["token_type_ids"] = batch["input_ids"] % 2
    options = {
        "start_positions": torch.tensor([[1], [9]]), "end_positions": torch.tensor([[2], [9]]),
        "output_hidden_states": True, "output_attentions": True,
    }
    expected, actual = reference(**batch, **options), native(**batch, **options)
    for key in ("start_logits", "end_logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = native.get_input_embeddings()(batch.pop("input_ids"))
    result = native(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.start_logits, expected.end_logits))


@torch.inference_mode()
def test_nystromformer_multiple_choice(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture=NystromformerForMultipleChoice)
    native = NystromformerMultipleChoiceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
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
