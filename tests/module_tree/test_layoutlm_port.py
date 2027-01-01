# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.layoutlm import LayoutLMQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.layoutlm.configuration import LayoutLMConfig
from gptqmodel.models.ports.layoutlm.modeling import (
    LayoutLMForMaskedLM,
    LayoutLMForQuestionAnswering,
    LayoutLMForSequenceClassification,
    LayoutLMForTokenClassification,
    LayoutLMModel,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


TINY = {"vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_hidden_layers": 2}
TARGETS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
           "intermediate.up", "output.down"}


def test_layoutlm_release():
    config = LayoutLMConfig.load(Path(__file__).parents[1] / "fixtures/ports/layoutlm")
    with torch.device("meta"):
        model = LayoutLMModel(config)
    assert len(model.state_dict()) == 203
    assert len(model.layoutlm.encoder.layer) == 12
    assert model.layoutlm.embeddings.h_position_embeddings.weight.shape == (1024, 768)
    plan = ModulePlan.from_tree(LayoutLMQModel.module_tree)
    for layer in model.layoutlm.encoder.layer:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"attention.output.LayerNorm", "output.LayerNorm"}


def _row(index):
    return {
        "input_ids": torch.tensor([[1, index, 2, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "bbox": torch.tensor([[[0, 0, 0, 0], [5, index, 123, 80], [1000] * 4, [0] * 4]]),
    }


def test_layoutlm_boxes_and_positions():
    import transformers

    ref = transformers.LayoutLMModel(transformers.LayoutLMConfig(**TINY, attn_implementation="eager")).eval()
    native = LayoutLMModel(LayoutLMConfig(**TINY, attn_implementation="eager")).eval()
    key = LayoutLMQModel.checkpoint_key_for_load
    native.load_state_dict({key(f"layoutlm.{name}"): weight for name, weight in ref.state_dict().items()})
    row = _row(3)
    row["token_type_ids"] = torch.tensor([[0, 1, 1, 0]])
    row["position_ids"] = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        actual = native(**row)
        expected = ref(**row)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
        plain = native(**dict(row, bbox=None))
        assert not torch.allclose(actual.last_hidden_state, plain.last_hidden_state)
        zero = native(**dict(row, bbox=torch.zeros_like(row["bbox"])))
        torch.testing.assert_close(plain.last_hidden_state, zero.last_hidden_state)
        for bad in (torch.zeros(1, 4, 3), torch.tensor([5, 0, 4, 8]).expand(1, 4, 4), row["bbox"] + 24):
            with pytest.raises(ValueError, match="bbox"):
                native(**dict(row, bbox=bad))
    with pytest.raises(ValueError, match="base document"):
        LayoutLMConfig(architectures=["LayoutLMForMultipleChoice"])


def test_layoutlm_masked_tokens():
    import transformers

    from gptqmodel.models.definitions.layoutlm import LayoutLMMaskedQModel

    config = dict(TINY, architectures=["LayoutLMForMaskedLM"], attn_implementation="eager")
    ref = transformers.LayoutLMForMaskedLM(transformers.LayoutLMConfig(**config)).eval()
    native = LayoutLMForMaskedLM(LayoutLMConfig(**config)).eval()
    key = LayoutLMMaskedQModel.checkpoint_key_for_load
    native.load_state_dict({key(name): weight for name, weight in ref.state_dict().items()})
    row = dict(_row(3), labels=torch.tensor([[-100, 7, -100, -100]]))
    with torch.inference_mode():
        actual = native(**row)
        expected = ref(**row)
        torch.testing.assert_close(actual.logits, expected.logits)
        torch.testing.assert_close(actual.loss, expected.loss)
        assert not torch.equal(actual.logits, native(**dict(row, bbox=None)).logits)


def test_layoutlm_document_classification():
    import transformers

    config = dict(TINY, architectures=["LayoutLMForSequenceClassification"], num_labels=19, attn_implementation="eager")
    native_config = LayoutLMConfig(**config)
    native = LayoutLMForSequenceClassification(native_config).eval()
    ref = transformers.LayoutLMForSequenceClassification(transformers.LayoutLMConfig(**config)).eval()
    key = LayoutLMQModel.checkpoint_key_for_load
    native.load_state_dict({key(name): weight for name, weight in ref.state_dict().items()})
    row = {name: torch.cat([value, _row(6)[name]]) for name, value in _row(3).items()}
    with torch.inference_mode():
        actual = native(**row).logits
        assert actual.shape == (2, 19)
        torch.testing.assert_close(actual, ref(**row).logits)
        assert not torch.equal(actual, native(**dict(row, bbox=None)).logits)


def test_layoutlm_token_classification():
    import transformers

    config = dict(TINY, num_labels=13, attn_implementation="eager")
    ref = transformers.LayoutLMForTokenClassification(transformers.LayoutLMConfig(**config)).eval()
    native = LayoutLMForTokenClassification(LayoutLMConfig(**config)).eval()
    key = LayoutLMQModel.checkpoint_key_for_load
    native.load_state_dict({key(name): weight for name, weight in ref.state_dict().items()})
    row = _row(3)
    row["token_type_ids"] = torch.tensor([[0, 1, 1, 0]])
    with torch.inference_mode():
        actual = native(**row).logits
        assert actual.shape == (1, 4, 13)
        torch.testing.assert_close(actual, ref(**row).logits)
        assert not torch.equal(actual, native(**dict(row, bbox=None)).logits)


def test_layoutlm_document_qa():
    import transformers

    config = dict(TINY, type_vocab_size=1, pad_token_id=1, attn_implementation="eager")
    ref = transformers.LayoutLMForQuestionAnswering(transformers.LayoutLMConfig(**config)).eval()
    native = LayoutLMForQuestionAnswering(LayoutLMConfig(**config)).eval()
    key = LayoutLMQModel.checkpoint_key_for_load
    native.load_state_dict({key(name): weight for name, weight in ref.state_dict().items()})
    row = _row(3)
    with torch.inference_mode():
        actual = native(**row)
        expected = ref(**row)
        torch.testing.assert_close(actual.start_logits, expected.start_logits)
        torch.testing.assert_close(actual.end_logits, expected.end_logits)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_class", [
    LayoutLMModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForTokenClassification, LayoutLMForSequenceClassification,
])
def test_layoutlm_reload(tmp_path, recipe, model_class):
    token_classifier = model_class is LayoutLMForTokenClassification
    labels = {LayoutLMForTokenClassification: 13, LayoutLMForSequenceClassification: 19}
    native = model_class(LayoutLMConfig(**TINY, num_labels=labels.get(model_class, 2))).eval()
    state = native.state_dict()
    state["layoutlm.embeddings.word_embeddings.weight"] = state.pop("layoutlm.embeddings.token_embedding.weight")
    native.save(tmp_path, state_dict=state)
    (tmp_path / "vocab.txt").write_text("[PAD]\n[CLS]\n[SEP]\n[UNK]\n[MASK]\ntotal\n")
    provider = "LayoutLMTokenizer" if token_classifier else "BertTokenizer"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": provider}))
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH,
               "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [_row(i) for i in range(5, 9)]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"layoutlm.encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        actual = packed.model(**rows[0])
        expected = loaded.model(**rows[0])
        fields = {
            LayoutLMForQuestionAnswering: ("start_logits", "end_logits"),
            LayoutLMForMaskedLM: ("logits",),
            LayoutLMModel: ("last_hidden_state",),
            LayoutLMForTokenClassification: ("logits",),
            LayoutLMForSequenceClassification: ("logits",),
        }[model_class]
        if model_class in (LayoutLMForTokenClassification, LayoutLMForSequenceClassification):
            assert loaded.tokenizer("total")["input_ids"] == packed.tokenizer("total")["input_ids"] == [1, 5, 2]
            assert actual.logits.shape == ((1, 4, 13) if token_classifier else (1, 19))
            torch.testing.assert_close(packed.model.classifier.state_dict(), native.classifier.bfloat16().state_dict())
        if model_class is LayoutLMForSequenceClassification:
            torch.testing.assert_close(packed.model.layoutlm.pooler.state_dict(), native.layoutlm.pooler.bfloat16().state_dict())
        if model_class is LayoutLMForMaskedLM:
            assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
            torch.testing.assert_close(packed.model.lm_head.state_dict(), native.lm_head.bfloat16().state_dict())
        for field in fields:
            assert actual[field].isfinite().all()
            torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
        if model_class is LayoutLMForQuestionAnswering:
            torch.testing.assert_close(packed.model.qa_outputs.weight, native.qa_outputs.weight.bfloat16())
        torch.testing.assert_close(packed.model.get_input_embeddings().weight, native.get_input_embeddings().weight.bfloat16())
        torch.testing.assert_close(packed.model.layoutlm.embeddings.w_position_embeddings.weight,
                                   native.layoutlm.embeddings.w_position_embeddings.weight.bfloat16())
