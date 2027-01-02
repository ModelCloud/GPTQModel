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
from gptqmodel.models.definitions.mobilebert import (
    MobileBertMaskedQModel,
    MobileBertMultipleChoiceQModel,
    MobileBertQModel,
    MobileBertQuestionAnsweringQModel,
    MobileBertSequenceQModel,
    MobileBertTokenQModel,
    mobilebert_definition,
)
from gptqmodel.models.ports.mobilebert.modeling import (
    MobileBertForMaskedLM,
    MobileBertForMultipleChoice,
    MobileBertForQuestionAnswering,
    MobileBertForSequenceClassification,
    MobileBertForTokenClassification,
    MobileBertModel,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_mobilebert_selection():
    assert mobilebert_definition(["MobileBertModel"]) is MobileBertQModel
    with pytest.raises(ValueError, match="Unsupported"):
        mobilebert_definition(["Unknown"])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("native,definition", [
    (MobileBertModel, MobileBertQModel),
    (MobileBertForMaskedLM, MobileBertMaskedQModel),
    (MobileBertForMultipleChoice, MobileBertMultipleChoiceQModel),
    (MobileBertForQuestionAnswering, MobileBertQuestionAnsweringQModel),
    (MobileBertForSequenceClassification, MobileBertSequenceQModel),
    (MobileBertForTokenClassification, MobileBertTokenQModel),
])
def test_mobilebert_reload(tmp_path, method, native, definition):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.MobileBertConfig(
        vocab_size=64, hidden_size=32, embedding_size=16, intra_bottleneck_size=16,
        num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=32,
        num_feedforward_networks=2, classifier_activation=True, attn_implementation="eager",
    )
    reference = getattr(oracle, native.__name__)(config).eval()
    reference.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path)
    cpu = PlacementConfig(device="cpu")
    ids = torch.tensor([[2, 6, 5, 3, 7, 3], [2, 4, 3, 8, 3, 0]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "token_type_ids": torch.tensor([[0, 0, 0, 1, 1, 1]] * 2)}
    if native is MobileBertForMultipleChoice:
        batch = {k: torch.stack((v, v.flip(0), v), dim=1) for k, v in batch.items()}
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn()}
    dense = GPTQModel.load(tmp_path, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **options)
    assert type(dense.model) is native
    with torch.no_grad():
        flags = {"output_attentions": True, "output_hidden_states": True}
        if native is MobileBertForMaskedLM:
            flags["labels"] = ids.masked_fill(ids.ne(3), -100)
        elif native is MobileBertForQuestionAnswering:
            assert dense.model.mobilebert.pooler is None
            flags["start_positions"] = torch.tensor([[2], [8]])
            flags["end_positions"] = torch.tensor([[4], [9]])
        elif native in (MobileBertForSequenceClassification, MobileBertForMultipleChoice):
            flags["labels"] = torch.tensor([0, 1])
        elif native is MobileBertForTokenClassification:
            assert dense.model.mobilebert.pooler is None
            flags["labels"] = ids.remainder(2).masked_fill(ids.le(3), -100)
        torch.testing.assert_close(dict(dense.model(**batch, **flags)), dict(reference(**batch, **flags)))
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    options["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    wrapper.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed) is definition
    prefix = "" if native is MobileBertModel else "mobilebert."
    if native is MobileBertForMaskedLM:
        head = packed.model.cls.predictions
        assert head.decoder.weight is packed.model.get_input_embeddings().weight
        assert head.decoder.bias is head.bias
        torch.testing.assert_close(head.dense.weight, reference.cls.predictions.dense.weight.bfloat16(), rtol=0, atol=0)
    elif native is MobileBertForQuestionAnswering:
        for name, value in reference.qa_outputs.state_dict().items():
            torch.testing.assert_close(packed.model.qa_outputs.state_dict()[name], value.bfloat16(), atol=0, rtol=0)
    elif native in (MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertForMultipleChoice):
        for name, value in reference.classifier.state_dict().items():
            torch.testing.assert_close(packed.model.classifier.state_dict()[name], value.bfloat16(), atol=0, rtol=0)
    leaves = (
        "bottleneck.input.dense", "bottleneck.attention.dense", "attention.self.q", "attention.self.k",
        "attention.self.v", "attention.output.out", "ffn.0.intermediate.up", "ffn.0.output.down",
        "intermediate.up", "output.down", "output.bottleneck.dense",
    )
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in leaves}
    assert {k for k, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == targets
    with torch.inference_mode():
        torch.testing.assert_close(dict(packed(**batch)), dict(wrapper(**batch)), atol=0, rtol=0)
