# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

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
from gptqmodel.models.definitions.distilbert import DistilBertQModel, distilbert_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.distilbert.checkpoint import checkpoint_key
from gptqmodel.models.ports.distilbert.modeling import DistilBertConfig, DistilBertModel
from gptqmodel.models.ports.native.auto import NativeModel


def test_distilbert_plan():
    assert distilbert_definition(["DistilBertModel"]) is DistilBertQModel
    with pytest.raises(ValueError, match="Unsupported"):
        distilbert_definition(["DistilBertForCausalLM"])
    with pytest.raises(ValueError, match="bidirectional"):
        DistilBertModel(DistilBertConfig(is_decoder=True))
    with torch.device("meta"):
        model = DistilBertModel(DistilBertConfig())
    assert len(model.state_dict()) == 100
    plan = ModulePlan.from_tree(DistilBertQModel.module_tree)
    for layer in model.transformer.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
            "intermediate.up", "output.down",
        }


@pytest.fixture
def checkpoint(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DistilBertConfig(
        vocab_size=32, dim=32, hidden_dim=64, n_layers=2, n_heads=4, max_position_embeddings=32,
        attn_implementation="eager",
    )
    reference = oracle.DistilBertModel(config).eval()
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 6, 3], [2, 5, 3, 0]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@torch.inference_mode()
def test_distilbert_features(tmp_path, checkpoint):
    reference, batch = checkpoint
    model = DistilBertQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    sdpa = NativeModel.load(tmp_path, attn_implementation="sdpa").eval()
    torch.testing.assert_close(sdpa(**batch).last_hidden_state, expected.last_hidden_state)
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], expected.last_hidden_state)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_distilbert_packed(tmp_path, checkpoint, method):
    reference, batch = checkpoint
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, DistilBertQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, DistilBertModel)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith("transformer.layer.") for name in targets)
    for key, value in reference.embeddings.state_dict().items():
        torch.testing.assert_close(packed.model.state_dict()[checkpoint_key("embeddings." + key)], value.bfloat16())
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).last_hidden_state, wrapped(**batch).last_hidden_state, atol=0, rtol=0)
