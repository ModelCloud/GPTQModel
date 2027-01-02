# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file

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
from gptqmodel.models.definitions.bert import BertNSPQModel, bert_definition
from gptqmodel.models.definitions.bert_decoders import BertDecoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.bert.modeling import BertConfig, BertForNextSentencePrediction


_PROJECTIONS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
                "intermediate.up", "output.down"}


def test_bert_nsp_plan():
    assert bert_definition(["BertLMHeadModel"]) is BertDecoderQModel
    assert bert_definition(["BertForNextSentencePrediction"]) is BertNSPQModel
    with torch.device("meta"):
        model = BertForNextSentencePrediction(BertConfig())
    assert len(model.state_dict()) == 201
    plan = ModulePlan.from_tree(BertNSPQModel.module_tree)
    for layer in model.bert.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        BertForNextSentencePrediction(BertConfig(is_decoder=True))


@pytest.fixture
def checkpoint(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {"vocab_size": 32, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                "intermediate_size": 64, "max_position_embeddings": 32, "attn_implementation": "eager"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        reference = oracle.BertForNextSentencePrediction(oracle.BertConfig(**settings)).eval()
    reference.config.architectures = ["BertForNextSentencePrediction"]
    reference.config.save_pretrained(tmp_path)
    state = {key.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): value
             for key, value in reference.state_dict().items()}
    save_file(state, tmp_path / "model.safetensors")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


def _options(dtype):
    return {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=dtype), "attn": EagerAttn(), "hub": HubConfig(offline=True)}


def _pair(model):
    return model.tokenizer(["hello world", "today"], text_pair=["today", "tomorrow"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_bert_nsp_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert isinstance(wrapper, BertNSPQModel)
    batch = _pair(wrapper)
    assert batch["token_type_ids"].tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0]]
    options = {"labels": torch.tensor([0, 1]), "output_hidden_states": True, "output_attentions": True}
    actual = wrapper.model(**batch, **options)
    expected = checkpoint(**batch, **options)
    for name in ("logits", "loss", "attentions", "hidden_states"):
        torch.testing.assert_close(actual[name], expected[name])
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    torch.testing.assert_close(wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False), (actual.logits,))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_bert_nsp_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _pair(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {f"bert.encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_pair(packed)).logits, model(**batch).logits, atol=0, rtol=0)
