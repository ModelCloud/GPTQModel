# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel import capabilities as caps
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.bert_decoders import Data2VecTextDecoderQModel
from gptqmodel.models.definitions.data2vec_text import Data2VecTextEncoderQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.data2vec_text.modeling import Data2VecTextConfig, Data2VecTextModel
from tests.module_tree.test_roberta_encoder_port import _PROJECTIONS, _batch, _options


def test_data2vec_text_routes():
    config = Data2VecTextConfig(architectures=["Data2VecTextModel"])
    definition = select_model_definition("data2vec-text", config)
    assert definition is Data2VecTextEncoderQModel
    assert caps.capabilities_for(definition, "data2vec-text").traits == {caps.TRAIT.TEXT}
    with torch.device("meta"):
        assert len(Data2VecTextModel(config).state_dict()) == 199
    for overrides in ({"is_decoder": True}, {"add_cross_attention": True},
                      {"architectures": ["Data2VecTextForCausalLM"]}, {"architectures": None}):
        payload = {"architectures": ["Data2VecTextModel"], **overrides}
        assert select_model_definition("data2vec-text", Data2VecTextConfig(**payload)) is Data2VecTextDecoderQModel
        assert local_model_loader_for_config({"model_type": "data2vec-text", **payload}) is Data2VecTextDecoderQModel.loader


@pytest.fixture
def checkpoint(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.Data2VecTextConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = oracle.Data2VecTextModel(config).eval()
    reference.save_pretrained(tmp_path)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "<mask>": 6}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    return reference


@torch.inference_mode()
def test_data2vec_text_reference(tmp_path, checkpoint):
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(model) is Data2VecTextEncoderQModel
    batch = model.tokenizer(["a", "b"], text_pair=["aba", "b"], padding=True, return_tensors="pt")
    flags = {"output_hidden_states": True, "output_attentions": True}
    actual = model.model(**batch, **flags)
    expected = checkpoint(**batch, **flags)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_data2vec_text_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert packed.model.config.architectures == ["Data2VecTextModel"]
    targets = {f"encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
