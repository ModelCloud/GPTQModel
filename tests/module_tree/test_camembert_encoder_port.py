# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import CamembertDecoderQModel
from gptqmodel.models.definitions.camembert import CamembertEncoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.camembert.modeling import CamembertConfig, CamembertModel
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import CONTROL, NORMAL, UNKNOWN, ModelProto
from tests.module_tree.test_roberta_encoder_port import _PROJECTIONS, _options


def test_camembert_plan():
    select = CamembertDecoderQModel.for_architecture
    assert select(["CamembertModel"]) is CamembertEncoderQModel
    assert select(["CamembertForCausalLM"]) is CamembertDecoderQModel
    assert select(["CamembertModel"], is_decoder=True) is CamembertDecoderQModel
    assert select(["CamembertModel"], add_cross_attention=True) is CamembertDecoderQModel
    assert select(None) is CamembertDecoderQModel
    with torch.device("meta"):
        model = CamembertModel(CamembertConfig())
    assert len(model.state_dict()) == 199
    plan = ModulePlan.from_tree(CamembertEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


@pytest.fixture
def checkpoint(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.CamembertConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
        bos_token_id=5, eos_token_id=6, pad_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = oracle.CamembertModel(config).eval()
    reference.save_pretrained(tmp_path)
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    for piece, kind in (
        ("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL),
        ("▁bonjour", NORMAL), ("▁monde", NORMAL), ("▁été", NORMAL),
    ):
        proto.pieces.add(piece=piece, score=-1.0, type=kind)
    (tmp_path / "sentencepiece.bpe.model").write_bytes(proto.SerializeToString())
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "CamembertTokenizer"}))
    return reference


def _batch(model):
    return model.tokenizer(["bonjour monde", "été"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_camembert_reference(tmp_path, checkpoint):
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert isinstance(model, CamembertEncoderQModel)
    batch = _batch(model)
    assert batch["input_ids"].tolist() == [[5, 7, 8, 6], [5, 9, 6, 1]]
    options = {"output_hidden_states": True, "output_attentions": True}
    actual = model.model(**batch, **options)
    expected = checkpoint(**batch, **options)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_camembert_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed, CamembertEncoderQModel)
    targets = {f"encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
