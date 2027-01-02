# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import ElectraDecoderQModel
from gptqmodel.models.definitions.electra import ElectraFeaturesQModel, electra_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.electra.modeling import ElectraConfig, ElectraModel
from tests.module_tree.test_bert_encoder_port import _PROJECTIONS, _options, _pair


def test_electra_encoder_plan():
    assert electra_definition(["ElectraForCausalLM"]) is ElectraDecoderQModel
    assert electra_definition(None) is ElectraDecoderQModel
    with torch.device("meta"):
        model = ElectraModel(ElectraConfig())
    assert len(model.state_dict()) == 199
    assert model.embeddings_project.weight.shape == (256, 128)
    plan = ModulePlan.from_tree(ElectraFeaturesQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        ElectraModel(ElectraConfig(is_decoder=True))


@pytest.fixture(params=[16, 32])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ElectraConfig(
        vocab_size=32, hidden_size=32, embedding_size=request.param, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=32, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        reference = oracle.ElectraModel(config).eval()
        with torch.no_grad():
            for layer in reference.encoder.layer:
                layer.attention.self.value.bias.uniform_(-0.1, 0.1)
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


@torch.inference_mode()
def test_electra_encoder_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(wrapper) is ElectraFeaturesQModel
    batch = _pair(wrapper)
    flags = {"output_attentions": True, "output_hidden_states": True}
    actual = wrapper.model(**batch, **flags)
    expected = checkpoint(**batch, **flags)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    assert actual.cache is None
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, (expected.last_hidden_state,))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_electra_encoder_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _pair(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {f"encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {k for k, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if recipe is AWQConfig and owner.endswith(".attention.self.v.bias"):
            # The value to output scale fold also scales the value bias.
            torch.testing.assert_close(weights[owner], model.model.state_dict()[owner], atol=0, rtol=0)
        elif owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_pair(packed)).last_hidden_state, model(**batch).last_hidden_state, atol=0, rtol=0)
