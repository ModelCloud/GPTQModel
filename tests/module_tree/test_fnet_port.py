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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.fnet import FNetQModel, fnet_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.fnet.modeling import FNetConfig, FNetModel
from gptqmodel.models.ports.native.auto import NativeModel


def test_fnet_plan():
    assert fnet_definition(["FNetModel"]) is FNetQModel
    with pytest.raises(ValueError, match="Unsupported"):
        fnet_definition(["FNetForCausalLM"])
    with pytest.raises(ValueError, match="TPU"):
        FNetModel(FNetConfig(use_tpu_fourier_optimizations=True))
    with torch.device("meta"):
        model = FNetModel(FNetConfig())
    assert len(model.state_dict()) == 105
    plan = ModulePlan.from_tree(FNetQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {"intermediate.up", "output.down"}


def checkpoint(tmp_path, architecture="FNetModel", **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.FNetConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        max_position_embeddings=32, **settings,
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 6, 8, 3], [2, 5, 9, 3, 3]])
    return reference, {"input_ids": ids, "token_type_ids": ids.remainder(2)}


@torch.inference_mode()
def test_fnet_features(tmp_path):
    reference, batch = checkpoint(tmp_path)
    model = NativeModel.load(tmp_path).eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    actual = model(**batch, output_hidden_states=True)
    expected = reference(**batch, output_hidden_states=True)
    for key in ("last_hidden_state", "pooler_output", "hidden_states"):
        torch.testing.assert_close(actual[key], expected[key])
    with pytest.raises(ValueError, match="exactly one"):
        model(**batch, inputs_embeds=model.get_input_embeddings()(batch["input_ids"]))
    batch["inputs_embeds"] = model.get_input_embeddings()(batch.pop("input_ids"))
    batch["position_ids"] = torch.arange(5).flip(0).unsqueeze(0)
    torch.testing.assert_close(model(**batch, return_dict=False), reference(**batch, return_dict=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_fnet_packed(tmp_path, method):
    reference, batch = checkpoint(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, FNetQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, FNetModel)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert targets == {f"encoder.layer.{i}.{leaf}" for i in range(2) for leaf in ("intermediate.up", "output.down")}
    weights = packed.model.state_dict()
    for key, value in reference.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
