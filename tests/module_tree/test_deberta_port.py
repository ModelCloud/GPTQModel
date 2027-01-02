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
from gptqmodel.models.definitions.deberta import DebertaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deberta.modeling import DebertaConfig, DebertaModel
from gptqmodel.models.ports.deberta_v2.checkpoint import checkpoint_key


def test_deberta_plan():
    with torch.device("meta"):
        model = DebertaModel(DebertaConfig())
    plan = ModulePlan.from_tree(DebertaQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict() if key.endswith(".weight")}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.in_proj", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, relative=True):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DebertaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, relative_attention=relative,
        pos_att_type=["p2c", "c2p"] if relative else None, position_biased_input=not relative,
    )
    reference = oracle.DebertaModel(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("relative", [True, False])
@torch.inference_mode()
def test_deberta_features(tmp_path, relative):
    reference, batch = checkpoint(tmp_path, relative)
    model = DebertaQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_deberta_packed(tmp_path, method):
    _, batch = checkpoint(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, DebertaQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, DebertaModel)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 8
    assert all(name.startswith("encoder.layer.") for name in targets)
    with torch.inference_mode():
        before = wrapped(**batch).last_hidden_state
        after = packed(**batch).last_hidden_state
        assert torch.isfinite(after).all()
        torch.testing.assert_close(after, before, atol=0, rtol=0)
