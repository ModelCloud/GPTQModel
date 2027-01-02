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
from gptqmodel.models.definitions.deberta_v2 import DebertaV2MaskedQModel, DebertaV2QModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deberta_v2.checkpoint import checkpoint_key
from gptqmodel.models.ports.deberta_v2.modeling import DebertaV2Config, DebertaV2ForMaskedLM, DebertaV2Model


def test_deberta_v2_plan():
    with torch.device("meta"):
        model = DebertaV2Model(DebertaV2Config())
    plan = ModulePlan.from_tree(DebertaV2QModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.q", "attn.self.k", "attn.self.v", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, shared=True, relative=True, legacy=None):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DebertaV2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, relative_attention=relative, position_buckets=4, norm_rel_ebd="layer_norm",
        share_att_key=shared, pos_att_type=["p2c", "c2p"] if relative else None, position_biased_input=not relative,
    )
    if legacy is not None:
        config.legacy = legacy
        reference = oracle.DebertaV2ForMaskedLM(config).eval()
    else:
        reference = oracle.DebertaV2Model(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("shared,relative", [(True, True), (False, True), (False, False)])
@torch.inference_mode()
def test_deberta_v2_features(tmp_path, shared, relative):
    reference, batch = checkpoint(tmp_path, shared, relative)
    model = DebertaV2QModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("legacy", [None, True, False])
def test_deberta_v2_packed(tmp_path, method, legacy):
    _, batch = checkpoint(tmp_path, legacy=legacy)
    prefix = "" if legacy is None else "deberta."
    field = "last_hidden_state" if legacy is None else "logits"
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is (DebertaV2QModel if legacy is None else DebertaV2MaskedQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is (DebertaV2Model if legacy is None else DebertaV2ForMaskedLM)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith(prefix + "encoder.layer.") for name in targets)
    with torch.inference_mode():
        before = wrapped(**batch)[field]
        after = packed(**batch)[field]
        assert torch.isfinite(after).all()
        torch.testing.assert_close(after, before, atol=0, rtol=0)


@pytest.mark.parametrize("legacy", [True, False])
@torch.inference_mode()
def test_deberta_v2_masked_lm(tmp_path, legacy):
    reference, batch = checkpoint(tmp_path, legacy=legacy)
    payload = {"model_type": "deberta-v2", "architectures": ["DebertaV2ForMaskedLM"]}
    assert local_model_loader_for_config(payload) is DebertaV2MaskedQModel.loader
    native = DebertaV2MaskedQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    if legacy:
        assert native.get_output_embeddings().weight is native.get_input_embeddings().weight
        assert native.cls.predictions.decoder.bias is native.cls.predictions.bias
    labels = batch["input_ids"].masked_fill(batch["input_ids"].ne(5), -100)
    batch["input_ids"].masked_fill_(labels.ne(-100), 4)
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), native(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
