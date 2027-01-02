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
from gptqmodel.models.definitions.nystromformer import NystromformerQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.nystromformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.nystromformer.modeling import NystromformerConfig, NystromformerModel


def test_nystromformer_plan():
    with pytest.raises(ValueError, match="full attention"):
        NystromformerModel(NystromformerConfig(num_landmarks=8))
    with torch.device("meta"):
        model = NystromformerModel(NystromformerConfig())
    plan = ModulePlan.from_tree(NystromformerQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attn.self.q", "attn.self.k", "attn.self.v", "attn.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, kernel=3):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.NystromformerConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, conv_kernel_size=kernel, pad_token_id=0, attn_implementation="eager",
    )
    reference = oracle.NystromformerModel(config).eval()
    reference.save_pretrained(tmp_path)
    from test_llama_local_port import save_tokenizer

    save_tokenizer(tmp_path)
    ids = torch.tensor([[2, 5, 6, 3, 6, 5], [2, 5, 3, 0, 0, 0]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("kernel", [1, 3])
@torch.inference_mode()
def test_nystromformer_features(tmp_path, kernel):
    reference, batch = checkpoint(tmp_path, kernel)
    model = NystromformerQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_nystromformer_packed(tmp_path, method):
    _, batch = checkpoint(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, NystromformerQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, NystromformerModel)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith("encoder.layer.") for name in targets)
    with torch.inference_mode():
        before = wrapped(**batch).last_hidden_state
        after = packed(**batch).last_hidden_state
        assert torch.isfinite(after).all()
        torch.testing.assert_close(after, before, atol=0, rtol=0)
