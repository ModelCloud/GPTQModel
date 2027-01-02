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
from gptqmodel.models.definitions.albert import AlbertQModel, albert_definition
from gptqmodel.models.ports.albert.checkpoint import checkpoint_key
from gptqmodel.models.ports.albert.modeling import AlbertConfig, AlbertModel
from gptqmodel.models.ports.native.auto import NativeModel


def checkpoint(path, groups=1, inner=1):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.AlbertConfig(
        vocab_size=32, embedding_size=16, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, max_position_embeddings=32, num_hidden_layers=4,
        num_hidden_groups=groups, inner_group_num=inner, attn_implementation="eager",
    )
    reference = oracle.AlbertModel(config).eval()
    reference.save_pretrained(path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 3, 6, 3], [2, 5, 3, 0, 0]])
    return reference, {
        "input_ids": ids, "attention_mask": ids.ne(0).long(),
        "token_type_ids": torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]),
    }


def test_albert_encoder_selection():
    assert albert_definition(["AlbertModel"]) is AlbertQModel
    with pytest.raises(ValueError, match="Unsupported"):
        albert_definition(["AlbertForCausalLM"])
    with pytest.raises(ValueError, match="groups"):
        AlbertModel(AlbertConfig(num_hidden_groups=0))


@pytest.mark.parametrize("groups, inner", [(1, 1), (2, 2)])
@torch.inference_mode()
def test_albert_shared_features(tmp_path, groups, inner):
    reference, batch = checkpoint(tmp_path, groups, inner)
    model = AlbertQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "pooler_output", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    sdpa = NativeModel.load(tmp_path, attn_implementation="sdpa").eval()
    embeds = sdpa.get_input_embeddings()(batch.pop("input_ids"))
    result = sdpa(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.last_hidden_state, expected.pooler_output))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_albert_group_replay_and_packing(tmp_path, method, monkeypatch):
    reference, batch = checkpoint(tmp_path, groups=2, inner=2)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, AlbertQModel)
    capture = wrapped._capture_looped_layer_invocations
    counts = []

    def record(*args, **kwargs):
        buckets = capture(*args, **kwargs)
        for bucket in buckets.values():
            states = bucket["layer_inputs"]
            counts.append(len(states))
            assert not torch.equal(states[0][0], states[1][0])
        return buckets

    monkeypatch.setattr(wrapped, "_capture_looped_layer_invocations", record)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert counts == [2, 2]
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 2 * 2 * 6
    assert all(name.startswith("encoder.groups.") for name in targets)
    calls = []
    handles = [group.register_forward_pre_hook(lambda module, args: calls.append(module))
               for group in packed.model.encoder.groups]
    with torch.inference_mode():
        actual, expected = packed(**batch), wrapped(**batch)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
    for handle in handles:
        handle.remove()
    first, second = packed.model.encoder.groups
    assert calls == [first, first, second, second]
    for key, value in reference.state_dict().items():
        if not key.startswith("encoder.albert_layer_groups"):
            torch.testing.assert_close(packed.model.state_dict()[checkpoint_key(key)], value.bfloat16(), atol=0, rtol=0)
