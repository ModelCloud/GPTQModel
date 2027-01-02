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
from gptqmodel.models.definitions.luke import LukeQModel


def checkpoint(path, aware=True):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.LukeConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=2,
        entity_vocab_size=16, entity_emb_size=16, use_entity_aware_attention=aware,
        max_position_embeddings=32, attn_implementation="eager",
    )
    reference = oracle.LukeModel(config).eval()
    reference.save_pretrained(path)
    (path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[0, 5, 6, 5, 2, 1], [0, 6, 5, 6, 5, 2]])
    entities = {
        "entity_ids": torch.tensor([[4, 8], [3, 0]]),
        "entity_attention_mask": torch.tensor([[1, 1], [1, 0]]),
        "entity_position_ids": torch.tensor([[[1, 2], [3, -1]], [[2, -1], [-1, -1]]]),
    }
    return reference, {"input_ids": ids, "attention_mask": ids.ne(1).long()}, entities


@torch.inference_mode()
@pytest.mark.parametrize("aware", [True, False])
def test_luke_entity_attention(tmp_path, aware):
    reference, words, entities = checkpoint(tmp_path, aware)
    model = LukeQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    for inputs in (words, words | entities):
        opts = {"output_attentions": True, "output_hidden_states": True}
        actual, expected = model(**inputs, **opts), reference(**inputs, **opts)
        for name in ("last_hidden_state", "hidden_states", "pooler_output", "entity_last_hidden_state",
                     "entity_hidden_states", "attentions"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_luke_reloads_dense_entity_queries(tmp_path, method):
    _, words, entities = checkpoint(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    wrapped.quantize(CalibrationConfig(dataset=[words], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert targets == {
        f"encoder.layer.{i}.{projection}" for i in range(2)
        for projection in ("attention.self.q", "attention.self.k", "attention.self.v",
                           "attention.output.out", "intermediate.up", "output.down")
    }
    with torch.inference_mode():
        actual, expected = packed(**words, **entities), wrapped(**words, **entities)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=0, rtol=0)
