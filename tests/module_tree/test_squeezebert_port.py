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
from gptqmodel.models.definitions.squeezebert import squeezebert_definition
from gptqmodel.models.ports.squeezebert.checkpoint import prepare_squeezebert, split_projections


def checkpoint(path, architecture="SqueezeBertModel", **kwargs):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.SqueezeBertConfig(
        vocab_size=32, hidden_size=128, embedding_size=128, intermediate_size=256,
        num_attention_heads=4, num_hidden_layers=1, max_position_embeddings=32,
        attn_implementation="eager", **kwargs,
    )
    reference = getattr(oracle, architecture)(config).eval()
    original = path / "original"
    reference.save_pretrained(original)
    (original / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    (original / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    prepared = prepare_squeezebert(original, path / "prepared")
    ids = torch.tensor([[2, 5, 6, 5, 3, 0], [2, 6, 5, 6, 5, 3]])
    return reference, prepared, {"input_ids": ids, "attention_mask": ids.ne(0).long(), "token_type_ids": ids.eq(6).long()}


def test_invalid_kernel():
    with pytest.raises(ValueError, match="pointwise"):
        list(split_projections({"encoder.layers.0.attention.query.weight": torch.ones(8, 2, 3)}))


@torch.inference_mode()
def test_dense(tmp_path):
    reference, prepared, words = checkpoint(tmp_path)
    model = squeezebert_definition(["SqueezeBertModel"]).loader.load(prepared, attn_implementation="eager").eval()
    torch.testing.assert_close(model(**words).to_tuple(), reference(**words).to_tuple())


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_reloads(tmp_path, method):
    _, prepared, words = checkpoint(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(prepared, quantization=quant, **options)
    wrapped.quantize(CalibrationConfig(dataset=[words], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    projections = ("attention.self.q", "attention.self.k", "attention.self.v", "intermediate.up", "output.down")
    assert targets == {"encoder.layer.0.attention.output.out"} | {
        f"encoder.layer.0.{projection}.{i}" for projection in projections for i in range(4)
    }
    with torch.inference_mode():
        torch.testing.assert_close(packed(**words).to_tuple(), wrapped(**words).to_tuple(), atol=0, rtol=0)
