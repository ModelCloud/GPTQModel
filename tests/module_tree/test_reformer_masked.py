# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import load_file, save_file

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
from gptqmodel.models.definitions.reformer_masked import ReformerMaskedQModel
from gptqmodel.models.ports.reformer import ReformerConfig
from gptqmodel.models.ports.reformer.masked import ReformerForMaskedLM
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer


def checkpoint(path, axial):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ReformerConfig(
        axial_pos_embds=axial, vocab_size=64, hidden_size=32, feed_forward_size=64,
        attn_layers=["local", "lsh"], num_attention_heads=4, attention_head_size=8,
        local_attn_chunk_length=4, lsh_attn_chunk_length=4, hash_seed=17, num_hashes=2,
        num_buckets=[2, 4], axial_pos_shape=[4, 8], axial_pos_embds_dim=[16, 16], max_position_embeddings=32,
    )
    model = oracle.ReformerForMaskedLM(config).eval()
    with torch.no_grad():
        model.lm_head.decoder.bias.copy_(torch.linspace(-1, 1, config.vocab_size))
    model.save_pretrained(path)
    # Legacy exports store the decoder bias under the outer head.
    weights = path / "model.safetensors"
    state = load_file(weights)
    state["lm_head.bias"] = state.pop("lm_head.decoder.bias")
    save_file(state, weights)
    return model


@pytest.mark.parametrize("axial", [True, False])
@torch.inference_mode()
def test_reformer_masked(tmp_path, axial):
    ref = checkpoint(tmp_path, axial)
    model = ReformerMaskedQModel.loader.load(tmp_path).eval()
    ids = torch.tensor([[1, 6, 4, 3, 8, 3, 4, 7, 2], [1, 4, 7, 3, 8, 9, 5, 0, 0]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": ids.masked_fill(ids.ne(4), -100)}
    actual, expected = model(**batch), ref(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    embeds = model.get_input_embeddings()(ids)
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], actual.logits)
    torch.testing.assert_close(model.get_output_embeddings().bias, ref.lm_head.decoder.bias)


def test_masked_reformer_requires_bidirectional_attention():
    with pytest.raises(ValueError, match="is_decoder=False"):
        ReformerForMaskedLM(ReformerConfig(is_decoder=True))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_reformer_masked_packed(tmp_path, method):
    ref = checkpoint(tmp_path, False)
    pieces = ["<pad>", "</s>", "<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    T5Tokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)], extra_ids=0).save(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, ReformerMaskedQModel)
    batch = {"input_ids": torch.tensor([[1, 6, 4, 3, 8, 3, 4, 7]])}
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, ReformerForMaskedLM)
    torch.testing.assert_close(packed.model.lm_head.decoder.bias, ref.lm_head.decoder.bias.bfloat16())
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 11
    assert all(name.startswith("reformer.encoder.layers.") for name in targets)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).logits, wrapped(**batch).logits, atol=0, rtol=0)
