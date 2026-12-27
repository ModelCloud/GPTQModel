# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TT block-float tied heads follow the model's real output projection.

BioGPT (``output_projection``) and GPT-NeoX Japanese (``embed_out``) expose a
read-only ``lm_head`` property. Writing ``model.lm_head`` registered a shadowed
module while the model kept calling the dense head, and the save/load paths
skipped only ``lm_head.weight``, writing and expecting the dense duplicate.
"""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from gptqmodel.models.ports.biogpt import BioGptConfig, BioGptForCausalLM
from gptqmodel.models.ports.gpt_neox_japanese import (
    GPTNeoXJapaneseConfig,
    GPTNeoXJapaneseForCausalLM,
)
from gptqmodel.nn_modules.qlinear.tt_blockfloat import (
    TTBlockfloatEmbedding,
    TTBlockfloatTiedHead,
    swap_blockfloat_modules,
)
from gptqmodel.utils.tt_blockfloat_quant import (
    INDEX_FILE,
    SINGLE_SHARD_FILE,
    build_blockfloat_model,
    load_hf_state_dict,
    save_blockfloat_model,
)


def _biogpt(tie_word_embeddings: bool) -> BioGptForCausalLM:
    return BioGptForCausalLM(
        BioGptConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
            layers_hidden=1,
            tie_word_embeddings=tie_word_embeddings,
        )
    ).eval()


def _gpt_neox_japanese(tie_word_embeddings: bool) -> GPTNeoXJapaneseForCausalLM:
    return GPTNeoXJapaneseForCausalLM(
        GPTNeoXJapaneseConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_multiple_size=2,
            max_position_embeddings=32,
            layers_hidden=1,
            tie_word_embeddings=tie_word_embeddings,
        )
    ).eval()


CASES = [
    pytest.param(
        _biogpt,
        "output_projection",
        "biogpt.token_embedding",
        id="biogpt",
    ),
    pytest.param(
        _gpt_neox_japanese,
        "embed_out",
        "gpt_neox_japanese.token_embedding",
        id="gpt-neox-japanese",
    ),
]


def _off_grid_weights(model: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(10194)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * 0.37
            )


def _swap_embedding(model, embed_path: str) -> None:
    swap_blockfloat_modules(
        model,
        bits_per_layer={embed_path: 8},
        default_bits=4,
        quantized_prefixes=[embed_path],
    )


@pytest.mark.parametrize("factory, head_path, embed_path", CASES)
def test_tied_custom_head_installs_on_registered_path(factory, head_path, embed_path):
    model = factory(True)
    _off_grid_weights(model)
    dense_head_weight = model.get_output_embeddings().weight.detach().clone()
    _swap_embedding(model, embed_path)

    head = model.get_output_embeddings()
    assert isinstance(head, TTBlockfloatTiedHead)
    assert model.get_submodule(head_path) is head
    assert model.lm_head is head
    assert "lm_head" not in model._modules
    assert f"{head_path}.weight" not in model.state_dict()

    embedding = model.get_input_embeddings()
    assert isinstance(embedding, TTBlockfloatEmbedding)
    hidden = torch.randn(3, 16, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        actual = head(hidden)
        expected = F.linear(hidden, embedding.dequantize(dtype=hidden.dtype))
        stale = F.linear(hidden, dense_head_weight)
    assert torch.equal(actual, expected)
    assert not torch.allclose(actual, stale)

    calls = []
    handle = head.register_forward_hook(lambda *_args: calls.append(1))
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits
    finally:
        handle.remove()
    assert calls == [1]
    assert logits.shape == (1, 4, 32)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("factory, head_path, embed_path", CASES)
def test_untied_custom_head_keeps_dense_projection(factory, head_path, embed_path):
    model = factory(False)
    _off_grid_weights(model)
    _swap_embedding(model, embed_path)

    head = model.get_submodule(head_path)
    assert isinstance(head, torch.nn.Linear)
    assert not isinstance(model.get_output_embeddings(), TTBlockfloatTiedHead)
    assert "lm_head" not in model._modules
    assert f"{head_path}.weight" in model.state_dict()


@pytest.mark.parametrize("factory, head_path, embed_path", CASES)
def test_tied_custom_head_save_load_roundtrip(tmp_path, factory, head_path, embed_path):
    model = factory(True)
    _off_grid_weights(model)
    _swap_embedding(model, embed_path)
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected_logits = model(input_ids=tokens).logits

    checkpoint = tmp_path / "checkpoint"
    save_blockfloat_model(model, str(checkpoint), bits=4, embed_bits=8)
    saved = load_hf_state_dict(src=str(checkpoint))
    assert f"{head_path}.weight" not in saved
    assert f"{embed_path}.codes" in saved

    restored, _restored_layers, _info = build_blockfloat_model(src=str(checkpoint))
    head = restored.get_output_embeddings()
    assert isinstance(head, TTBlockfloatTiedHead)
    assert restored.get_submodule(head_path) is head
    assert restored.lm_head is head
    assert "lm_head" not in restored._modules
    assert f"{head_path}.weight" not in restored.state_dict()
    with torch.no_grad():
        restored_logits = restored(input_ids=tokens).logits
    assert torch.equal(restored_logits, expected_logits)

    resaved = tmp_path / "resaved"
    save_blockfloat_model(restored, str(resaved), bits=4, embed_bits=8)
    resaved_state = load_hf_state_dict(src=str(resaved))
    assert set(resaved_state) == set(saved)
    assert f"{head_path}.weight" not in resaved_state
    again, _again_layers, _again_info = build_blockfloat_model(src=str(resaved))
    with torch.no_grad():
        again_logits = again(input_ids=tokens).logits
    assert torch.equal(again_logits, expected_logits)


@pytest.mark.parametrize("factory, head_path, embed_path", CASES)
def test_tied_custom_head_legacy_checkpoint_with_dense_head_loads(
    tmp_path, factory, head_path, embed_path
):
    model = factory(True)
    _off_grid_weights(model)
    _swap_embedding(model, embed_path)
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected_logits = model(input_ids=tokens).logits

    checkpoint = tmp_path / "checkpoint"
    save_blockfloat_model(model, str(checkpoint), bits=4, embed_bits=8)
    saved = load_hf_state_dict(src=str(checkpoint))
    # Reintroduce the duplicate dense head an older save wrote. The loader must
    # accept the tied checkpoint and ignore the duplicate instead of failing on
    # an unexpected key or using the dense weights.
    saved[f"{head_path}.weight"] = torch.full((32, 16), 123.0)
    shard = checkpoint / SINGLE_SHARD_FILE
    save_file({name: tensor.contiguous() for name, tensor in saved.items()}, str(shard), metadata={"format": "pt"})
    (checkpoint / INDEX_FILE).write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(tensor.numel() * tensor.element_size() for tensor in saved.values())},
                "weight_map": dict.fromkeys(saved, SINGLE_SHARD_FILE),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for path in checkpoint.glob("model-*.safetensors"):
        path.unlink()

    restored, _restored_layers, _info = build_blockfloat_model(src=str(checkpoint))
    assert isinstance(restored.get_output_embeddings(), TTBlockfloatTiedHead)
    assert "lm_head" not in restored._modules
    with torch.no_grad():
        restored_logits = restored(input_ids=tokens).logits
    assert torch.equal(restored_logits, expected_logits)


def test_tied_custom_head_dense_save_skips_duplicate_weight(tmp_path):
    model = _biogpt(True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.5)
    assert "output_projection.weight" in model.state_dict()

    checkpoint = tmp_path / "checkpoint"
    save_blockfloat_model(model, str(checkpoint), bits=4, embed_bits=8)
    saved = load_hf_state_dict(src=str(checkpoint))
    assert "output_projection.weight" not in saved
    assert "biogpt.token_embedding.codes" in saved

    restored, _restored_layers, _info = build_blockfloat_model(src=str(checkpoint))
    assert isinstance(restored.get_output_embeddings(), TTBlockfloatTiedHead)
    assert "lm_head" not in restored._modules
