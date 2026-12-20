# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Input embedding lookup, replacement and token-ID forwards share one slot (#8119).

A wrapper may expose a replacement through ``get_input_embeddings`` while its
token-ID forward still reads the original table. These fixtures pin the
declared owner for native Qwen2/Qwen3 decoders, the Qwen2-VL composite
wrapper, MiniCPM-O 2.6/4.5, and the standalone Qwen2/Qwen2-VL text decoders.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from gptqmodel.models.ports.native.qwen2_vl.configuration_qwen2_vl import (
    Qwen2VLConfig,
    Qwen2VLTextConfig,
)
from gptqmodel.models.ports.native.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VLForConditionalGeneration,
)
from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.llama import StandaloneQwen2
from gptqmodel_torch.qwen2_vl import StandaloneQwenVLText


_IDS = torch.tensor([[2, 5]])
_AWQ = {"bits": 4, "group_size": 16, "quant_method": "awq"}


def _replacement(old: nn.Embedding, delta: float = 0.125) -> nn.Embedding:
    replacement = nn.Embedding(old.num_embeddings, old.embedding_dim)
    with torch.no_grad():
        replacement.weight.copy_(old.weight).add_(delta)
    return replacement


@contextmanager
def _embedding_calls(old: nn.Module, new: nn.Module):
    calls: list[str] = []
    handles = [
        old.register_forward_hook(lambda *_args: calls.append("old")),
        new.register_forward_hook(lambda *_args: calls.append("new")),
    ]
    try:
        yield calls
    finally:
        for handle in handles:
            handle.remove()


def _assert_slot_unchanged(model: nn.Module, keys: set[str], modules: list[str]) -> None:
    assert set(model.state_dict()) == keys
    assert [name for name, _ in model.named_modules()] == modules


def _tiny_text_config(family: str) -> Qwen2Config | Qwen3Config:
    common = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
    }
    if family == "qwen2":
        return Qwen2Config(**common)
    return Qwen3Config(**common, head_dim=8)


@pytest.mark.parametrize(
    ("family", "model_cls"),
    [("qwen2", Qwen2ForCausalLM), ("qwen3", Qwen3ForCausalLM)],
)
def test_native_decoder_embedding_replacement_reaches_forward(family, model_cls):
    model = model_cls(_tiny_text_config(family)).eval()
    old = model.get_input_embeddings()
    assert old is model.model.token_embedding

    with torch.no_grad():
        before = model(input_ids=_IDS, use_cache=False).logits

    keys = set(model.state_dict())
    modules = [name for name, _ in model.named_modules()]
    replacement = _replacement(old)
    model.set_input_embeddings(replacement)

    assert model.get_input_embeddings() is replacement
    assert model.model.token_embedding is replacement
    _assert_slot_unchanged(model, keys, modules)

    with torch.no_grad():
        expected_embeds = replacement(_IDS)
    with _embedding_calls(old, replacement) as calls:
        with torch.no_grad():
            actual = model(input_ids=_IDS, use_cache=False).logits
            expected = model(inputs_embeds=expected_embeds, use_cache=False).logits
    assert calls == ["new"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.allclose(before, actual)


def _tiny_qwen2_vl_config() -> Qwen2VLConfig:
    text = Qwen2VLTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2], "rope_theta": 10000.0},
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    return Qwen2VLConfig(
        text_config=text.to_dict(),
        vision_config={
            "depth": 1,
            "embed_dim": 8,
            "hidden_size": 16,
            "num_heads": 2,
            "mlp_ratio": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        tie_word_embeddings=False,
    )


def test_native_composite_qwen2_vl_embedding_replacement_reaches_forward():
    model = Qwen2VLForConditionalGeneration._from_config(_tiny_qwen2_vl_config(), attn_implementation="eager").eval()
    old = model.get_input_embeddings()
    assert old is model.model.language_model.token_embedding
    assert model.model.get_input_embeddings() is old

    keys = set(model.state_dict())
    modules = [name for name, _ in model.named_modules()]
    replacement = _replacement(old)
    model.set_input_embeddings(replacement)

    assert model.get_input_embeddings() is replacement
    assert model.model.language_model.token_embedding is replacement
    assert model.model.get_input_embeddings() is replacement
    _assert_slot_unchanged(model, keys, modules)

    with torch.no_grad():
        expected_embeds = replacement(_IDS)
    with _embedding_calls(old, replacement) as calls:
        with torch.no_grad():
            actual = model(input_ids=_IDS, use_cache=False).logits
            expected = model(inputs_embeds=expected_embeds, use_cache=False).logits
    assert calls == ["new"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("version", ["2.6", "4.5"])
def test_minicpmo_embedding_replacement_uses_the_decoder_table(version):
    from tests.test_minicpm_o_local_port import tiny_model

    model = tiny_model(version=version)
    old = model.get_input_embeddings()
    assert old is model.llm.model.token_embedding

    with torch.no_grad():
        before = model(input_ids=_IDS, use_cache=False).logits

    keys = set(model.state_dict())
    modules = [name for name, _ in model.named_modules()]
    replacement = _replacement(old)
    model.set_input_embeddings(replacement)

    assert model.get_input_embeddings() is replacement
    assert model.llm.model.token_embedding is replacement
    assert "token_embedding" not in model.llm._modules
    _assert_slot_unchanged(model, keys, modules)

    with _embedding_calls(old, replacement) as calls:
        with torch.no_grad():
            after = model(input_ids=_IDS, use_cache=False).logits
    assert calls == ["new"]
    assert not torch.allclose(before, after)


def test_standalone_headless_and_nested_embedding_lookup(tmp_path):
    base = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "quantization_config": _AWQ,
    }
    headless = StandaloneQwenVLText(
        {
            **base,
            "model_type": "qwen2_vl_text",
            "rope_scaling": {"type": "mrope", "mrope_section": [1, 1, 2]},
        }
    ).eval()
    nested = StandaloneQwen2({**base, "model_type": "qwen2"}).eval()

    headless_state = headless.state_dict()
    assert "token_embedding.weight" in headless_state
    assert "model.token_embedding.weight" not in headless_state
    assert headless.token_embedding is dict(headless.named_modules())["token_embedding"]
    assert torch.equal(headless.embed(_IDS), headless_state["token_embedding.weight"][_IDS])

    nested_state = nested.state_dict()
    assert "model.token_embedding.weight" in nested_state
    assert "token_embedding.weight" not in nested_state
    assert nested.token_embedding is nested.model.token_embedding
    assert nested.token_embedding is dict(nested.named_modules())["model.token_embedding"]
    assert torch.equal(nested.embed(_IDS), nested_state["model.token_embedding.weight"][_IDS])

    with torch.no_grad():
        headless_out = headless(input_ids=_IDS, use_cache=False)
        nested_out = nested(input_ids=_IDS, use_cache=False)
    assert headless_out.last_hidden_state.shape == (1, 2, 16)
    assert nested_out.logits.shape == (1, 2, 64)

    headless_dir = tmp_path / "headless"
    headless_dir.mkdir()
    (headless_dir / "config.json").write_text(json.dumps(headless.config))
    save_file(headless_state, headless_dir / "model.safetensors")
    reloaded = load_checkpoint(headless_dir)

    assert type(reloaded) is StandaloneQwenVLText
    assert set(reloaded.state_dict()) == set(headless_state)
    assert torch.equal(reloaded.embed(_IDS), headless_state["token_embedding.weight"][_IDS])


@pytest.mark.parametrize("tied", [False, True])
def test_standalone_qwen2_tied_and_untied_save_reload(tmp_path, tied):
    config = {
        "model_type": "qwen2",
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "quantization_config": _AWQ,
        "tie_word_embeddings": tied,
    }
    model = StandaloneQwen2(config).eval()
    state = model.state_dict()
    if tied:
        assert model.lm_head.weight is model.model.token_embedding.weight
        assert (
            state["lm_head.weight"].untyped_storage().data_ptr()
            == state["model.token_embedding.weight"].untyped_storage().data_ptr()
        )
        del state["lm_head.weight"]
    else:
        assert model.lm_head.weight is not model.model.token_embedding.weight
        assert state["lm_head.weight"].untyped_storage().data_ptr() != (
            state["model.token_embedding.weight"].untyped_storage().data_ptr()
        )

    checkpoint = tmp_path / ("tied" if tied else "untied")
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(config))
    save_file(state, checkpoint / "model.safetensors")

    reloaded = load_checkpoint(checkpoint)
    assert type(reloaded) is StandaloneQwen2
    assert torch.equal(reloaded.embed(_IDS), state["model.token_embedding.weight"][_IDS])
    assert (reloaded.lm_head.weight is reloaded.model.token_embedding.weight) is tied
    if tied:
        assert torch.equal(reloaded.lm_head.weight, state["model.token_embedding.weight"])
    else:
        assert torch.equal(reloaded.lm_head.weight, state["lm_head.weight"])
