# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production checkpoint parity for standalone Gemma and Gemma 2."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["gemma", "gemma2"])
def gemma_checkpoint(request, tmp_path_factory):
    from transformers import Gemma2Config, Gemma2ForCausalLM, GemmaConfig, GemmaForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    options = {
        "vocab_size": 96,
        "hidden_size": 96,
        "intermediate_size": 96,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    if request.param == "gemma2":
        config = Gemma2Config(
            **options,
            sliding_window=3,
            query_pre_attn_scalar=13,
            attn_logit_softcapping=0.5,
            final_logit_softcapping=0.4,
            tie_word_embeddings=False,
        )
        cls = Gemma2ForCausalLM
    else:
        config = GemmaConfig(**options, tie_word_embeddings=True)
        cls = GemmaForCausalLM
    torch.manual_seed(619)
    model = cls(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm.weight" in name:
                param.uniform_(-0.2, 0.3)
    source, packed = root / "source", root / "packed"
    model.save_pretrained(source, max_shard_size="64KB")
    save_tokenizer(source)
    _worker("convert" if request.param == "gemma" else "convert_gptq_v2", source, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_blocked_gemma_quantized_generation(gemma_checkpoint, tmp_path, device):
    reference, actual = tmp_path / "production", tmp_path / "standalone"
    _worker("reference", gemma_checkpoint, device, reference)
    _worker("standalone", gemma_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    for logits in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


@torch.inference_mode()
def test_gemma_float32_architecture(gemma_checkpoint):
    from transformers import AutoModelForCausalLM

    from gptqmodel_torch import load_checkpoint

    config = json.loads((gemma_checkpoint / "config.json").read_text())
    reference = AutoModelForCausalLM.from_pretrained(
        gemma_checkpoint.parent / "source", dtype=torch.float32, attn_implementation="eager"
    ).eval()
    model = load_checkpoint(gemma_checkpoint, dtype=torch.float32)
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    for name, projection in model.named_modules():
        if hasattr(projection, "qweight"):
            released = default_checkpoint_leaf(default_checkpoint_attention_key(name))
            reference.get_submodule(released).weight.copy_(projection(torch.eye(projection.in_features)).T)
    ids = torch.tensor([[3, 4, 1, 8, 7, 2], [5, 1, 6, 2, 9, 1]])
    expected = reference(ids).logits
    torch.testing.assert_close(model(ids).logits, expected, atol=3e-6, rtol=2e-5)
    embeddings = reference.get_input_embeddings()(ids)
    torch.testing.assert_close(model(inputs_embeds=embeddings).logits, expected, atol=3e-6, rtol=2e-5)
    if config["model_type"] == "gemma2":
        assert model.layer_windows == (3, None, 3)
        assert model.config["attn_logit_softcapping"] == 0.5
        assert expected.abs().max() <= config["final_logit_softcapping"]
