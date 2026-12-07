# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production parity for all four Granite multipliers on an AWQ checkpoint."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module")
def granite_checkpoint(tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import GraniteConfig, GraniteForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("granite")
    source = root / "dense"
    config = GraniteConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        embedding_multiplier=2.5,
        attention_multiplier=1.5,
        residual_multiplier=0.55,
        logits_scaling=1.75,
        attention_bias=True,
        mlp_bias=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(412)
    model = GraniteForCausalLM(config)
    with torch.no_grad():
        for layer in model.model.layers:
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear):
                    module.bias.uniform_(-0.0625, 0.0625)
    model.half().save_pretrained(source, max_shard_size="40KB")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({chr(i + 32): i for i in range(4, config.vocab_size)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab, [], unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(source)
    packed = root / "packed"
    _worker("convert", source, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_granite_packed_logits_and_interleaved_greedy(granite_checkpoint, device, tmp_path):
    from safetensors.torch import load_file

    reference, actual = tmp_path / "reference.json", tmp_path / "actual.json"
    _worker("reference", granite_checkpoint, device, reference)
    _worker("standalone", granite_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())


@torch.inference_mode()
def test_granite_scales_caller_supplied_embeddings(granite_checkpoint):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(granite_checkpoint, device="cpu", dtype=torch.float16)
    ids = torch.tensor([[1, 7, 4, 11]])
    embeddings = model.model.embed_tokens(ids)
    torch.testing.assert_close(model(inputs_embeds=embeddings).logits, model(input_ids=ids).logits, atol=0, rtol=0)
