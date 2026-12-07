# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise Starcoder2's checkpoint schema and full/sliding paged decoding."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=[None, 3], ids=["full", "window_3"])
def packed_starcoder2(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Starcoder2Config, Starcoder2ForCausalLM

    root = tmp_path_factory.mktemp("starcoder2")
    source = root / "source"
    window = request.param
    config = Starcoder2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        sliding_window=window,
        norm_epsilon=0.0003,
        hidden_act="gelu_pytorch_tanh" if window else "gelu",
        use_bias=window is not None,
        tie_word_embeddings=window is not None,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(412)
    model = Starcoder2ForCausalLM(config)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) and module.bias is not None:
                module.bias.uniform_(-0.1, 0.1)
    model.half().save_pretrained(source, max_shard_size="40KB")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({chr(i + 32): i for i in range(4, config.vocab_size)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab, [], unk_token="<unk>")),
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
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
def test_starcoder2_logits_and_interleaved_greedy(packed_starcoder2, device, tmp_path):
    from safetensors.torch import load_file

    reference, actual = tmp_path / "reference.json", tmp_path / "actual.json"
    _worker("reference", packed_starcoder2, device, reference)
    _worker("standalone", packed_starcoder2, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())
