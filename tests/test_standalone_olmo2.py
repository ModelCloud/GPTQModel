# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only parity for packed OLMo 2 checkpoints."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def olmo2_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("olmo2")
    dense, packed = root / "dense", root / "packed"
    config = Olmo2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        attention_bias=True,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(31415)
        model = Olmo2ForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if "norm.weight" in name:
                parameter.uniform_(0.7, 1.3)
            elif name.endswith(".bias"):
                parameter.uniform_(-0.04, 0.04)
        model.save_pretrained(dense, max_shard_size="40KB")
    vocab = {str(i): i for i in range(config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(dense)
    _worker(request.param, dense, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_olmo2_packed_logits_and_interleaved_greedy(olmo2_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", olmo2_checkpoint, device, reference)
    _worker("standalone", olmo2_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())
