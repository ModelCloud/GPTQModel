# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["internlm3", "iquestcoder"])
def packed_variant(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    family = request.param
    root = tmp_path_factory.mktemp(family)
    dense = root / "dense"
    bias = family == "internlm3"
    config = AutoConfig.for_model(
        family,
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        attention_bias=bias,
        mlp_bias=bias,
    )
    torch.manual_seed(513)
    model = AutoModelForCausalLM.from_config(config)
    assert type(model).__name__ == "LlamaForCausalLM"
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if name.endswith(".bias"):
                tensor.uniform_(-0.2, 0.2)
    model.half().save_pretrained(dense, max_shard_size="48KB")
    path = dense / "config.json"
    payload = json.loads(path.read_text())
    payload.pop("rms_norm_eps", None)
    if bias:
        payload["qkv_bias"] = payload.pop("attention_bias", True)
        payload["bias"] = payload.pop("mlp_bias", True)
    path.write_text(json.dumps(payload))
    vocab = {str(i): i for i in range(config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(dense)
    _worker("convert", dense, "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_llama_variant_matches_production(packed_variant, device, tmp_path):
    reference, standalone = tmp_path / "reference.json", tmp_path / "standalone.json"
    _worker("reference", packed_variant, device, reference)
    _worker("standalone", packed_variant, device, standalone)
    logits = load_file(reference.with_suffix(".safetensors"))["logits"]
    for result in load_file(standalone.with_suffix(".safetensors")).values():
        torch.testing.assert_close(result, logits, atol=1e-3, rtol=2e-3)
    assert json.loads(standalone.read_text()) == json.loads(reference.read_text())


def test_internlm3_rejects_disagreeing_bias_configuration():
    from gptqmodel_torch.llama import decoder_class

    config = {"model_type": "internlm3", "qkv_bias": True, "bias": False}
    with pytest.raises(ValueError, match="qkv_bias and bias"):
        decoder_class(config)(config)
