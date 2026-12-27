# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare standalone GPT-J's interleaved rotary and biased output head to production."""


import pytest
import torch

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module")
def packed_gptj(tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import GPTJConfig, GPTJForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("gptj")
    source = root / "source"
    config = GPTJConfig(
        vocab_size=96,
        n_embd=64,
        n_inner=128,
        n_head=4,
        n_layer=2,
        rotary_dim=8,
        n_positions=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(412)
    model = GPTJForCausalLM(config)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.Linear)) and module.bias is not None:
                module.bias.uniform_(-0.0625, 0.0625)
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
def test_gptj_cached_logits_and_interleaved_greedy(packed_gptj, device, tmp_path):
    from safetensors.torch import load_file

    reference, actual = tmp_path / "reference.json", tmp_path / "actual.json"
    _worker("reference", packed_gptj, device, reference)
    _worker("standalone", packed_gptj, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


@torch.inference_mode()
def test_gptj_token_types_and_float_logits(packed_gptj):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed_gptj, device="cpu", dtype=torch.float16)
    ids = torch.tensor([[1, 4, 6]])
    types = torch.tensor([[1, 1, 0]])
    embeddings = model.transformer.token_embedding(ids) + model.transformer.token_embedding(types)
    actual = model(input_ids=ids, token_type_ids=types).logits
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, model(inputs_embeds=embeddings).logits, atol=0, rtol=0)
