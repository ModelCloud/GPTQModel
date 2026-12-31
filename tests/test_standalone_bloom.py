# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only parity for packed BLOOM checkpoints."""


import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def bloom_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import BloomConfig, BloomForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("bloom")
    dense, packed = root / "dense", root / "packed"
    config = BloomConfig(
        vocab_size=96,
        hidden_size=96,
        n_layer=2,
        n_head=6,
        apply_residual_connection_post_layernorm=request.param != "convert",
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(31415)
        model = BloomForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if "norm.weight" in name or name.endswith("ln_f.weight"):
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
def test_bloom_packed_logits_and_interleaved_greedy(bloom_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", bloom_checkpoint, device, reference)
    _worker("standalone", bloom_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


@torch.inference_mode()
def test_bloom_alibi_uses_per_row_visible_key_positions(bloom_checkpoint):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    reference = GPTQModel.load(
        str(bloom_checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    model = load_checkpoint(bloom_checkpoint, device="cpu", dtype=torch.float16)
    tokens = torch.tensor([[0, 0, 5, 9, 1, 0, 14, 2], [0, 7, 3, 4, 0, 8, 5, 9]])
    padding = tokens.ne(0).long()
    expected = reference(tokens, attention_mask=padding, use_cache=False).logits
    actual = model(tokens, attention_mask=padding).logits
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
    cache = None
    for start, end in ((0, 4), (4, 5), (5, 8)):
        result = model(tokens[:, start:end], attention_mask=padding[:, :end], cache=cache, use_cache=True)
        # Padding query outputs depend on the number of physically present columns,
        # so compare the real tokens that the prompts actually contain.
        visible = padding[:, start:end].bool()
        torch.testing.assert_close(result.logits[visible], expected[:, start:end][visible], atol=1e-3, rtol=2e-3)
        cache = result.cache
