# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only parity for packed GPT-2 checkpoints."""


import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def gpt2_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("gpt2")
    dense, packed = root / "dense", root / "packed"
    config = GPT2Config(
        vocab_size=96,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_inner=96,
        scale_attn_by_inverse_layer_idx=True,
        reorder_and_upcast_attn=request.param != "convert",
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(31415)
        model = GPT2LMHeadModel(config).half().eval()
        for name, parameter in model.named_parameters():
            if name.endswith(("ln_f.weight", "ln_1.weight", "ln_2.weight")):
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
def test_gpt2_packed_logits_and_interleaved_greedy(gpt2_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", gpt2_checkpoint, device, reference)
    _worker("standalone", gpt2_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


def test_conv1d_conversion_transposes_every_packed_projection(monkeypatch, tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    from gptqmodel_torch import checkpoint
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    source, target = tmp_path / "dense", tmp_path / "packed"
    torch.manual_seed(511)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_embd=32, n_layer=1, n_head=4, n_inner=64, n_positions=32))
    model.half().save_pretrained(source)
    # Keep both the converter's output tiles and each Conv1D source row read small.
    monkeypatch.setattr(checkpoint, "_TILE_BYTES", 1024)
    checkpoint.quantize_checkpoint(source, target, group_size=16)
    state = load_file(target / "model.safetensors")
    from gptqmodel_torch.attention_keys import canonicalize_attention_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key

    for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
        owner = "transformer.h.0." + name
        source_weights = model.get_submodule(owner).weight.detach()
        expected = quantize_awq_weight(source_weights.T.contiguous(), group_size=16)
        target_owner = canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(owner)))
        for suffix, tensor in expected.items():
            torch.testing.assert_close(state[target_owner + "." + suffix], tensor, atol=0, rtol=0)
