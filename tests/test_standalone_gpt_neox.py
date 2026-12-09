# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only GPT-NeoX checkpoint interoperability."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(
    scope="module",
    params=[
        ("convert", True),
        ("convert", False),
        ("convert_gptq", True),
        ("convert_gptq_v2", False),
    ],
    ids=["awq-parallel", "awq-sequential", "gptq-parallel", "gptq-v2-sequential"],
)
def neox_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

    conversion, parallel = request.param
    root = tmp_path_factory.mktemp("neox")
    config = GPTNeoXConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
        use_parallel_residual=parallel,
        attention_bias=parallel,
        tie_word_embeddings=not parallel,
        rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.25, "rope_theta": 8000.0},
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(409)
        model = GPTNeoXForCausalLM(config).half().eval()
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.uniform_(-0.06, 0.06)
        model.save_pretrained(root / "dense", max_shard_size="40KB")
    vocab = {str(i): i for i in range(config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(root / "dense")
    _worker(conversion, root / "dense", "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_packed_gpt_neox_matches_production(neox_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", neox_checkpoint, device, reference)
    _worker("standalone", neox_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


@pytest.mark.parametrize(("checkpoint_format", "message"), [
    ("gemm", "Projection 30 x 90"),
    ("gptq", "Standard INT4 GPTQ requires input and output widths divisible by eight"),
    ("gptq_v2", "Standard INT4 GPTQ requires input and output widths divisible by eight"),
])
def test_gpt_neox_rejects_unaligned_fused_projection(tmp_path, checkpoint_format, message):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source, packed = tmp_path / "dense", tmp_path / "packed"
    source.mkdir()
    config = {
        "model_type": "gpt_neox",
        "hidden_size": 30,
        "intermediate_size": 64,
        "vocab_size": 96,
        "num_attention_heads": 3,
        "num_hidden_layers": 1,
        "rotary_pct": 0.4,
    }
    (source / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        quantize_checkpoint(source, packed, group_size=-1, checkpoint_format=checkpoint_format)
    assert not packed.exists()
