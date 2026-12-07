# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["default", "linear", "dynamic"])
def packed(tmp_path_factory, request):
    import sentencepiece as spm

    from gptqmodel.models.ports.internlm2.configuration_internlm2 import InternLM2Config
    from gptqmodel.models.ports.internlm2.modeling_internlm2 import InternLM2ForCausalLM

    kind = request.param
    directory = tmp_path_factory.mktemp("internlm2")
    dense = directory / "dense"
    config = InternLM2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads={"default": 1, "linear": 2, "dynamic": 4}[kind],
        bias=kind != "linear",
        tie_word_embeddings=kind == "default",
        max_position_embeddings=8 if kind == "dynamic" else 128,
        rope_parameters={"rope_type": kind, "rope_theta": 8000, **({"factor": 2.5} if kind != "default" else {})},
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(209)
        model = InternLM2ForCausalLM(config).half().eval()
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.uniform_(-0.03, 0.03)
            elif "norm.weight" in name:
                param.uniform_(0.7, 1.3)
        model.save_pretrained(dense, max_shard_size="24KB")
    corpus = directory / "corpus"
    corpus.write_text("the quick brown fox jumps over the lazy dog\n" * 10)
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(dense / "tokenizer"), vocab_size=48, hard_vocab_limit=False, minloglevel=2
    )
    (dense / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "InternLM2Tokenizer"}))
    mode = {"default": "convert", "linear": "calibrate_gptq_v2", "dynamic": "convert_gptq_v2"}[kind]
    return convert_sharded(dense, directory / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_internlm2_packed_and_paged(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)
