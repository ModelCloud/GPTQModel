# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["origin", "dynamic"])
def packed(tmp_path_factory, request):
    import sentencepiece as spm

    from gptqmodel.models.ports.internlm.configuration_internlm import InternLMConfig
    from gptqmodel.models.ports.internlm.modeling_internlm import InternLMForCausalLM

    kind = request.param
    directory = tmp_path_factory.mktemp("internlm")
    dense = directory / "dense"
    config = InternLMConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        bias=kind == "dynamic",
        max_position_embeddings=8 if kind == "dynamic" else 128,
        rotary={"type": kind, "base": 8000, "scaling_factor": 2.5},
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(207)
        model = InternLMForCausalLM(config).half().eval()
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.uniform_(-0.03, 0.03)
            elif "norm.weight" in name:
                param.uniform_(0.7, 1.3)
        # Check both original and below-threshold dynamic rotation against a
        # checkpoint-owned frequency buffer that can't be reconstructed from config.
        model.model.layers[0].self_attn.rotary_emb.inv_freq.mul_(1.125)
        model.save_pretrained(dense, max_shard_size="24KB")

    corpus = directory / "corpus"
    corpus.write_text("the quick brown fox jumps over the lazy dog\n" * 10)
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(dense / "tokenizer"), vocab_size=48, hard_vocab_limit=False, minloglevel=2,
    )
    (dense / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "InternLMTokenizer"}))
    mode = "convert" if kind == "origin" else "calibrate_gptq_v2"
    return convert_sharded(dense, directory / "packed", mode)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_internlm_packed_and_paged(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


@torch.inference_mode()
def test_internlm_retries_rejected_step(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed)
    tokens = torch.tensor([[1, 2, 3]])
    cache = model(tokens[:, :2], use_cache=True).cache
    previous = cache.positions
    layers = cache.layers
    with pytest.raises(ValueError, match="2-D attention_mask must cover"):
        model(tokens[:, 2:], attention_mask=torch.ones(1, 1), cache=cache, use_cache=True)
    # This gets as far as the attention call after the new key and value have
    # been produced, which exercises rollback after a layer starts.
    with pytest.raises(RuntimeError):
        model(tokens[:, 2:], attention_mask=torch.ones(1, 1, 1, 4, dtype=torch.bool), cache=cache, use_cache=True)
    assert cache.get_seq_length() == 2
    assert cache.positions is previous
    assert cache.layers is layers
    result = model(tokens[:, 2:], attention_mask=torch.ones_like(tokens), cache=cache, use_cache=True)
    assert result.cache is cache
    assert cache.get_seq_length() == 3
    fresh = model(tokens[:, :2], use_cache=True).cache
    expected = model(tokens[:, 2:], attention_mask=torch.ones_like(tokens), cache=fresh, use_cache=True).logits
    torch.testing.assert_close(result.logits, expected, rtol=0, atol=0)


def test_internlm_release_inventory():
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.llama import decoder_class

    # internlm/internlm-chat-7b at 4e2d2e185058a4cbaa2377ba1bb993eb599ce492
    config = {
        "model_type": "internlm",
        "architectures": ["InternLMForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "vocab_size": 103168,
        "max_position_embeddings": 2048,
        "bias": True,
        "quantization_config": {
            "quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm", "zero_point": True,
        },
    }
    with torch.device("meta"):
        decoder = decoder_class(config)(config)
    names = set(decoder.state_dict())
    projections = calibration_plan("internlm").projection_keys(decoder)
    for weight in projections:
        owner = weight.removesuffix(".weight")
        names.difference_update(f"{owner}.{slot}" for slot in ("qweight", "qzeros", "scales"))
    names.update(projections)
    assert len(names) == 451
    assert hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest() == (
        "37c3702d8a1d62d365080567ae9544c97bcf23586eeabd9772b0ed7b78a76c3d"
    )
