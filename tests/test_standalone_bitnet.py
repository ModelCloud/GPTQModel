# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitNet online latent-weight conversion, reload and independent cached decoding."""

import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=[False, True], ids=["dense", "online"])
def packed(request, tmp_path_factory):
    from transformers import BitNetConfig, BitNetForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    path = tmp_path_factory.mktemp("bitnet")
    source = path / "source"
    cfg = BitNetConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(314)
        model = BitNetForCausalLM(cfg).to(torch.bfloat16 if request.param else torch.float16).eval()
        model.save_pretrained(source, max_shard_size="44KB")
    save_tokenizer(source)
    if request.param:
        config = json.loads((source / "config.json").read_text())
        config["quantization_config"] = {
            "quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "online",
        }
        (source / "config.json").write_text(json.dumps(config))
    result = convert_sharded(source, path / "packed", "convert")
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    tensors = dict(checkpoint_tensors(result))
    assert json.loads((result / "config.json").read_text()).get("bitnet_online", False) == request.param
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    for name, weight in model.named_parameters():
        if name.endswith("_proj.weight"):
            if request.param:
                scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
                weight = ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)
            # The standalone runtime registers the canonical projection slots
            # while the stock BitNet module keeps the released ``*_proj`` names.
            canonical = canonicalize_checkpoint_leaf(canonicalize_attn_key(name))
            for suffix, value in quantize_awq_weight(weight.detach(), group_size=32).items():
                assert torch.equal(tensors[canonical.removesuffix("weight") + suffix], value)
    return result


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_packed_bitnet_decoding(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_prepacked_bitnet_is_rejected():
    from gptqmodel_torch.bitnet_ops import normalize_online_source

    with pytest.raises(ValueError, match="dense online"):
        normalize_online_source({"quantization_config": {"quant_method": "bitnet", "quantization_mode": "offline"}})


def test_bfloat16_latent_tiles_share_the_projection_scale():
    from types import SimpleNamespace

    from gptqmodel_torch.bitnet import _TernaryProjection

    source = torch.tensor([[0.2, -0.1], [2.0, -1.0]], dtype=torch.bfloat16)
    prepared = _TernaryProjection(SimpleNamespace(load=lambda: source, shape=source.shape, wire=None))
    assert prepared.dtype == source.dtype
    mean = source.float().abs().mean()
    expected = ((source.float() / mean).round().clamp(-1, 1) * mean).bfloat16()
    for row in range(2):
        assert torch.equal(prepared.load(rows=(row, row + 1)), expected[row:row + 1])


@torch.inference_mode()
def test_packed_bitnet_sdpa(packed):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn
    from gptqmodel_torch import load_checkpoint

    expected = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
    ).model.eval()
    actual = load_checkpoint(packed, device="cpu", dtype=torch.float16)
    actual.set_attn_implementation("sdpa")
    prompt = torch.tensor([[1, 6, 4, 3, 2]])
    a, b = actual(prompt, use_cache=True), expected(prompt, use_cache=True)
    torch.testing.assert_close(a.logits, b.logits, atol=1e-3, rtol=2e-3)
    token = torch.tensor([[7]])
    torch.testing.assert_close(
        actual(token, cache=a.cache).logits, expected(token, cache=b.cache).logits, atol=1e-3, rtol=2e-3,
    )
