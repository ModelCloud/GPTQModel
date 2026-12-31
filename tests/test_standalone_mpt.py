# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MPT sharded conversion, packed causal decoding and cache layout."""

import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["released", "clipped"])
def packed(request, tmp_path_factory):
    from transformers import MptConfig, MptForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    folder = tmp_path_factory.mktemp(f"mpt_{request.param}")
    source = folder / "dense"
    clipped = request.param == "clipped"
    config = MptConfig(
        vocab_size=96,
        d_model=96,
        n_heads=6 if clipped else 4,
        n_layers=2,
        max_seq_len=64,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=not clipped,
        attn_config={
            "alibi_bias_max": 16 if clipped else 8,
            "clip_qkv": 0.12 if clipped else None,
            "softmax_scale": 0.37 if clipped else None,
        },
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(823)
        model = MptForCausalLM(config).half().eval()
        model.save_pretrained(source, max_shard_size="48KB")
    if not clipped:
        file = source / "config.json"
        raw = json.loads(file.read_text())
        raw["architectures"] = ["MPTForCausalLM"]
        file.write_text(json.dumps(raw))
    save_tokenizer(source)
    return convert_sharded(source, folder / "packed", "calibrate_gptq_v2" if clipped else "convert")


def test_native_mpt_masks_packed_training_sequences_when_enabled():
    from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
    from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM

    torch.manual_seed(11)
    config = MptConfig(
        d_model=32, n_heads=4, n_layers=2, vocab_size=128, max_seq_len=128,
        attn_config={"attn_uses_sequence_id": True}, attn_implementation="eager",
    )
    model = MptForCausalLM(config).train()
    ids = torch.tensor([[22, 32, 42, 52, 19, 29, 39, 49]])
    types = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    opts = {"use_cache": False}
    with torch.no_grad():
        expected = torch.cat(
            [model(part, token_type_ids=torch.zeros_like(part), **opts).logits for part in ids.split(4, dim=1)],
            dim=1,
        )
        actual = model(ids, token_type_ids=types, **opts).logits
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
        ids[0, 0] = 63
        changed = model(ids, token_type_ids=types, **opts).logits
        torch.testing.assert_close(changed[:, 4:], actual[:, 4:], atol=0, rtol=0)
        with pytest.raises(ValueError, match="token_type_ids"):
            model(ids, **opts)
        prefix = model(ids[:, :4], token_type_ids=types[:, :4], use_cache=True)
        cached = model(ids[:, 4:], cache=prefix.cache, token_type_ids=types, use_cache=True).logits
        torch.testing.assert_close(cached, expected[:, 4:], atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_packed_matches_production(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device)


@torch.inference_mode()
def test_padding_explicit_positions_and_context_limit(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu", dtype=torch.float16)
    reference = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[0, 0, 5, 6, 12], [5, 6, 0, 8, 7]])
    mask = ids.ne(0)
    positions = torch.tensor([[0, 0, 40, 41, 42], [12, 13, 13, 14, 15]])
    expected = reference(input_ids=ids, attention_mask=mask, position_ids=positions).logits
    actual = model(input_ids=ids, attention_mask=mask, position_ids=positions).logits
    torch.testing.assert_close(actual[mask], expected[mask], atol=1e-3, rtol=2e-3)
    with pytest.raises(ValueError, match="max_seq_len"):
        model(input_ids=torch.ones(1, 65, dtype=torch.long))


@pytest.mark.parametrize(
    "option",
    [
        {"attn_config": {"attn_type": "multiquery_attention"}},
        {"attn_config": {"prefix_lm": True}},
        {"no_bias": False},
        {"expansion_ratio": 2},
    ],
)
def test_reject_unimplemented_layout(option):
    from gptqmodel_torch.mpt import StandaloneMpt

    with pytest.raises(ValueError, match="multihead ALiBi"):
        StandaloneMpt({"model_type": "mpt", **option})


def test_ragged_alibi_keys_match_each_independent_row():
    from gptqmodel_torch.mpt_layers import build_mpt_alibi_tensor

    lengths = [17, 2, 6]
    bias = build_mpt_alibi_tensor(6, max(lengths), 7, row_lengths=lengths)
    for row, length in enumerate(lengths):
        expected = build_mpt_alibi_tensor(6, length, 7)
        torch.testing.assert_close(bias[row, :, :, :length], expected, atol=0, rtol=0)


def test_released_7b_shapes_and_tied_head():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.mpt import StandaloneMpt

    cfg = {
        "model_type": "mpt",
        "architectures": ["MPTForCausalLM"],
        "d_model": 4096,
        "n_heads": 32,
        "n_layers": 32,
        "vocab_size": 50432,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneMpt(cfg)
    shapes = _source_shapes(model)[0]
    assert len(shapes) == 195
    assert model.lm_head.weight is model.transformer.token_embedding.weight
    assert shapes["transformer.blocks.31.self_attn.fused_qkv.weight"] == (12288, 4096)
    assert shapes["transformer.blocks.31.mlp.up.weight"] == (16384, 4096)


def test_native_mpt_builds_alibi_only_for_live_keys_or_static_capacity():
    from transformers import StaticCache

    from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
    from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM

    torch.manual_seed(19)
    config = MptConfig(d_model=32, n_heads=4, n_layers=2, vocab_size=96, max_seq_len=256)
    model = MptForCausalLM(config).eval()
    short = MptForCausalLM(MptConfig.from_dict({**config.to_dict(), "max_seq_len": 12})).eval()
    short.load_state_dict(model.state_dict(), strict=True)
    ids = torch.tensor([[10, 11, 12, 13]])
    lengths = []
    hook = model.transformer.blocks[0].self_attn.register_forward_pre_hook(
        lambda _, args: lengths.append(args[1].size(-1))
    )
    try:
        with torch.inference_mode():
            initial = model(ids[:, :3], use_cache=True)
            decoded = model(ids[:, 3:], cache=initial.cache, use_cache=True)
            fixed = model(ids, cache=StaticCache(config=config, max_cache_len=12), use_cache=True)
            expected = short(ids, use_cache=False).logits
        torch.testing.assert_close(decoded.logits[:, -1], expected[:, -1], atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(fixed.logits, expected, atol=2e-7, rtol=1e-5)
        assert lengths == [3, 4, 12]
    finally:
        hook.remove()
