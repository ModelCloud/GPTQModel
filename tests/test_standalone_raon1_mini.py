# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Raon1-Mini conversion, streaming RDA and paged MLA together."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import _source_shapes, quantize_checkpoint
from gptqmodel_torch.raon1_mini import StandaloneRaon1Mini


def _fixture(tmp_path, *, steering=True):
    config = {
        "architectures": ["Raon1MiniForCausalLM"], "model_type": "raon1_mini", "hidden_act": "situ",
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 8,
        "head_dim": 4, "vocab_size": 32, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 8, "v_head_dim": 4, "rda_decay_rank": 32, "num_experts": 3,
        "num_experts_per_token": 2, "moe_intermediate_size": 32, "raon_mhc_streams": 4,
        "rda_config": {"rda_layers": [1, 3], "mla_layers": [2], "num_heads": 8, "head_dim": 4},
    }
    if steering:
        config["reasoning_effort_steering"] = {"layers": [2], "alpha": {"high": 0.05, "max": 0.0}, "default": "high"}
    with torch.device("meta"):
        layout = StandaloneRaon1Mini({
            **config, "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
        })
    shapes, _ = _source_shapes(layout)
    fp32 = layout.keep_in_fp32
    rng = torch.Generator().manual_seed(53427)
    dense = {}
    for name, shape in shapes.items():
        dtype = torch.float32 if name.rsplit(".", 1)[-1] in fp32 else torch.bfloat16
        value = torch.randn(shape, generator=rng) * 0.15
        if name.endswith(("norm.weight", "alpha_pre", "alpha_post", "alpha_z")):
            value += 1
        dense[name] = value.to(dtype)
    mxfp8 = dense.copy()
    for name in sorted(dense):
        if ".moe.experts." not in name:
            continue
        weight = (dense[name].float() * 64).to(torch.float8_e4m3fn)
        exponents = torch.randint(119, 123, (weight.size(0), weight.size(1) // 32), dtype=torch.uint8, generator=rng)
        mxfp8[name] = weight
        mxfp8[f"{name}_scale_inv"] = exponents
        exponents = exponents.to(torch.int32) - 127
        dense[name] = torch.ldexp(weight.float().unflatten(-1, (-1, 32)), exponents.unsqueeze(-1)).flatten(-2).bfloat16()
    for source, weights, metadata in (
        ("dense", dense, {}),
        ("mxfp8", mxfp8, {"quantization_config": {"quant_method": "mxfp8", "weight_block_size": [1, 32]}}),
    ):
        directory = tmp_path / source
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config | metadata))
        save_file(weights, directory / "model.safetensors")
    return config


def _greedy(model, tokens, steps, effort=None):
    for _ in range(steps):
        output = model(torch.tensor([tokens]), reasoning_effort=effort).logits
        tokens = [*tokens, output[0, -1].argmax().item()]
    return tokens[-steps:]


@pytest.mark.parametrize(("final", "count", "checksum"), [
    (False, 19434, "067889afc5ee797e3db02ef835d5302385c643995c6d9361f12b296654fad10d"),
    (True, 19439, "bb893c10af7dfc6087695e03bc8403bc2ed98c51fafd734c5d155a8d1ff29067"),
])
def test_released_mxfp8_inventory(final, count, checksum):
    path = Path(__file__).parent / "fixtures" / "ports" / "raon1_mini" / "released_config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 32}
    if final:
        config["reasoning_effort_steering"] = {
            "layers": [12, 14, 16, 18, 20], "alpha": {"high": 0.05}, "default": "high",
        }
    with torch.device("meta"):
        model = StandaloneRaon1Mini(config)
    shapes, projections = _source_shapes(model)
    for key in projections:
        if ".moe.experts." in key:
            rows, width = shapes[key]
            shapes[key + "_scale_inv"] = (rows, width // 32)
    serialized = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert len(shapes) == count
    assert hashlib.sha256(serialized).hexdigest() == checksum


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2", "calibrated"])
def test_mxfp8_conversion_matches_dense_and_keeps_steering(tmp_path, fmt):
    source_config = _fixture(tmp_path)
    for source in ("dense", "mxfp8"):
        calibrated = fmt == "calibrated"
        quantize_checkpoint(
            tmp_path / source, tmp_path / f"packed-{source}", group_size=32,
            checkpoint_format="gptq_v2" if calibrated else fmt,
            calibration_data=[torch.tensor([[1, 3, 5, 7, 9], [2, 3, 1, 7, 8]])] if calibrated else None,
        )
        packed = json.loads((tmp_path / f"packed-{source}" / "config.json").read_text())
        for name in ("num_attention_heads", "num_experts", "num_experts_per_token"):
            assert packed[name] == source_config[name]
    dense = load_file(tmp_path / "packed-dense" / "model.safetensors")
    mxfp8 = load_file(tmp_path / "packed-mxfp8" / "model.safetensors")
    assert dense.keys() == mxfp8.keys()
    for name in dense:
        torch.testing.assert_close(mxfp8[name], dense[name], rtol=0, atol=0)
    model = load_checkpoint(tmp_path / "packed-mxfp8", dtype=torch.bfloat16)
    assert model.model.layers[2].moe.reasoning_effort_steering.dtype == torch.float32
    assert model.model.layers[0].self_attn.A_log.dtype == torch.float32

    ids = torch.tensor([[0, 0, 1, 4, 7], [0, 2, 3, 5, 8]])
    mask = ids.ne(0)
    with torch.inference_mode():
        full = model(ids, attention_mask=mask).logits
        prefix = model(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
        tail = model(ids[:, 3:], attention_mask=mask, cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(tail.logits, full[:, -2:], rtol=0.02, atol=0.006)
        assert torch.equal(tail.logits.argmax(-1), full[:, -2:].argmax(-1))
        assert not torch.equal(full, model(ids, attention_mask=mask, reasoning_effort="max").logits)
        with pytest.raises(ValueError, match="cannot change"):
            model(ids[:, -1:], cache=prefix.cache, use_cache=True, reasoning_effort="max")
        assert prefix.cache.get_seq_length() == 5


def test_dispatch_preserves_recurrent_and_attention_state_on_prefix_reuse(tmp_path):
    _fixture(tmp_path, steering=False)
    quantize_checkpoint(tmp_path / "mxfp8", tmp_path / "packed", group_size=32, checkpoint_format="gptq_v2")
    with torch.inference_mode():
        model = load_checkpoint(tmp_path / "packed", dtype=torch.float32)
        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        prompts = {"a": [1, 4, 5], "b": [1, 4, 7, 2, 7], "c": [1, 4, 5, 6]}
        expected = {req: _greedy(model, ids, 3) for req, ids in prompts.items()}
        got = {req: [] for req in prompts}
        dispatcher.submit("a", prompts["a"], max_new_tokens=3)
        dispatcher.submit("b", prompts["b"], max_new_tokens=3)
        for _ in range(8):
            for req, token, _finished in dispatcher.step():
                got[req].append(token)
        dispatcher.submit("c", prompts["c"], max_new_tokens=3)
        for _ in range(8):
            for req, token, _finished in dispatcher.step():
                got[req].append(token)
        assert got == expected
