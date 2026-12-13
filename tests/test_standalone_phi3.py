# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-3 fused projection checkpoint import and quantized inference parity."""

import json

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint


@pytest.mark.parametrize(("fmt", "window"), [("gemm", None), ("gptq", 4)])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@torch.inference_mode()
def test_phi3_packed_projection_logits_and_generation(tmp_path, fmt, window, device):
    torch.manual_seed(441)
    config = Phi3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        original_max_position_embeddings=32,
        sliding_window=window,
        pad_token_id=0,
        eos_token_id=2,
    )
    reference = Phi3ForCausalLM(config).eval()
    source = tmp_path / "source"
    reference.save_pretrained(source, max_shard_size="24KB")
    model = load_checkpoint(
        quantize_checkpoint(source, tmp_path / "packed", group_size=16, checkpoint_format=fmt), device=device
    )
    reference.to(device)
    # Reconstruct dense weights for the production decoder on the identical packed grid.
    names = set()
    for name, projection in model.named_modules():
        if hasattr(projection, "qweight"):
            owner, leaf = name.rsplit(".", 1)
            if leaf in ("gate", "up"):
                fused = reference.get_submodule(owner + ".gate_up_proj").weight
                weight = fused.chunk(2, dim=0)[int(leaf == "up")]
            elif leaf == "fused_qkv":
                weight = reference.get_submodule(owner + ".qkv_proj").weight
            elif leaf == "out":
                weight = reference.get_submodule(owner + ".o_proj").weight
            elif leaf == "down":
                weight = reference.get_submodule(owner).down_proj.weight
            else:
                weight = reference.get_submodule(name).weight
            weight.copy_(projection(torch.eye(projection.in_features, device=device)).T)
            names.add(name)
    assert names == {
        f"model.layers.{i}.{name}"
        for i in range(2)
        for name in ("self_attn.fused_qkv", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")
    }
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7, 8, 9]], device=device)
    padding = ids.ne(0)
    positions = (padding.long().cumsum(-1) - 1).clamp_min(0)
    expected = reference(ids, attention_mask=padding, position_ids=positions).logits
    actual = model(ids, attention_mask=padding, position_ids=positions).logits
    torch.testing.assert_close(actual[padding], expected[padding], atol=2e-5, rtol=1e-4)
    cache = None
    for start, end in ((0, 4), (4, 7), (7, 8)):
        out = model(
            ids[:, start:end],
            attention_mask=padding[:, :end],
            position_ids=positions[:, start:end],
            cache=cache,
            use_cache=True,
        )
        visible = padding[:, start:end]
        torch.testing.assert_close(out.logits[visible], expected[:, start:end][visible], atol=2e-5, rtol=1e-4)
        cache = out.cache
    dispatcher = model.continuous_dispatch(page_size=2, max_batch_size=2)
    prompts = {"first": [1, 3, 4], "second": [1, 3, 8, 7, 6]}
    actual = {key: [] for key in prompts}
    expected = {}
    for key, prompt in prompts.items():
        dispatcher.submit(key, prompt, max_new_tokens=3)
        expected[key] = reference.generate(
            torch.tensor([prompt], device=device), max_new_tokens=3, do_sample=False, eos_token_id=None
        )[0, len(prompt) :].tolist()
    for _ in range(16):
        for key, token, _ in dispatcher.step():
            actual[key].append(token)
        if actual == expected:
            break
    assert actual == expected
    config_json = source / "config.json"
    invalid = json.loads(config_json.read_text())
    invalid["original_max_position_embeddings"] = 16
    invalid["rope_parameters"] = {"rope_type": "longrope", "short_factor": [1.0], "long_factor": [2.0] * 4}
    config_json.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="short_factor requires one value per rotary frequency"):
        quantize_checkpoint(source, tmp_path / "unsupported", group_size=16)


@pytest.mark.parametrize("fmt", ["gemm", "gptq", "gptq_v2"])
@pytest.mark.parametrize("fused_leaf", ["gate_up_proj", "fused_gate_up"])
@torch.inference_mode()
def test_phi3_legacy_packed_gate_up_reloads_per_layer(tmp_path, fmt, fused_leaf):
    from safetensors.torch import save_file

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    source = tmp_path / "source"
    torch.manual_seed(682)
    config = Phi3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    Phi3ForCausalLM(config).save_pretrained(source)
    packed = quantize_checkpoint(source, tmp_path / "split", group_size=16, checkpoint_format=fmt)
    original = load_checkpoint(packed)
    state = dict(checkpoint_tensors(packed))
    prefix = "model.layers.0.mlp."
    # A real descriptor for each packed layout, including legacy exports
    # containing an explicit shared activation-order map.
    for part in ("qweight", "qzeros", "scales", "g_idx"):
        gate = state.pop(prefix + "gate." + part, None)
        if gate is None:
            continue
        up = state.pop(prefix + "up." + part)
        if part == "g_idx":
            assert torch.equal(gate, up)
            merged = gate
        else:
            merged = torch.cat((gate, up), dim=1)
        state[f"{prefix}{fused_leaf}.{part}"] = merged
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    metadata = json.loads((packed / "config.json").read_text())
    metadata["quantization_config"]["true_sequential"] = True
    (legacy / "config.json").write_text(json.dumps(metadata))
    save_file(state, legacy / "model.safetensors")
    restored = load_checkpoint(legacy)
    ids = torch.tensor([[1, 8, 9, 5]])
    assert hasattr(restored.model.layers[0].mlp, "fused_gate_up")
    assert restored.checkpoint_export_key("model.layers.0.mlp.fused_gate_up.weight") == (
        "model.layers.0.mlp.gate_up_proj.weight"
    )
    assert hasattr(restored.model.layers[1].mlp, "gate")
    torch.testing.assert_close(restored(ids).logits, original(ids).logits)

    state[prefix + "gate.qweight"] = state[f"{prefix}{fused_leaf}.qweight"].clone()
    save_file(state, legacy / "model.safetensors")
    with pytest.raises(ValueError, match="Unexpected|Conflicting"):
        load_checkpoint(legacy)

    state.pop(prefix + "gate.qweight")
    other_leaf = "fused_gate_up" if fused_leaf == "gate_up_proj" else "gate_up_proj"
    state[f"{prefix}{other_leaf}.qweight"] = state[f"{prefix}{fused_leaf}.qweight"].clone()
    save_file(state, legacy / "model.safetensors")
    with pytest.raises(ValueError, match="Unexpected|Conflicting"):
        load_checkpoint(legacy)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_phi3_converted_split_checkpoint_loads_in_production(tmp_path, device):
    from safetensors.torch import load_file

    from tests.test_llama_local_port import save_tokenizer
    from tests.test_standalone_llama import _worker, assert_greedy_decoding

    source, packed = tmp_path / "source", tmp_path / "packed"
    torch.manual_seed(762)
    config = Phi3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    Phi3ForCausalLM(config).half().save_pretrained(source, max_shard_size="48KB")
    save_tokenizer(source)
    _worker("convert_gptq_v2", source, "cpu", packed)
    standalone, production = tmp_path / "standalone", tmp_path / "production"
    _worker("standalone", packed, device, standalone)
    _worker("reference", packed, device, production)
    expected = load_file(production.with_suffix(".safetensors"))["logits"]
    for value in load_file(standalone.with_suffix(".safetensors")).values():
        torch.testing.assert_close(value, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(standalone, production)


@torch.inference_mode()
def test_phi3_legacy_awq_word_crosses_gate_up_boundary(tmp_path):
    from safetensors.torch import save_file

    from gptqmodel_torch.awq import dequantize_gemm
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    config = Phi3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=20,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    torch.manual_seed(346)
    reference = Phi3ForCausalLM(config).eval()
    metadata = config.to_dict()
    metadata["quantization_config"] = {"quant_method": "awq", "version": "gemm", "bits": 4, "group_size": -1}
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    state = dict(reference.state_dict())
    for name, module in reference.named_modules():
        if not name.startswith("model.layers.") or not isinstance(module, torch.nn.Linear):
            continue
        values = quantize_awq_weight(state.pop(name + ".weight"), group_size=-1)
        state.update({name + "." + key: value for key, value in values.items()})
        dense = dequantize_gemm(values["qweight"], values["qzeros"], values["scales"], 4, -1)
        module.weight.copy_(dense.T)
    save_file(state, tmp_path / "model.safetensors")
    ids = torch.tensor([[1, 4, 6, 8]])
    restored = load_checkpoint(tmp_path)
    torch.testing.assert_close(restored(ids).logits, reference(ids).logits, atol=2e-5, rtol=1e-4)
