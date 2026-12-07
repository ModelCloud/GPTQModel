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
            reference.get_submodule(name).weight.copy_(projection(torch.eye(projection.in_features, device=device)).T)
            names.add(name)
    assert names == {
        f"model.layers.{i}.{name}"
        for i in range(2)
        for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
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
    invalid["rope_parameters"] = {"rope_type": "longrope", "short_factor": [1.0] * 4, "long_factor": [2.0] * 4}
    config_json.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="fixed default rotary"):
        quantize_checkpoint(source, tmp_path / "unsupported", group_size=16)
