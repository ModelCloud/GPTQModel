# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer checkpoint layout, independent logits, and per-request hash state."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _upstream_config(axial, *, seed=17):
    from transformers import AutoConfig

    return AutoConfig.for_model(
        "reformer", is_decoder=True, vocab_size=64, hidden_size=32, feed_forward_size=64,
        attn_layers=["local", "lsh"], num_attention_heads=4, attention_head_size=8,
        local_attn_chunk_length=4, lsh_attn_chunk_length=4, hash_seed=seed, num_hashes=2,
        num_buckets=[2, 4], axial_pos_shape=[4, 8], axial_pos_embds_dim=[16, 16],
        max_position_embeddings=32, axial_pos_embds=axial,
    )


@pytest.mark.parametrize(("fmt", "axial"), [("gemm", True), ("gptq_v2", False)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_reformer_packed_chunking_cached_decoding_and_dispatch(tmp_path, fmt, axial, device):
    from transformers import AutoModelForCausalLM

    from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead

    config = _upstream_config(axial)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(115)
        upstream = AutoModelForCausalLM.from_config(config).eval()
        upstream.lm_head.decoder.bias.uniform_(-0.07, 0.07)
    src = tmp_path / "source"
    src.mkdir()
    config.to_json_file(src / "config.json")
    weights = {key: value.detach().clone() for key, value in upstream.state_dict().items()}
    if fmt == "gptq_v2":
        # Integrated exports may keep only the alias for the projection bias.
        weights["lm_head.bias"] = weights.pop("lm_head.decoder.bias")
    else:
        # Enwik8 includes legacy scalar mask buffers with the released values.
        prefix = "reformer.encoder.layers.1.attention.self_attention"
        weights[f"{prefix}.mask_value_float32"] = torch.tensor(-1e9)
        weights[f"{prefix}.self_mask_value_float16"] = torch.tensor(-1e3)
        assert not torch.equal(weights["lm_head.bias"], weights["lm_head.decoder.bias"])
    save_file(weights, src / "model.safetensors")

    out = tmp_path / "packed"
    quantize_checkpoint(src, out, group_size=16, checkpoint_format=fmt)
    tensors = dict(checkpoint_tensors(out))
    assert sum(name.endswith(".qweight") for name in tensors) == 11
    assert "lm_head.bias" not in tensors
    assert not any("mask_value" in name for name in tensors)
    torch.testing.assert_close(tensors["lm_head.decoder.bias"], upstream.lm_head.decoder.bias, atol=0, rtol=0)
    for name, weight in weights.items():
        if name in tensors:
            torch.testing.assert_close(tensors[name], weight, atol=0, rtol=0)
    dense = unpack_weights(tensors, fmt, 16, torch.float32)
    dense["lm_head.bias"] = dense["lm_head.decoder.bias"]
    upstream.load_state_dict(dense, strict=True)
    upstream.to(device)
    reference = ReformerModelWithLMHead(ReformerConfig.from_dict(config.to_dict())).to(device).eval()
    reference.load_state_dict(dense, strict=True)
    packed = load_checkpoint(out, device=device)
    prompts = [
        torch.tensor([[1, 5, 7]], device=device),
        torch.tensor([[1, 5, 7, 4, 6, 8, 10, 12, 14]], device=device),
        torch.tensor([[1, 5, 7, 4]], device=device),
    ]
    masked = prompts[1].clone()
    masked[:, :2] = 0
    mask = masked.ne(0)
    reference_logits = upstream(masked, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(
        packed(masked, attention_mask=mask).logits, reference_logits, atol=5e-6, rtol=8e-5,
    )

    expected = {}
    for step, prompt in enumerate(prompts):
        want = reference(prompt, use_cache=True)
        got = packed(prompt, use_cache=True)
        generated = []
        for decode in range(5):
            torch.testing.assert_close(got.logits, want.logits, atol=5e-6, rtol=8e-5)
            if decode == 4:
                break
            token = want.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
            want = reference(token, cache=want.cache)
            got = packed(token, cache=got.cache)
        expected[step] = generated
    dispatcher = packed.continuous_dispatch(page_size=2, max_batch_size=3)
    generated = {key: [] for key in expected}
    for i in range(6):
        if i < len(prompts):
            dispatcher.submit(i, prompts[i].flatten().tolist(), max_new_tokens=4)
        for key, token, done in dispatcher.step():
            generated[key].append(token)
            assert done == (len(generated[key]) == 4)
        if i == 1:
            a, b = (dispatcher._active[row] for row in (0, 1))
            assert set(a.pages).isdisjoint(b.pages)
            assert not a.context.states_cache and not b.context.states_cache
            assert all(page.layers for page in a.pages + b.pages)
    assert generated == expected
    assert not dispatcher._prefix


def test_reformer_rejects_an_unknown_legacy_mask_value(tmp_path):
    from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead

    config = ReformerConfig.from_dict(_upstream_config(False).to_dict())
    config.to_json_file(tmp_path / "config.json")
    tensors = {key: value.clone() for key, value in ReformerModelWithLMHead(config).state_dict().items()}
    tensors["reformer.encoder.layers.0.attention.self_attention.mask_value_float32"] = torch.tensor(-3654.0)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid legacy Reformer mask constant"):
        quantize_checkpoint(tmp_path, tmp_path / "packed", group_size=16)
    assert not (tmp_path / "packed").exists()
