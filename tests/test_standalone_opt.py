# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production OPT checkpoint, cache, and paged generation parity."""

import pytest
import torch
from transformers import OPTConfig, OPTForCausalLM

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint
from tests.test_standalone_llama import _worker


@pytest.mark.parametrize(
    ("fmt", "before", "projected", "tied"),
    [
        ("gemm", True, True, True),
        ("gptq_v2", False, False, False),
        ("calibrated", True, True, True),
    ],
)
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@torch.inference_mode()
def test_opt_checkpoint_generation(tmp_path, fmt, before, projected, tied, device):
    torch.manual_seed(123)
    config = OPTConfig(
        vocab_size=48,
        hidden_size=32,
        ffn_dim=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        max_position_embeddings=64,
        word_embed_proj_dim=24 if projected else 32,
        do_layer_norm_before=before,
        tie_word_embeddings=tied,
        enable_bias=before,
        layer_norm_elementwise_affine=before,
        activation_function="relu" if before else "gelu",
    )
    reference = OPTForCausalLM(config).eval()
    source = tmp_path / "source"
    reference.save_pretrained(source, max_shard_size="24KB")
    destination = tmp_path / "packed"
    if fmt == "calibrated":
        _worker("calibrate_gptq_v2", source, "cpu", destination)
    else:
        quantize_checkpoint(source, destination, group_size=16, checkpoint_format=fmt)
    packed = load_checkpoint(destination, device=device)
    reference.to(device)
    assert (packed.get_input_embeddings().weight is packed.lm_head.weight) == tied
    # Compare both decoders on the identical quantized grid. Feeding a basis
    # through each projection reconstructs its linear map, including GPTQ g_idx.
    found = []
    for name, projection in packed.named_modules():
        if hasattr(projection, "qweight"):
            grid = projection(torch.eye(projection.in_features, device=device))
            if projection.bias is not None:
                grid = grid - projection.bias
            reference_name = name
            for canonical, published in (
                (".self_attn.q", ".self_attn.q_proj"),
                (".self_attn.k", ".self_attn.k_proj"),
                (".self_attn.v", ".self_attn.v_proj"),
                (".self_attn.out", ".self_attn.out_proj"),
                (".up", ".fc1"),
                (".down", ".fc2"),
            ):
                if reference_name.endswith(canonical):
                    reference_name = reference_name.removesuffix(canonical) + published
                    break
            reference.get_submodule(reference_name).weight.copy_(grid.T)
            found.append(name)
    assert len(found) == config.num_hidden_layers * 6
    ids = torch.tensor([[1, 1, 4, 5, 6, 7], [3, 4, 8, 9, 10, 11]], device=device)
    mask = ids.ne(1)
    expected = reference(ids, attention_mask=mask).logits
    torch.testing.assert_close(packed(ids, attention_mask=mask).logits[mask], expected[mask])
    torch.testing.assert_close(
        packed(inputs_embeds=reference.get_input_embeddings()(ids), attention_mask=mask).logits[mask], expected[mask]
    )
    state = packed(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
    for start, end in ((3, 5), (5, 6)):
        state = packed(ids[:, start:end], attention_mask=mask[:, :end], cache=state.cache)
        torch.testing.assert_close(state.logits, expected[:, start:end])
    positions = torch.tensor([[0, 3, 5], [1, 2, 4]], device=device)
    torch.testing.assert_close(
        packed(ids[:, -3:], position_ids=positions).logits,
        reference(ids[:, -3:], position_ids=positions).logits,
    )
    dispatcher = packed.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    prompts = {"short": [4, 5, 6], "long": [4, 5, 7, 8, 9]}
    wanted = {}
    for key, prompt in prompts.items():
        dispatcher.submit(key, prompt, max_new_tokens=3)
        wanted[key] = reference.generate(
            torch.tensor([prompt], device=device), max_new_tokens=3, do_sample=False, eos_token_id=None
        )[0, len(prompt) :].tolist()
    decoded = {key: [] for key in prompts}
    for _ in range(16):
        for key, token, _ in dispatcher.step():
            decoded[key].append(token)
        if all(len(tokens) == 3 for tokens in decoded.values()):
            break
    assert decoded == wanted
