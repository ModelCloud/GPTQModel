# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers

from gptqmodel.models.ports.git import GitConfig, GitForCausalLM


@pytest.mark.parametrize("frames", [0, 1, 2])
def test_checkpoint_image_video_logits_cache_and_generation(frames):
    vision = {"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 64,
              "image_size": 8, "patch_size": 4}
    params = {"vision_config": vision, "hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2,
              "intermediate_size": 64, "num_image_with_embedding": 2, "vocab_size": 64,
              "attn_implementation": "eager", "bos_token_id": 1, "eos_token_id": 2}
    ref = transformers.GitForCausalLM(transformers.GitConfig(**params)).eval()
    ours = GitForCausalLM(GitConfig(**params)).eval()
    from gptqmodel_torch.attention_keys import canonicalize_attention_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    ours.load_state_dict(
        {canonicalize_checkpoint_leaf(canonicalize_attention_key(name)): value
         for name, value in ref.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[1, 5, 6], [0, 1, 4]])
    pixels = None if frames == 0 else torch.randn((2, 3, 8, 8) if frames == 1 else (2, frames, 3, 8, 8))
    results = []
    for model in (ref, ours):
        out = model(ids, attention_mask=ids.ne(0), pixel_values=pixels, use_cache=True)
        step = model(ids[:, -1:], cache=out.cache)
        generated = model.generate(ids, attention_mask=ids.ne(0), pixel_values=pixels, max_new_tokens=3)
        results.append((out.logits, step.logits, generated))
    for expected, actual in zip(*results):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
