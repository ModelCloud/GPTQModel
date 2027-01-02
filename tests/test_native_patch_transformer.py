# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native shared vision encoder checkpoint and patch-grid invariants."""

import pytest
import torch

from gptqmodel_torch.vision_transformer import VISION_PRESETS, vision_transformer


@pytest.mark.parametrize("name", sorted(VISION_PRESETS))
def test_intermediate_patches_follow_dynamic_padding_and_skip_prefix(name):
    opts = {"num_heads": 4, "embed_dim": 16, "mlp_ratio": 2, "img_size": 32, "depth": 3,
            "dynamic_img_size": True, "dynamic_img_pad": True}
    model = vision_transformer(name, **opts).eval()
    images = torch.randn(2, 3, 19, 43)
    final, layers = model.forward_intermediates(images, indices=[-2])
    height, width = ((size + p - 1) // p for size, p in zip(images.shape[-2:], model.patch_embed.patch_size))
    assert layers[0].shape == (2, 16, height, width)
    assert final.size(1) == height * width + model.num_prefix_tokens
    torch.testing.assert_close(layers[0].flatten(2).transpose(1, 2), model.penultimate_patches(images))
    torch.testing.assert_close(final, model.forward_features(images))


@pytest.mark.parametrize("pool", ["avg", "max", "avgmax"])
@pytest.mark.parametrize("include_prefix", [True, False])
def test_reduction_checkpoint_normalizes_after_pooling(pool, include_prefix):
    model = vision_transformer("vit_tiny_patch16_224", depth=1, embed_dim=8, num_heads=2, reg_tokens=2,
                               global_pool=pool, pool_include_prefix=include_prefix, num_classes=3)
    weights = model.state_dict()
    assert "fc_norm.weight" in weights and "norm.weight" not in weights
    features = torch.randn(2, 7, 8)
    patches = features if include_prefix else features[:, 3:]
    avg, maximum = patches.mean(1), patches.max(1).values
    pooled = {"avg": avg, "max": maximum, "avgmax": (avg + maximum) / 2}[pool]
    expected = torch.nn.functional.layer_norm(pooled, (8,), eps=1e-6)
    torch.testing.assert_close(model.forward_head(features, pre_logits=True), expected)
    torch.testing.assert_close(model.forward_head(features), model.head(expected))


@pytest.mark.parametrize("options", [{"global_pool": "unknown"}, {"global_pool": "token", "class_token": False}])
def test_invalid_pooling_rejected(options):
    with pytest.raises(ValueError):
        vision_transformer("vit_tiny_patch16_224", **options)
