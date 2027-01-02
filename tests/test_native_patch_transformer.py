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
