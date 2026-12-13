# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FastViT reparameterization fuses the training branches exactly.

``MobileOneBlock``, ``ReparamLargeKernelConv``, ``RepMixer`` and ``RepCPE``
switch from their multi-branch training form to a single convolution through
``reparameterize()``. The switch must not change the output, and constructing
the module with ``inference_mode=True`` must produce the same fused form.
"""

import copy

import pytest
import torch

from gptqmodel_torch.fastvlm.fastvit import (
    MobileOneBlock,
    ReparamLargeKernelConv,
    RepCPE,
    RepMixer,
)


def _blocks():
    return {
        "mobile_one": MobileOneBlock(
            8, 8, 3, stride=1, padding=1, groups=8, use_act=True
        ),
        "mobile_one_pointwise": MobileOneBlock(8, 16, 1, padding=0),
        "large_kernel": ReparamLargeKernelConv(
            8, 8, 7, stride=1, groups=8, small_kernel=3
        ),
        "rep_mixer": RepMixer(8, kernel_size=3, use_layer_scale=True),
        "rep_cpe": RepCPE(8, embed_dim=8, spatial_shape=(7, 7)),
    }


@pytest.mark.parametrize("name", sorted(_blocks()))
def test_reparameterize_preserves_forward_output(name):
    torch.manual_seed(0)
    block = _blocks()[name].eval()
    fused = copy.deepcopy(block)
    fused.reparameterize()

    x = torch.randn(2, 8, 9, 9)
    with torch.no_grad():
        expected = block(x)
        actual = fused(x)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        (
            "mobile_one",
            lambda: MobileOneBlock(
                8, 8, 3, stride=1, padding=1, groups=8, inference_mode=True
            ),
        ),
        (
            "large_kernel",
            lambda: ReparamLargeKernelConv(
                8, 8, 7, stride=1, groups=8, small_kernel=3, inference_mode=True
            ),
        ),
        (
            "rep_mixer",
            lambda: RepMixer(8, kernel_size=3, inference_mode=True),
        ),
        (
            "rep_cpe",
            lambda: RepCPE(8, embed_dim=8, spatial_shape=(7, 7), inference_mode=True),
        ),
    ],
)
def test_inference_mode_matches_reparameterized(name, factory):
    torch.manual_seed(0)
    training_block = _blocks()[name].eval()
    training_block.reparameterize()
    inference_block = factory().eval()
    inference_block.load_state_dict(training_block.state_dict())

    x = torch.randn(2, 8, 9, 9)
    with torch.no_grad():
        torch.testing.assert_close(
            inference_block(x), training_block(x), rtol=0, atol=0
        )
