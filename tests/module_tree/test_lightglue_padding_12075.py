# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.lightglue.configuration import LightGlueConfig
from gptqmodel.models.ports.lightglue.modeling import LightGlueForKeypointMatching


@torch.no_grad()
def test_depth_confidence_ignores_batch_padding():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = LightGlueForKeypointMatching(LightGlueConfig(num_hidden_layers=2)).eval()
    token = model.token_confidence[0].token
    token.weight.zero_()
    token.weight[0, 0] = 10
    token.bias.fill_(-3)

    def pair(width):
        descriptors = torch.zeros(2, width, 256)
        descriptors[:, :2, 0] = 1
        valid = torch.arange(width).expand(2, width) < 2
        depth = torch.ones_like(valid, dtype=torch.long)
        matches = -depth
        scores = torch.zeros(2, width)
        model.match(descriptors, valid, torch.zeros(2, width, 64), matches, scores, depth)
        return depth[:, :2], scores[:, :2], matches[:, :2]

    reference = pair(2)
    assert (reference[0] == 1).all()
    for actual, expected in zip(pair(8), reference, strict=True):
        torch.testing.assert_close(actual, expected)
