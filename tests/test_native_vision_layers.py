# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.vision_layers import (
    AttnPoolLatent,
    DropPath,
    PatchEmbed,
    SqueezeExcite,
    resample_abs_pos_embed,
)


def test_mobileclip_excitation_rounded_width_and_batchwise_residual():
    model = SqueezeExcite(48, rd_ratio=.25)
    assert model.fc1.weight.shape == (16, 48, 1, 1)
    assert set(model.state_dict()) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    x = torch.randn(64, 48, 3, 5)
    hidden = F.linear(x.mean((2, 3)), model.fc1.weight[:, :, 0, 0], model.fc1.bias)
    gate = F.linear(hidden.relu(), model.fc2.weight[:, :, 0, 0], model.fc2.bias).sigmoid()
    torch.testing.assert_close(model(x), x * gate[:, :, None, None])
    drop = DropPath(.5)
    y = drop(torch.ones_like(x))
    assert set(y[:, 0, 0, 0].tolist()) == {0., 2.}
    assert torch.equal(y, y[:, :1, :1, :1].expand_as(y))
    assert drop.eval()(x) is x


def test_rectangular_patch_padding_and_prefix_positions():
    model = PatchEmbed(8, 4, 3, 16, strict_img_size=False, dynamic_img_pad=True, output_fmt="NHWC")
    x = torch.randn(2, 3, 5, 11)
    expected = model.proj(F.pad(x, (0, 1, 0, 3))).permute(0, 2, 3, 1)
    torch.testing.assert_close(model(x), expected)
    pos = torch.randn(1, 6, 16)
    new = resample_abs_pos_embed(pos, (2, 3), num_prefix_tokens=2)
    assert new.shape == (1, 8, 16)
    assert torch.equal(pos[:, :2], new[:, :2])


def test_single_latent_pool_matches_explicit_attention():
    model = AttnPoolLatent(16, attn_heads=4, norm_layer=nn.LayerNorm)
    x = torch.randn(2, 9, 16)
    q = model.q(model.latent).reshape(1, 4, 4)
    k, v = model.kv(x).reshape(2, 9, 2, 4, 4).unbind(2)
    weights = (q[:, None] * k).sum(-1).mul(.5).softmax(1)
    pooled = model.proj((weights[..., None] * v).sum(1).flatten(1))
    torch.testing.assert_close(model(x), pooled + model.mlp(model.norm(pooled)))
