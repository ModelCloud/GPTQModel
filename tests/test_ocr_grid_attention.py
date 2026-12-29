# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.ports.native.got_ocr2.modeling_got_ocr2 import (
    GotOcr2VisionAttention,
    GotOcr2VisionConfig,
    GotOcr2VisionEncoder,
)
from gptqmodel.models.ports.pp_formulanet.modeling import (
    PPFormulaNetVisionAttention,
    PPFormulaNetVisionConfig,
    PPFormulaNetVisionEncoder,
)
from gptqmodel_torch import vision_windows


@pytest.fixture(autouse=True)
def seeded_grid():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(159)
        yield


@pytest.mark.parametrize("kind", ["formula", "got", "sdpa"])
@pytest.mark.parametrize("relative", [True, False])
def test_grid_attention_matches_dense_rectangular_reference(kind, relative, monkeypatch):
    # Force three queries per tile, including tiles crossing row boundaries.
    monkeypatch.setattr(vision_windows, "_ATTENTION_SCORE_ELEMENTS", 2 * 4 * 20 * 3)
    config = {"hidden_size": 24, "num_attention_heads": 4, "use_rel_pos": relative}
    if kind == "formula":
        module = PPFormulaNetVisionAttention(PPFormulaNetVisionConfig(**config), 5)
        project = module.out
    else:
        module = GotOcr2VisionAttention(GotOcr2VisionConfig(**config), 5)
        module.dispatch_sdpa = kind == "sdpa"
        project = module.proj
    module.eval()
    if relative:
        with torch.no_grad():
            module.rel_pos_h.normal_()
            module.rel_pos_w.normal_()
    grid = torch.randn(2, 4, 5, 24, requires_grad=True)
    q, k, v = module.fused_qkv(grid).reshape(2, 20, 3, 4, 6).permute(2, 0, 3, 1, 4).unbind()
    scores = (q @ k.transpose(-1, -2)) / (6 ** 0.5)
    if relative:
        cells = torch.arange(20)
        y, x = cells // 5, cells % 5
        vertical = F.interpolate(module.rel_pos_h.T[None], size=7, mode="linear", align_corners=False)[0].T
        bias = vertical[y[:, None] - y + 3] + module.rel_pos_w[x[:, None] - x + 4]
        scores = scores + torch.einsum("bhid,ijd->bhij", q, bias)
    expected_weights = scores.softmax(-1)
    expected = project((expected_weights @ v).transpose(1, 2).reshape_as(grid))
    actual, weights = module(grid, output_attentions=False)
    assert weights is None
    torch.testing.assert_close(actual, expected)
    inputs = [grid, module.fused_qkv.weight]
    if relative:
        inputs += [module.rel_pos_h, module.rel_pos_w]
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs),
                               rtol=2e-5, atol=2e-5)
    if kind != "sdpa":
        recorded, weights = module(grid, output_attentions=True)
        torch.testing.assert_close(recorded, expected)
        torch.testing.assert_close(weights, expected_weights.flatten(0, 1))


@pytest.mark.parametrize("encoder,config", [(GotOcr2VisionEncoder, GotOcr2VisionConfig),
                                             (PPFormulaNetVisionEncoder, PPFormulaNetVisionConfig)])
@torch.no_grad()
def test_vision_attention_records_full_weights_only_on_request(encoder, config):
    options = {"image_size": 24, "patch_size": 4, "hidden_size": 16, "num_hidden_layers": 2,
               "num_attention_heads": 2, "window_size": 4, "global_attn_indexes": [1], "mlp_dim": 24}
    model = encoder(config(**options)).eval()
    pixels = torch.randn(1, 3, 24, 24)
    recorded = []
    hook = model.layers[1].self_attn.register_forward_hook(lambda _, args, output: recorded.append(output[1]))
    try:
        plain = model(pixels)
        detailed = model(pixels, output_attentions=True)
    finally:
        hook.remove()
    assert recorded[0] is None
    assert detailed.attentions[0].shape == (8, 16, 16)
    assert detailed.attentions[1].shape == (2, 36, 36)
    torch.testing.assert_close(plain.last_hidden_state, detailed.last_hidden_state)


def test_grid_training_preserves_dropout_and_pre_dropout_weights(monkeypatch):
    monkeypatch.setattr(vision_windows, "_ATTENTION_SCORE_ELEMENTS", 32)
    config = PPFormulaNetVisionConfig(hidden_size=16, num_attention_heads=2, attention_dropout=0.3, use_rel_pos=False)
    module = PPFormulaNetVisionAttention(config, 4).train()
    grid = torch.randn(2, 4, 4, 16)
    q, k, v = module.fused_qkv(grid).reshape(2, 16, 3, 2, 8).permute(2, 0, 3, 1, 4).flatten(1, 2).unbind()
    weights = ((q * (8 ** -0.5)) @ k.transpose(-1, -2)).softmax(-1)
    with torch.random.fork_rng(devices=[]):
        context = F.dropout(weights, p=0.3) @ v
        expected = module.out(context.reshape(2, 2, 16, 8).transpose(1, 2).reshape_as(grid))
    with torch.random.fork_rng(devices=[]):
        plain, _ = module(grid, output_attentions=False)
    detailed, recorded = module(grid, output_attentions=True)
    torch.testing.assert_close(plain, expected)
    torch.testing.assert_close(detailed, expected)
    torch.testing.assert_close(recorded, weights)
