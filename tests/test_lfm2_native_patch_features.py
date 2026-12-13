# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch

from gptqmodel.models.ports.native.lfm2_vl.configuration_lfm2_vl import Lfm2VlConfig
from gptqmodel.models.ports.native.lfm2_vl.modeling_lfm2_vl import Lfm2VlForConditionalGeneration


def test_native_lfm2_uses_patch_features_without_calling_the_vision_head():
    torch.manual_seed(42)
    spec = json.loads((Path(__file__).parent / "fixtures/ports/native_parity/lfm2_vl.json").read_text())
    model = Lfm2VlForConditionalGeneration(Lfm2VlConfig.from_dict(spec["config"])).eval()
    tower = model.model.vision_tower
    pixels = torch.randn(2, 16, 48)
    shapes = torch.tensor([[4, 4], [4, 4]])
    keep = torch.ones(2, 16, dtype=torch.bool)
    calls = []
    hook = tower.head.register_forward_hook(lambda *_: calls.append(1))
    with torch.inference_mode():
        reference = tower(pixels, keep, shapes)
        expected = model.model.multi_modal_projector.project_grids(reference.last_hidden_state, shapes)
        actual = model.get_image_features(pixels, shapes, keep).pooler_output
    hook.remove()
    assert reference.pooler_output is not None
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert calls == [1]
