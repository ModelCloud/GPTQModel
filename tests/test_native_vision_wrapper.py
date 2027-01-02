# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vision checkpoint inference without external model registries."""

import sys

import pytest
import torch

from gptqmodel.models.ports.native.timm_wrapper.configuration_timm_wrapper import TimmWrapperConfig
from gptqmodel.models.ports.native.timm_wrapper.image_processing_timm_wrapper import TimmWrapperImageProcessor
from gptqmodel.models.ports.native.timm_wrapper.modeling_timm_wrapper import TimmWrapperForImageClassification


def test_native_residual_vision_without_registry(monkeypatch):
    pytest.importorskip("torchvision")
    from torchvision.models import resnet18

    monkeypatch.setitem(sys.modules, "timm", None)
    reference = resnet18(num_classes=2).eval()
    config = TimmWrapperConfig.from_dict({"architecture": "resnet18", "num_classes": 2})
    model = TimmWrapperForImageClassification(config).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    processor = TimmWrapperImageProcessor({"input_size": (3, 32, 32), "crop_pct": 1.0})
    pixels = processor.preprocess(torch.rand(2, 3, 40, 48)).pixel_values
    assert pixels.shape == (2, 3, 32, 32)
    with torch.no_grad():
        actual = model(pixels, output_hidden_states=[0, -1])
        torch.testing.assert_close(actual.logits, reference(pixels), atol=0, rtol=0)
        assert [x.shape[-1] for x in actual.hidden_states] == [16, 1]
