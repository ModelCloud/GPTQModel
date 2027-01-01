# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig, QuantizeConfig
from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
from gptqmodel.models.base import BaseQModel
from gptqmodel.utils.load_policy import PlacementConfig


class TwoStackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="two_calibration_stacks")
        self.embed = nn.Embedding(64, 48)
        self.text = nn.ModuleList([nn.Linear(48, 48), nn.Linear(48, 48)])
        self.vision_embed = nn.Linear(8, 16)
        self.vision = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, pixel_values, **kwargs):
        text = self.embed(input_ids)
        for layer in self.text:
            text = layer(text)
        vision = self.vision_embed(pixel_values)
        for layer in self.vision:
            vision = layer(vision)
        return text, vision


def capture_inputs(device, *, balanced=False):
    model = TwoStackModel().to(device).eval()
    wrapper = BaseQModel.__new__(BaseQModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.quant_region_timer = None
    wrapper.checkpoint_source = None
    wrapper._checkpoint_source_lock = threading.RLock()
    wrapper.quantize_config = QuantizeConfig(
        bits=4, group_size=32, placement=PlacementConfig(device=torch.device(device)), offload=OffloadConfig(enabled=False),
    )
    if balanced:
        wrapper.quantize_config.placement = dataclasses.replace(wrapper.quantize_config.placement, compute_device_filter=lambda devices: devices[:2])
    stage = StageInputsCapture(SimpleNamespace(calibration=SimpleNamespace(device="balanced" if balanced else None), gptq_model=wrapper, _batch_row_count=lambda tensors: tensors[0].shape[0]))
    rows = [
        {"input_ids": torch.randint(0, 64, (1, 24)), "pixel_values": torch.randn(1, 8, 8)}
        for _ in range(4)
    ]
    with torch.inference_mode():
        expected_text = [model.embed(row["input_ids"].to(device)).cpu() for row in rows]
        expected_vision = [model.vision_embed(row["pixel_values"].to(device)).cpu() for row in rows]
        outputs = stage.cache_inputs(
            list(model.text) + list(model.vision), rows, use_cache=False,
            layer_names=["text.0", "text.1", "vision.0", "vision.1"],
        )

    for branch, expected in ((0, expected_text), (2, expected_vision)):
        captured = outputs.branch_first_layer_inputs[branch].layer_inputs
        assert len(captured) == len(expected)
        for inputs, value in zip(captured, expected):
            torch.testing.assert_close(inputs[0].cpu(), value, rtol=0, atol=0)
    assert all(weight.device == torch.device(device) for weight in model.parameters())
    return outputs.branch_first_layer_inputs


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_multibranch_capture_preserves_resident_execution_placement(device):
    capture_inputs(device)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_balanced_capture_spreads_every_branch_by_input_batch():
    branches = capture_inputs("cuda:0", balanced=True)
    for captured in branches.values():
        assert [batch[0].device.index for batch in captured.layer_inputs] == [0, 1, 0, 1]
