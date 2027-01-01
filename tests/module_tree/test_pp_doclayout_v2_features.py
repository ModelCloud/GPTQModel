# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone layout proposals and decoder states without document task heads."""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.pp_doclayout_v2 import PPDocLayoutV2FeaturesQModel
from gptqmodel.models.ports.pp_doclayout_v2.configuration import PPDocLayoutV2Config
from gptqmodel.models.ports.pp_doclayout_v2.modeling import PPDocLayoutV2Model
from gptqmodel.models.ports.pp_doclayout_v2.processing import PPDocLayoutV2ImageProcessor, PPDocLayoutV2Processor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_layout_features(tmp_path, method):
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ports/pp_doclayout_v2/config.json"
    config = json.loads(fixture.read_text())
    config.update(architectures=["PPDocLayoutV2Model"], num_queries=12)
    with torch.random.fork_rng():
        torch.manual_seed(12)
        native = PPDocLayoutV2Model(PPDocLayoutV2Config(**config)).eval()
        for module in native.model.backbone.modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(module.weight)

    source = tmp_path / "encoder"
    state = native.state_dict()
    assert not any(key.startswith(("reading_order.", "model.decoder.bbox_embed.", "model.decoder.class_embed.")) for key in state)
    state["model.encoder.encoder.0.layers.0.self_attn.q_proj.weight"] = state.pop("model.encoder.layers.0.self_attn.q.weight")
    if method is GPTQConfig:
        state = {key.removeprefix("model."): value for key, value in state.items()}
    native.save(source, state_dict=state)
    PPDocLayoutV2Processor(PPDocLayoutV2ImageProcessor()).save(source)
    cpu = PlacementConfig(device="cpu")
    recipe = method(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": EagerAttn(), "hub": HubConfig(offline=True)}
    working = GPTQModel.load(source, quantization=recipe, **options)
    assert isinstance(working, PPDocLayoutV2FeaturesQModel)
    pixels = torch.rand(4, 3, 128, 160, generator=torch.Generator().manual_seed(123))
    rows = [{"pixel_values": image} for image in pixels.split(1)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    working.save(destination)
    packed = GPTQModel.load(destination, placement=cpu, **options)
    assert sum(isinstance(module, BaseQuantLinear) for module in packed.model.modules()) == 6
    with torch.inference_mode():
        before = working(pixel_values=pixels[:1].bfloat16())
        after = packed(pixel_values=pixels[:1].bfloat16())
    assert after.last_hidden_state.shape == (1, 12, 256)
    assert len(after.encoder_last_hidden_state) == 3
    assert after.intermediate_logits == ()
    torch.testing.assert_close(after.last_hidden_state, after.intermediate_hidden_states[:, -1])
    torch.testing.assert_close(after.intermediate_reference_points, after.enc_topk_bboxes[:, None].expand_as(
        after.intermediate_reference_points
    ))
    torch.testing.assert_close(dict(before), dict(after), atol=0, rtol=0)
