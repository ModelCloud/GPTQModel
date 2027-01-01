# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import shutil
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
from gptqmodel.models.ports.conditional_detr.features import ConditionalDetrModel
from gptqmodel.models.ports.conditional_detr.modeling import ConditionalDetrForObjectDetection
from gptqmodel.weight_loader import safe_open


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_conditional_features_reload(tmp_path, method):
    detector = ConditionalDetrForObjectDetection(
        ConditionalDetrModel.config_class(
            num_queries=5, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            decoder_layers=2, decoder_ffn_dim=64, attn_implementation="eager",
        )
    ).eval()
    reference = ConditionalDetrModel(detector.config).eval()
    reference.model.load_state_dict(detector.model.state_dict())
    source = tmp_path / "features"
    source.mkdir()
    shutil.copy(Path(__file__).parents[1] / "fixtures/ports/conditional_detr/preprocessor_config.json", source)
    state = reference.state_dict()
    name = "model.decoder.layers.1.ca_qpos_sine_proj.weight"
    state[name] = state.pop("model.decoder.layers.1.cross_attn.query_sine.weight")
    if method is GPTQConfig:
        state = {k.removeprefix("model."): v for k, v in state.items()}
    reference.save(source, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    opts = {"attn": EagerAttn(), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    dense = GPTQModel.load(source, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **opts)
    torch.testing.assert_close(dense.model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    pixels = torch.randn(2, 3, 96, 128)
    mask = torch.ones(2, 96, 128, dtype=torch.long)
    mask[1, :, 64:] = 0
    with torch.inference_mode():
        result = dense(pixel_values=pixels, pixel_mask=mask)
        expected = detector(pixels, pixel_mask=mask)
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(result.encoder_last_hidden_state, expected.encoder_last_hidden_state)
        assert result.reference_points.shape == (5, 2, 2)
        assert ((result.reference_points >= 0) & (result.reference_points <= 1)).all()
        assert "logits" not in result and "pred_boxes" not in result

    opts["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    recipe = method(bits=4, group_size=16, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(source, quantization=recipe, **opts)
    rows = [{"pixel_values": x[None], "pixel_mask": m[None]} for x, m in zip(pixels, mask)]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert {k for k in f.keys() if k.endswith(".qweight")} == {
            f"model.encoder.layers.0.{leaf}.qweight"
            for leaf in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")
        }
    loaded = GPTQModel.load(dst, placement=cpu, **opts)
    with torch.inference_mode():
        kwargs = {"pixel_values": pixels.bfloat16(), "pixel_mask": mask}
        torch.testing.assert_close(dict(model(**kwargs)), dict(loaded(**kwargs)), rtol=0, atol=0)
