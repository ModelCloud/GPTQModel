# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.vitpose import VitPoseQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vitpose.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.vitpose.configuration import VitPoseConfig
from gptqmodel.models.ports.vitpose.modeling import VitPoseForPoseEstimation
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "vitpose"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY["backbone_config"].update(
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=2,
    num_hidden_layers=2,
    out_indices=[2],
    out_features=["stage2"],
)
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_pose_released_plan():
    config = VitPoseConfig.load(_PORT)
    with torch.device("meta"):
        model = VitPoseForPoseEstimation(config)
    assert len(model.state_dict()) == 199
    assert model.vit.embedder.position_embedding.shape == (1, 193, 768)
    assert model.head.conv.weight.shape == (17, 768, 3, 3)
    plan = ModulePlan.from_tree(VitPoseQModel.module_tree)
    for layer in model.vit.encoder.layers:
        targets = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in targets if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Multiple"):
        normalize_checkpoint_state(
            {
                "backbone.encoder.layer.0.attention.attention.query.bias": None,
                "vit.encoder.layers.0.self_attn.q.bias": None,
            }
        )


def test_pose_shared_position_offset_and_grid():
    model = VitPoseForPoseEstimation(VitPoseConfig(**_TINY)).eval()
    pixels = torch.randn(1, 3, 256, 192)
    with torch.no_grad():
        before = model.vit.embedder(pixels)
        model.vit.embedder.position_embedding[:, 0].add_(1)
        torch.testing.assert_close(model.vit.embedder(pixels), before + 1)
        assert model(pixels).heatmaps.shape == (1, 17, 64, 48)
    with pytest.raises(ValueError, match="RGB"):
        model(pixels.transpose(2, 3))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_vitpose_nested_checkpoint_and_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = VitPoseForPoseEstimation(VitPoseConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    for name in (
        "backbone.encoder.layer.0.attention.attention.query.weight",
        "backbone.embeddings.position_embeddings",
    ):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 61, 59), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, boxes=[[[0, 0, 59, 61]]], return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vit.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, device="cpu", hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], boxes=[[[0, 0, 59, 61]]], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 256, 192)
    inputs["pixel_values"] = inputs.pixel_values.bfloat16()
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).heatmaps, working(**inputs).heatmaps, atol=0, rtol=0)


def test_pose_person_boxes_and_image_padding():
    from gptqmodel.models.ports.vitpose.processing import VitPoseProcessor

    processor = VitPoseProcessor.load(_PORT)
    image = torch.full((3, 256, 192), 255, dtype=torch.uint8)
    crops = processor(image, boxes=[[[0, 0, 192, 256], [48, 64, 96, 128]]]).pixel_values
    assert crops.shape == (2, 3, 256, 192)
    assert (crops[0, :, 0, 0] < 0).all()
    assert (crops[1] > 0).all()
    with pytest.raises(ValueError, match="positive"):
        processor(image, boxes=[[[0, 0, 0, 256]]])
