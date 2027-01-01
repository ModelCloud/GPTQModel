# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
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
    PlacementConfig,
)
from gptqmodel.models.definitions.vitpose import VitPoseBackboneQModel, VitPoseQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vitpose.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.vitpose.configuration import VitPoseBackboneConfig, VitPoseConfig
from gptqmodel.models.ports.vitpose.modeling import VitPoseBackbone, VitPoseForPoseEstimation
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


def _tiny(plus):
    if not plus:
        return _TINY
    config = json.loads((_PORT / "plus/config.json").read_text())
    config["backbone_config"].update(_TINY["backbone_config"])
    config["backbone_config"].update(num_experts=6, part_features=8, mlp_ratio=2)
    return config


def test_pose_backbone_plan():
    config = VitPoseBackboneConfig(**json.loads((_PORT / "plus/config.json").read_text())["backbone_config"])
    with torch.device("meta"):
        model = VitPoseBackbone(config)
    assert len(model.state_dict()) == 341
    assert not hasattr(model, "head")
    plan = ModulePlan.from_tree(VitPoseBackboneQModel.module_tree)
    for layer in model.vit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert not VitPoseBackboneQModel.awq_fold_declarations(None, layer)


def test_pose_plus_plan():
    with torch.device("meta"):
        model = VitPoseForPoseEstimation(VitPoseConfig.load(_PORT / "plus"))
    inventory = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(inventory) == 355
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "d55a80abaee0dde2de56c434751847bd5133825e62625055a43e276c580fe3d5"
    )
    plan = ModulePlan.from_tree(VitPoseQModel.module_tree)
    for layer in model.vit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert not VitPoseQModel.awq_fold_declarations(None, layer)


@torch.inference_mode()
def test_pose_plus_mixed_experts():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = _tiny(True)
    reference = oracle.VitPoseForPoseEstimation(
        oracle.VitPoseConfig(**config, attn_implementation="eager")
    ).eval()
    model = VitPoseForPoseEstimation(VitPoseConfig(**config, attn_implementation="eager")).eval()
    model.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    pixels = torch.randn(1, 3, 256, 192).expand(4, -1, -1, -1)
    indices = torch.tensor([5, 0, 2, 5])
    expected = reference(pixel_values=pixels, dataset_index=indices, output_hidden_states=True)
    actual = model(pixel_values=pixels, dataset_index=indices, output_hidden_states=True)
    assert not torch.equal(expected.hidden_states[1][0], expected.hidden_states[1][1])
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.heatmaps, expected.heatmaps)
    torch.testing.assert_close(actual.heatmaps[0], actual.heatmaps[3])
    for invalid in (None, indices.tolist(), indices[:1], indices.float(), indices - 1, indices + 1):
        with pytest.raises(ValueError, match="dataset_index"):
            model(pixels, dataset_index=invalid)


@pytest.mark.parametrize("plus", [False, True])
@torch.inference_mode()
def test_vitpose_backbone_features(plus):
    spec = _tiny(plus)["backbone_config"]
    full = VitPoseForPoseEstimation(VitPoseConfig(**_tiny(plus))).eval()
    bare = VitPoseBackbone(VitPoseBackboneConfig(**spec)).eval()
    bare.vit.load_state_dict(full.vit.state_dict(), strict=True)
    pixels = torch.randn(1, 3, 256, 192).expand(3, -1, -1, -1)
    inputs = {"dataset_index": torch.tensor([5, 0, 5])} if plus else {}
    expected = full.vit(pixels, **inputs)
    (features,) = bare(pixel_values=pixels, **inputs).feature_maps
    torch.testing.assert_close(features, expected)
    if plus:
        assert not torch.equal(features[0], features[1])
        with pytest.raises(ValueError, match="dataset_index"):
            bare(pixel_values=pixels)
    with pytest.raises(ValueError, match="final"):
        VitPoseBackboneConfig(**{**spec, "out_indices": [1]})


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
@pytest.mark.parametrize("plus", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
def test_vitpose_nested_checkpoint_and_packed_reload(tmp_path, recipe, plus, standalone):
    source = tmp_path / "variants/base"
    config = VitPoseConfig(**_tiny(plus))
    dense = VitPoseBackbone(config.encoder_config()) if standalone else VitPoseForPoseEstimation(config)
    dense.eval().bfloat16()
    state = dense.state_dict()
    for name in (
        "backbone.encoder.layer.0.attention.attention.query.weight",
        "backbone.embeddings.position_embeddings",
    ):
        state[name] = state.pop(checkpoint_key(name))
    if plus:
        for name in ("backbone.encoder.layer.0.mlp.fc2.weight", "backbone.encoder.layer.0.mlp.experts.5.bias"):
            state[name] = state.pop(checkpoint_key(name))
    if standalone:
        state = {name.removeprefix("backbone."): value for name, value in state.items()}
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 61, 59), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, boxes=[[[0, 0, 59, 61]]], return_tensors="pt")) for im in images[:4]]
    if plus:
        for row in rows:
            row["dataset_index"] = torch.tensor([0])
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vit.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], boxes=[[[0, 0, 59, 61]]], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 256, 192)
    if plus:
        inputs["dataset_index"] = torch.tensor([5])
    inputs["pixel_values"] = inputs.pixel_values.bfloat16()
    with torch.inference_mode():
        actual, expected = packed(**inputs), working(**inputs)
        if standalone:
            assert not hasattr(packed.model, "head")
            assert actual.feature_maps[0].shape == (1, 192, 32)
            torch.testing.assert_close(actual.feature_maps, expected.feature_maps, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual.heatmaps, expected.heatmaps, atol=0, rtol=0)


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


def test_fractional_pose_crop_and_transform_overrides():
    from gptqmodel.models.ports.vitpose.processing import VitPoseImageProcessor

    processor = VitPoseImageProcessor(do_rescale=False, do_normalize=False)
    image = torch.full((3, 64, 64), 0.25)
    boxes = [[[24, 24, 12, 16]]]
    raw = processor(image, boxes=boxes).pixel_values
    torch.testing.assert_close(raw, torch.full_like(raw, 0.25))
    transformed = processor(image, boxes=boxes, do_rescale=True, rescale_factor=2., do_normalize=True,
                            image_mean=[0., .25, .5], image_std=[.25] * 3).pixel_values
    expected = torch.tensor([2., 1., 0.])[None, :, None, None]
    torch.testing.assert_close(transformed, expected.expand_as(transformed))
