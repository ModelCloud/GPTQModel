# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.sam2 import Sam2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.sam2.checkpoint import checkpoint_key
from gptqmodel.models.ports.sam2.configuration import Sam2Config, Sam2VisionConfig
from gptqmodel.models.ports.sam2.modeling import ImageDecoder, Sam2Model, Sam2VisionModel
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "sam2_video"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY["image_size"] = 64

_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_sam2_released_projection_plan():
    config = Sam2Config.load(Path(__file__).parents[1] / "fixtures" / "ports" / "sam2_video")
    with torch.device("meta"):
        model = Sam2Model(config)
    assert len(model.state_dict()) == 309
    assert model.embeddings.position_embeddings.shape == (1, 96, 7, 7)
    plan = ModulePlan.from_tree(Sam2QModel.module_tree)
    for idx, layer in enumerate(model.encoder.layers):
        owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS

    assert (
        checkpoint_key("mask_decoder.transformer.layers.0.self_attn.q_proj.weight")
        == "mask_decoder.transformer.layers.0.self_attn.q.weight"
    )


def test_single_mask_fallback_per_prompt(monkeypatch):
    decoder = ImageDecoder(_TINY["mask_decoder_config"]).eval()
    scores = torch.tensor([[[0.0, 1.0, 3.0, 2.0]]]).expand(1, 3, -1)
    proposals = torch.ones(1, 3, 4, 4, 4)
    proposals[0, 1, 0] = 0  # unstable logits
    proposals[0, 1, 2] = 2
    proposals[0, 2, 0] = -1  # empty, stable
    monkeypatch.setattr(decoder, "proposals", lambda *args: (scores, proposals))
    result = decoder.predict(torch.zeros(3, 6, 256), None, 1, 3, 1, 1, False)
    torch.testing.assert_close(result.pred_masks[0, :, 0, 0, 0], torch.tensor([1.0, 2.0, -1.0]))
    torch.testing.assert_close(result.iou_scores.flatten(), torch.tensor([0.0, 3.0, 0.0]).sigmoid())


def test_bfloat16_positional_buffers():
    with torch.device("meta"):
        model = Sam2Model(Sam2Config(**_TINY))
    pixel = torch.tensor([[30.5, 10.5]])
    matrix = torch.randn(2, 128, generator=torch.Generator().manual_seed(61)).bfloat16()
    model.prompt_encoder.shared_embedding.positional_embedding = matrix
    model.shared_image_embedding.positional_embedding = torch.zeros_like(matrix)
    phase = ((pixel / 32 - 1).bfloat16() @ matrix) * (2 * torch.pi)
    torch.testing.assert_close(model._encode(pixel), torch.cat([phase.sin(), phase.cos()], -1))
    torch.testing.assert_close(model._encode(pixel, grid=True)[..., :128], torch.zeros_like(phase))


@torch.inference_mode()
def test_sam2_attention_backends():
    model = Sam2Model(Sam2Config(**_TINY)).eval()
    x = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(5))
    assert model.config.resolved_attn == "sdpa"
    expected = model(x)
    model.set_attn_implementation("eager")
    for layer in (*model.embeddings.blocks, *model.encoder.layers, *model.mask_decoder.transformer.layers):
        assert layer.self_attn.attn_implementation == "eager"
    actual = model(x)
    torch.testing.assert_close(actual.iou_scores, expected.iou_scores)
    torch.testing.assert_close(actual.pred_masks, expected.pred_masks, atol=1e-5, rtol=1e-4)


def test_cached_prompts():
    m = Sam2Model(Sam2Config(**_TINY)).eval()
    x = torch.randn(1, 3, 64, 64)
    points = torch.tensor([[[[30.0, 25.0]], [[55.0, 49.0]]]])
    with torch.no_grad():
        e = m.get_image_embeddings(x)
        with pytest.raises(ValueError, match="feature levels"):
            m(image_embeddings=e[:2])
        a = m(x, input_points=points)
        torch.testing.assert_close(a["image_embeddings"], e)
        assert a.pred_masks.shape == (1, 2, 3, 16, 16)
        assert a.iou_scores.shape == (1, 2, 3)
        b = m(image_embeddings=e, input_points=points[:, :1])
        torch.testing.assert_close(a.pred_masks[:, :1], b.pred_masks)
        c = m(image_embeddings=e, input_boxes=torch.tensor([[[2.0, 3.0, 36.0, 49.0]]]), multimask_output=False)
        assert c.pred_masks.shape == (1, 1, 1, 16, 16)
        assert not torch.equal(b.pred_masks, c.pred_masks.expand_as(b.pred_masks))
        refined = m(
            image_embeddings=e,
            input_masks=c.pred_masks[:, 0],
            input_points=points,
            input_labels=torch.tensor([[[1], [0]]]),
        )
        assert refined.pred_masks.shape == a.pred_masks.shape
        assert not torch.equal(refined.pred_masks, a.pred_masks)
        blank = m(image_embeddings=e)
        dummy = m(image_embeddings=e, input_points=torch.zeros(1, 1, 1, 2), input_labels=torch.full((1, 1, 1), -1))
        torch.testing.assert_close(blank.pred_masks, dummy.pred_masks)
        corners = torch.tensor([[[[2.0, 3.0], [36.0, 49.0]]]])
        encoded = m(
            image_embeddings=e, input_points=corners, input_labels=torch.tensor([[[2, 3]]]), multimask_output=False
        )
        torch.testing.assert_close(c.pred_masks, encoded.pred_masks)
    with pytest.raises(ValueError, match="label"):
        m(image_embeddings=e, input_points=points, input_labels=torch.ones(1, 1, 1))
    with pytest.raises(ValueError, match="prompt counts"):
        m(image_embeddings=e, input_points=points, input_boxes=torch.zeros(1, 1, 4))
    with pytest.raises(ValueError, match="square"):
        m(x[:, :, :32])


def test_sam2_vision_rectangular_pyramid():
    config = Sam2VisionConfig.load(_PORT.parent / "sam2_vision_model")
    with pytest.raises(ValueError, match="Hiera Tiny"):
        Sam2VisionConfig(**{**_TINY["vision_config"], "fpn_hidden_size": 128})
    model = Sam2VisionModel(config).eval()
    assert len(model.state_dict()) == 162
    with torch.inference_mode():
        pixels = torch.randn(2, 3, 64, 96)
        out = model(pixels)
        assert out.last_hidden_state.shape == (2, 2, 3, 768)
        for index, stride in enumerate((4, 8, 16)):
            positions = out.fpn_position_encoding[index]
            assert positions.shape == out.fpn_hidden_states[index].shape == (2, 256, 64 // stride, 96 // stride)
            torch.testing.assert_close(positions[0], positions[1])
            torch.testing.assert_close(positions[:, :128, :, 1], positions[:, :128, :, 0])
            torch.testing.assert_close(positions[:, 128:, 1], positions[:, 128:, 0])
        assert positions[0, 0, 0, 0].item() == pytest.approx(1.0)
        assert positions[0, 128, 0, 0].item() == pytest.approx(3**0.5 / 2)
        with pytest.raises(ValueError, match="divisible"):
            model(pixels[:, :, :-1])


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_sam2_nested_checkpoint_and_packed_reload(tmp_path, recipe, vision):
    source = tmp_path / "variants/base"
    if vision:
        dense = Sam2VisionModel(Sam2VisionConfig.load(_PORT.parent / "sam2_vision_model"))
    else:
        dense = Sam2Model(Sam2Config(**_TINY))
    dense = dense.eval().bfloat16()
    state = dense.state_dict()
    for name in ("vision_encoder.backbone.blocks.10.attn.qkv.weight", "vision_encoder.backbone.pos_embed"):
        key = name.removeprefix("vision_encoder.") if vision else name
        state[key] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 64, 64), generator=rng, dtype=torch.uint8)
    rows = [{"pixel_values": im[None].bfloat16() / 255} for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    if vision:
        pixels = images[-1:].bfloat16() / 255
        with torch.inference_mode():
            result = packed(pixel_values=pixels)
            assert result.last_hidden_state.shape == (1, 2, 2, 768)
            torch.testing.assert_close(dict(result), dict(working(pixel_values=pixels)), atol=0, rtol=0)
        return
    inputs = {"pixel_values": images[-1:].bfloat16() / 255, "input_points": torch.tensor([[[[21.0, 40.0]]]])}
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).pred_masks, working(**inputs).pred_masks, atol=0, rtol=0)
