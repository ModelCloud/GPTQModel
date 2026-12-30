# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.sam import SamQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.sam.checkpoint import checkpoint_key
from gptqmodel.models.ports.sam.configuration import SamConfig
from gptqmodel.models.ports.sam.modeling import SamModel
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "sam"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY["vision_config"].update(
    image_size=64,
    hidden_size=32,
    mlp_dim=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    window_size=3,
    global_attn_indexes=[1],
)

_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_sam_released_projection_plan():
    config = SamConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "sam")
    with torch.device("meta"):
        model = SamModel(config)
    assert len(model.state_dict()) == 314
    assert model.embeddings.position_embeddings.shape == (1, 64, 64, 768)
    plan = ModulePlan.from_tree(SamQModel.module_tree)
    for idx, layer in enumerate(model.encoder.layers):
        owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS

    assert (
        checkpoint_key("mask_decoder.transformer.layers.0.self_attn.q_proj.weight")
        == "mask_decoder.transformer.layers.0.self_attn.q.weight"
    )


def test_cached_prompts():
    m = SamModel(SamConfig(**_TINY)).eval()
    x = torch.randn(1, 3, 64, 64)
    points = torch.tensor([[[[30.0, 25.0]], [[55.0, 49.0]]]])
    with torch.no_grad():
        e = m.get_image_embeddings(x)
        a = m(x, input_points=points)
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
    with pytest.raises(ValueError, match="label"):
        m(image_embeddings=e, input_points=points, input_labels=torch.ones(1, 1, 1))
    with pytest.raises(ValueError, match="prompt counts"):
        m(image_embeddings=e, input_points=points, input_boxes=torch.zeros(1, 1, 4))
    with pytest.raises(ValueError, match="square"):
        m(x[:, :, :32])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_sam_nested_checkpoint_and_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = SamModel(SamConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    for name in ("vision_encoder.layers.0.attn.qkv.weight", "vision_encoder.pos_embed"):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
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
    packed = GPTQModel.load(dest, device="cpu", hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = {"pixel_values": images[-1:].bfloat16() / 255, "input_points": torch.tensor([[[[21.0, 40.0]]]])}
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).pred_masks, working(**inputs).pred_masks, atol=0, rtol=0)


def test_sam_resize():
    from PIL import Image

    from gptqmodel.models.ports.sam.processing import SamProcessor

    result = SamProcessor.load(_PORT)(Image.new("RGB", (300, 600))).pixel_values
    assert result.shape == (1, 3, 1024, 1024)
    assert not result[:, :, :, 512:].count_nonzero()
    assert result[:, :, :, 511].count_nonzero()
