# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.ports.rf_detr.checkpoint import checkpoint_key
from gptqmodel.models.ports.rf_detr.configuration import RfBackboneConfig, RfDetrConfig
from gptqmodel.models.ports.rf_detr.modeling import RfDetrForObjectDetection, refine
from gptqmodel.models.ports.rf_detr.segmentation import RfDetrForInstanceSegmentation


ROOT = Path(__file__).parents[1] / "fixtures/ports/rf_detr"


def test_release_and_box_updates():
    config = RfDetrConfig.load(ROOT)
    with torch.device("meta"):
        model = RfDetrForObjectDetection(config)
    assert len(model.backbone.encoder.layers) == 12
    assert model.query_feat.weight.shape == (3900, 256)
    assert model.decoder.layers[0].self_attn.fused_qkv.weight.shape == (768, 256)
    updated = refine(torch.tensor([0.3, 0.4, 0.2, 0.4]), torch.tensor([1.0, -0.5, 0.0, 0.0]))
    torch.testing.assert_close(updated, torch.tensor([0.5, 0.2, 0.2, 0.4]))
    with pytest.raises(ValueError, match="tile"):
        RfBackboneConfig(num_windows=5)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("detector", [RfDetrForObjectDetection, RfDetrForInstanceSegmentation])
def test_windowed_encoder_reload(tmp_path, method, detector):
    backbone = RfBackboneConfig(
        image_size=64,
        patch_size=8,
        num_hidden_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        window_block_indexes=[0],
        out_indices=[1, 2],
    )
    c = RfDetrConfig(
        backbone_config=backbone, num_queries=8, group_detr=2, hidden_size=64, decoder_ffn_dim=128, num_labels=4
    )
    dense = detector(c).eval()
    src = tmp_path / "src"
    state = dense.state_dict()
    for key in [
        "backbone.0.encoder.encoder.encoder.layer.0.attention.attention.query.weight",
        "transformer.decoder.layers.0.self_attn.in_proj_weight",
        "backbone.0.projector.stages.0.0.m.0.cv1.conv.weight",
    ]:
        state[key] = state.pop(checkpoint_key(key))
    if detector is RfDetrForInstanceSegmentation:
        for key in (
            "segmentation_head.blocks.0.norm.weight",
            "segmentation_head.query_features_block.layers.0.weight",
        ):
            state[key] = state.pop(checkpoint_key(key))
    dense.save(src, state_dict=state)
    shutil.copy(ROOT / "preprocessor_config.json", src)
    opts = {
        "attn": EagerAttn(),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
        "dtypes": DtypeConfig(compute=torch.bfloat16),
    }
    quant = method(bits=4, group_size=16, device="cpu", fallback=None, offload_to_disk=method is GPTQConfig)
    wrapper = GPTQModel.load(src, quant=quant, **opts)
    rows = [wrapper.processor(torch.randint(256, (3, 64, 64), dtype=torch.uint8), do_resize=False) for _ in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapper.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert {k for k in f.keys() if k.endswith(".qweight")} == {
            f"backbone.encoder.layers.{i}.{leaf}.qweight"
            for i in range(2)
            for leaf in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")
        }
        torch.testing.assert_close(f.get_tensor("refpoint_embed.weight"), dense.refpoint_embed.weight.bfloat16())
    loaded = GPTQModel.load(dst, device="cpu", **opts)
    with torch.inference_mode():
        x = torch.randn(2, 3, 64, 64, dtype=torch.bfloat16)
        before = wrapper(pixel_values=x)
        after = loaded(pixel_values=x)
        assert type(loaded.model) is detector
        if detector is RfDetrForInstanceSegmentation:
            assert after.pred_masks.shape == (2, 8, 16, 16)
            torch.testing.assert_close(after.pred_masks, before.pred_masks)
        assert after.logits.shape == (2, 8, 4)
        torch.testing.assert_close(after.pred_boxes, before.pred_boxes)
        torch.testing.assert_close(after.logits, before.logits)


def test_fractional_resize_before_normalization():
    from gptqmodel.models.ports.rf_detr.processing import RfDetrProcessor

    processor = RfDetrProcessor.load(ROOT)
    image = torch.arange(3 * 5 * 7).reshape(3, 5, 7).byte()
    batch = processor(image, size={"height": 3, "width": 4}, do_normalize=False, do_rescale=False)
    expected = torch.nn.functional.interpolate(image[None].float(), size=(3, 4), mode="bilinear", align_corners=False)
    torch.testing.assert_close(batch.pixel_values, expected)
    assert batch.pixel_mask.all()


def test_segmentation_layout_and_pixel_order():
    from gptqmodel.models.ports.rf_detr.processing import RfDetrProcessor

    release = ROOT / "segmentation"
    config = RfDetrConfig.load(release)
    with torch.device("meta"):
        model = RfDetrForInstanceSegmentation(config)
    assert model.segmentation_head.size == 78
    assert len(model.segmentation_head.blocks) == 4
    assert model.query_feat.weight.shape == (1300, 256)
    image = torch.arange(3 * 5 * 7).reshape(3, 5, 7).byte()
    pixels = RfDetrProcessor.load(release)(image, size={"height": 3, "width": 4}, do_normalize=False).pixel_values
    expected = torch.nn.functional.interpolate(
        image[None].float() * (1 / 255), size=(3, 4), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)


@torch.no_grad()
def test_masks_follow_query_order_and_spatial_residuals():
    from gptqmodel.models.ports.rf_detr.segmentation import MaskHead

    config = RfDetrConfig(hidden_size=4, mask_downsample_ratio=128)
    head = MaskHead(config)
    for parameter in head.parameters():
        parameter.zero_()
    head.query_features_proj.weight.copy_(torch.eye(4))
    head.spatial_features_proj.weight[:, :, 0, 0].copy_(torch.eye(4))
    head.bias.fill_(-0.25)
    features = torch.arange(16, dtype=torch.float32).reshape(1, 4, 2, 2)
    queries = torch.eye(4)[[3, 0, 2]][None]
    expected = torch.nn.functional.interpolate(
        features[:, [3, 0, 2]], size=(3, 3), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(head(features, queries), expected - 0.25)
