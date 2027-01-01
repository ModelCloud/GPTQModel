# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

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
from gptqmodel.models.ports.rf_detr.checkpoint import checkpoint_key
from gptqmodel.models.ports.rf_detr.configuration import RfBackboneConfig, RfDetrConfig
from gptqmodel.models.ports.rf_detr.modeling import QueryAttn, RfDetrForObjectDetection, RfDetrModel, refine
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
@pytest.mark.parametrize("detector", [RfDetrModel, RfDetrForObjectDetection, RfDetrForInstanceSegmentation])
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
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(src, quantization=quant, **opts)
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
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **opts)
    with torch.inference_mode():
        x = torch.randn(2, 3, 64, 64, dtype=torch.bfloat16)
        before = wrapper(pixel_values=x)
        after = loaded(pixel_values=x)
        assert type(loaded.model) is detector
        if detector is RfDetrModel:
            assert not any(key.startswith(("class_embed.", "bbox_embed.")) for key in loaded.model.state_dict())
            assert after.backbone_features.shape == (2, 64, 8, 8)
            assert after.enc_outputs_class.shape == (2, 8, 64)
            assert after.enc_outputs_coord_logits.shape == (2, 8, 4)
            assert after.intermediate_hidden_states.shape == (2, 2, 8, 64)
            torch.testing.assert_close(after.last_hidden_state, after.intermediate_hidden_states[-1])
            torch.testing.assert_close(after.init_reference_points, after.intermediate_reference_points.squeeze(0))
            torch.testing.assert_close(dict(after), dict(before), atol=0, rtol=0)
            return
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


def _paired_decoder_attn(backend, dtype, *, attention_bias=True, attention_dropout=0.0):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.rf_detr.configuration_rf_detr import RfDetrConfig as ReferenceConfig
    from transformers.models.rf_detr.modeling_rf_detr import RfDetrAttention as ReferenceAttention

    torch.manual_seed(7)
    reference_config = ReferenceConfig(
        d_model=16,
        hidden_size=16,
        decoder_self_attention_heads=2,
        decoder_layers=1,
        group_detr=1,
        num_queries=2,
        attention_bias=attention_bias,
        attention_dropout=attention_dropout,
    )
    reference_config._attn_implementation = backend
    reference = ReferenceAttention(reference_config, layer_idx=0).to(dtype).eval()
    config = RfDetrConfig(
        hidden_size=16,
        decoder_self_attention_heads=2,
        decoder_layers=1,
        group_detr=1,
        num_queries=2,
        attention_bias=attention_bias,
        attention_dropout=attention_dropout,
    )
    config._attn_implementation = backend
    local = QueryAttn(config).to(dtype).eval()
    state = {
        "fused_qkv.weight": torch.cat(
            [reference.q_proj.weight.detach(), reference.k_proj.weight.detach(), reference.v_proj.weight.detach()], 0
        ),
        "out.weight": reference.o_proj.weight.detach(),
    }
    if attention_bias:
        state["fused_qkv.bias"] = torch.cat(
            [reference.q_proj.bias.detach(), reference.k_proj.bias.detach(), reference.v_proj.bias.detach()], 0
        )
        state["out.bias"] = reference.o_proj.bias.detach()
    local.load_state_dict(state, strict=True)
    return reference, local


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_decoder_self_attention_matches_reference(backend, dtype):
    reference, local = _paired_decoder_attn(backend, dtype)
    hidden = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(3)).to(dtype)
    position = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(4)).to(dtype)
    expected, _ = reference(hidden, position_embeddings=position)
    torch.testing.assert_close(local(hidden, position).float(), expected.float(), atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_decoder_self_attention_honors_bias_and_dropout_config():
    reference, local = _paired_decoder_attn("eager", torch.float32, attention_bias=False, attention_dropout=0.5)
    assert local.fused_qkv.bias is None
    assert local.out.bias is None
    hidden = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(3))
    position = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(4))
    reference.train()
    local.train()
    torch.manual_seed(11)
    expected, _ = reference(hidden, position_embeddings=position)
    torch.manual_seed(11)
    actual = local(hidden, position)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
