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
from gptqmodel.models.definitions.sam import SamHQVisionQModel, SamQModel, SamVisionQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.sam.checkpoint import checkpoint_key
from gptqmodel.models.ports.sam.configuration import SamConfig, SamHQConfig, SamHQVisionConfig
from gptqmodel.models.ports.sam.modeling import MaskAttn, SamHQModel, SamHQVisionModel, SamModel, SamVisionModel
from gptqmodel.models.ports.vitmatte.modeling import SpatialAttn
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "sam"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY["prompt_encoder_config"].update(image_size=64, image_embedding_size=4)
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


@pytest.mark.parametrize("model_cls", [SamVisionModel, SamHQVisionModel])
@torch.inference_mode()
def test_sam_vision_features(model_cls):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(_TINY["vision_config"], model_type=model_cls.config_class.model_type, attn_implementation="eager")
    opts.update(num_hidden_layers=3, global_attn_indexes=[0, 2])
    reference_cls = oracle.SamHQVisionModel if model_cls is SamHQVisionModel else oracle.SamVisionModel
    reference = reference_cls(reference_cls.config_class(**opts)).eval()
    model = model_cls(model_cls.config_class(**opts)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    assert {name.split(".")[0] for name in model.state_dict()} == {"embeddings", "encoder", "neck"}
    pixels = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(3))
    expected = reference(pixel_values=pixels)
    actual = model(pixel_values=pixels)
    assert actual.last_hidden_state.shape == (2, 256, 4, 4)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=2e-5, rtol=2e-5)
    if model_cls is SamHQVisionModel:
        assert [grid.shape for grid in actual.intermediate_embeddings] == [(2, 4, 4, 32)] * 2
        with pytest.raises(ValueError, match="global block"):
            SamHQVisionConfig(**dict(opts, global_attn_indexes=[]))
    model.set_attn_implementation("sdpa")
    assert all(layer.self_attn.attn_implementation == "sdpa" for layer in model.encoder.layers)
    torch.testing.assert_close(model(pixels, return_dict=False), actual.to_tuple(), atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="does not support"):
        model.set_attn_implementation("flash_attention_2")
    with pytest.raises(ValueError, match="square"):
        model(pixels[..., :48])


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
@pytest.mark.parametrize("model_cls", [SamModel, SamHQModel, SamVisionModel, SamHQVisionModel])
def test_sam_nested_checkpoint_and_packed_reload(tmp_path, recipe, model_cls):
    source = tmp_path / "variants/base"
    options = {
        SamModel: _TINY,
        SamHQModel: _hq_config(),
        SamHQVisionModel: {**_TINY["vision_config"], "model_type": "sam_hq_vision_model"},
        SamVisionModel: {**_TINY["vision_config"], "model_type": "sam_vision_model"},
    }
    dense = model_cls(model_cls.config_class(**options[model_cls])).eval().bfloat16()
    state = dense.state_dict()
    for name in ("vision_encoder.layers.0.attn.qkv.weight", "vision_encoder.pos_embed"):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    if issubclass(model_cls, SamVisionModel):
        assert type(working) is (SamHQVisionQModel if model_cls is SamHQVisionModel else SamVisionQModel)
        assert working.awq_fold_declarations(working.model.encoder.layers[0]) == []
        plan = working.module_plan()
        for layer in working.model.encoder.layers:
            owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
            assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS
        assert plan.find("self_attn.fused_qkv_other") is None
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
    inputs = {"pixel_values": images[-1:].bfloat16() / 255}
    output = "last_hidden_state"
    if not issubclass(model_cls, SamVisionModel):
        inputs["input_points"] = torch.tensor([[[[21.0, 40.0]]]])
        output = "pred_masks"
    with torch.inference_mode():
        actual, expected = packed(**inputs), working(**inputs)
        torch.testing.assert_close(actual[output], expected[output], atol=0, rtol=0)
        if model_cls is SamHQVisionModel:
            torch.testing.assert_close(actual.intermediate_embeddings, expected.intermediate_embeddings, atol=0, rtol=0)


def test_sam_resize():
    from PIL import Image

    from gptqmodel.models.ports.sam.processing import SamProcessor

    result = SamProcessor.load(_PORT)(Image.new("RGB", (300, 600))).pixel_values
    assert result.shape == (1, 3, 1024, 1024)
    assert not result[:, :, :, 512:].count_nonzero()
    assert result[:, :, :, 511].count_nonzero()


def _paired_sam(backend, dtype):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = json.loads(json.dumps(_TINY))
    torch.manual_seed(41)
    reference = oracle.SamModel(oracle.SamConfig(**config, attn_implementation=backend)).eval()
    local = SamModel(SamConfig(**config, attn_implementation=backend)).eval()
    weights = {
        checkpoint_key(name): value
        for name, value in reference.state_dict().items()
        if name != "prompt_encoder.shared_embedding.positional_embedding"
    }
    local.load_state_dict(weights, strict=True)
    return reference.to(dtype), local.to(dtype)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sam_full_model_matches_reference(backend, dtype):
    reference, local = _paired_sam(backend, dtype)
    pixels = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(19)).to(dtype)
    points = torch.tensor([[[[30.0, 25.0]]]])
    expected = reference(pixel_values=pixels, input_points=points)
    actual = local(pixels, input_points=points)
    tolerance = {torch.float32: 2e-5, torch.float16: 2e-5, torch.bfloat16: 2e-4}[dtype]
    torch.testing.assert_close(
        actual.pred_masks.float(), expected.pred_masks.float(), atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        actual.iou_scores.float(), expected.iou_scores.float(), atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sam_attention_modules_match_reference(backend, dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.sam.configuration_sam import SamMaskDecoderConfig, SamVisionConfig
    from transformers.models.sam.modeling_sam import SamAttention, SamVisionAttention, SamVisionSdpaAttention

    torch.manual_seed(7)
    vision_config = SamVisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        attention_dropout=0.0,
        qkv_bias=True,
        use_rel_pos=True,
        image_size=48,
        patch_size=16,
    )
    vision_cls = SamVisionAttention if backend == "eager" else SamVisionSdpaAttention
    reference_vision = vision_cls(vision_config, window_size=3).to(dtype).eval()
    local_vision = SpatialAttn(
        32, 4, 3, attn_implementation=backend, fp32_softmax=True
    ).to(dtype).eval()
    local_vision.load_state_dict(
        {
            "fused_qkv.weight": reference_vision.qkv.weight.detach(),
            "fused_qkv.bias": reference_vision.qkv.bias.detach(),
            "out.weight": reference_vision.proj.weight.detach(),
            "out.bias": reference_vision.proj.bias.detach(),
            "rel_pos_h": reference_vision.rel_pos_h.detach(),
            "rel_pos_w": reference_vision.rel_pos_w.detach(),
        },
        strict=True,
    )
    pixels = torch.randn(2, 3, 3, 32, generator=torch.Generator().manual_seed(3)).to(dtype)
    expected_vision, _ = reference_vision(pixels)
    torch.testing.assert_close(local_vision(pixels).float(), expected_vision.float(), atol=1e-6, rtol=1e-6)

    mask_config = SamMaskDecoderConfig(
        hidden_size=256,
        num_attention_heads=8,
        attention_downsample_rate=2,
        mlp_dim=2048,
        num_hidden_layers=2,
        num_multimask_outputs=3,
        iou_head_depth=3,
        iou_head_hidden_dim=256,
    )
    mask_config._attn_implementation = backend
    reference_mask = SamAttention(mask_config, downsample_rate=2).to(dtype).eval()
    local_mask = MaskAttn(128, attn_implementation=backend).to(dtype).eval()
    local_mask.load_state_dict(
        {
            "q.weight": reference_mask.q_proj.weight.detach(),
            "q.bias": reference_mask.q_proj.bias.detach(),
            "k.weight": reference_mask.k_proj.weight.detach(),
            "k.bias": reference_mask.k_proj.bias.detach(),
            "v.weight": reference_mask.v_proj.weight.detach(),
            "v.bias": reference_mask.v_proj.bias.detach(),
            "out.weight": reference_mask.out_proj.weight.detach(),
            "out.bias": reference_mask.out_proj.bias.detach(),
        },
        strict=True,
    )
    tokens = torch.randn(2, 5, 256, generator=torch.Generator().manual_seed(3)).to(dtype)
    expected_mask, _ = reference_mask(tokens.unsqueeze(1), tokens.unsqueeze(1), tokens.unsqueeze(1))
    torch.testing.assert_close(
        local_mask(tokens, tokens, tokens).float(),
        expected_mask.squeeze(1).float(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_sam_attention_backend_default_and_switching():
    model = SamModel(SamConfig(**_TINY)).eval()
    assert model.config.resolved_attn == "sdpa"
    assert all(layer.self_attn.attn_implementation == "sdpa" for layer in model.encoder.layers)
    assert all(
        layer.self_attn.attn_implementation == "sdpa" for layer in model.mask_decoder.transformer.layers
    )
    model.set_attn_implementation("eager")
    assert model.config.resolved_attn == "eager"
    assert all(layer.self_attn.attn_implementation == "eager" for layer in model.encoder.layers)
    assert all(
        layer.self_attn.attn_implementation == "eager" for layer in model.mask_decoder.transformer.layers
    )
    assert model.mask_decoder.transformer.final_attn_token_to_image.attn_implementation == "eager"
    model.set_attn_implementation("sdpa")
    assert all(layer.self_attn.attn_implementation == "sdpa" for layer in model.encoder.layers)
    with pytest.raises(ValueError, match="does not support"):
        model.set_attn_implementation("flash_attention_2")


def _hq_config():
    data = json.loads((_PORT.parent / "sam_hq" / "config.json").read_text())
    data["vision_config"].update(_TINY["vision_config"])
    data["prompt_encoder_config"].update(_TINY["prompt_encoder_config"])
    data["mask_decoder_config"]["vit_dim"] = 32
    return data


@torch.inference_mode()
def test_sam_hq_refinement():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    torch.manual_seed(371)
    reference = oracle.SamHQModel(oracle.SamHQConfig(**_hq_config(), attn_implementation="eager")).eval()
    model = SamHQModel(SamHQConfig(**_hq_config(), attn_implementation="eager")).eval()
    model.load_state_dict({
        checkpoint_key(key): value for key, value in reference.state_dict().items()
        if key != "prompt_encoder.shared_embedding.positional_embedding"
    })
    pixels = torch.randn(1, 3, 64, 64)
    points = torch.tensor([[[[30.0, 25.0]]]])
    final, early = model.get_image_embeddings(pixels)
    for options in ({}, {"multimask_output": False}, {"hq_token_only": True}):
        expected = reference(pixel_values=pixels, input_points=points, **options)
        cached = model(image_embeddings=final, intermediate_embeddings=early, input_points=points, **options)
        torch.testing.assert_close(cached.iou_scores, expected.iou_scores, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(cached.pred_masks, expected.pred_masks, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="intermediate"):
        model(image_embeddings=final)
    with pytest.raises(ValueError, match="feature grid"):
        model(image_embeddings=final, intermediate_embeddings=[early[0][:, :1]])
    several = model(pixel_values=pixels, input_points=points.expand(1, 2, 1, 2))
    assert several.pred_masks.shape == (1, 2, 3, 16, 16)
    assert (several.iou_scores.diff(dim=-1) <= 0).all()
    torch.testing.assert_close(several.pred_masks[:, 0], several.pred_masks[:, 1])
