# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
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
    SDPAttn,
)
from gptqmodel.models.definitions.conditional_detr import ConditionalDetrQModel
from gptqmodel.models.definitions.dab_detr import DabDetrQModel
from gptqmodel.models.definitions.deformable_detr import DeformableDetrQModel
from gptqmodel.models.definitions.detr import (
    DetrQModel,
    DetrSegmentationQModel,
    TableTransformerQModel,
    detr_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.conditional_detr.checkpoint import checkpoint_key as conditional_key
from gptqmodel.models.ports.conditional_detr.configuration import ConditionalDetrConfig
from gptqmodel.models.ports.conditional_detr.modeling import ConditionalDetrForObjectDetection
from gptqmodel.models.ports.conditional_detr.processing import ConditionalDetrProcessor
from gptqmodel.models.ports.dab_detr.checkpoint import checkpoint_key as dab_key
from gptqmodel.models.ports.dab_detr.modeling import DabDetrForObjectDetection
from gptqmodel.models.ports.deformable_detr.checkpoint import checkpoint_key as deformable_key
from gptqmodel.models.ports.deformable_detr.configuration import DeformableDetrConfig
from gptqmodel.models.ports.deformable_detr.modeling import DeformableDetrForObjectDetection, DeformableDetrModel
from gptqmodel.models.ports.detr.checkpoint import checkpoint_key
from gptqmodel.models.ports.detr.configuration import DetrConfig
from gptqmodel.models.ports.detr.features import DetrModel
from gptqmodel.models.ports.detr.modeling import DetrForObjectDetection, TableTransformerForObjectDetection
from gptqmodel.models.ports.detr.processing import DetrProcessor
from gptqmodel.models.ports.detr.segmentation import DetrForSegmentation
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures/ports/detr"
_TABLE = _RELEASE.parent / "table_transformer"
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


@pytest.mark.parametrize(
    ("release", "detector", "definition", "count", "digest"),
    [
        (
            _RELEASE,
            DetrForObjectDetection,
            DetrQModel,
            534,
            "0258aede4486f1499768d4e2f6c03c42cc3c861d4de3f881374a7177b33687f8",
        ),
        (
            _RELEASE / "panoptic",
            DetrForSegmentation,
            DetrSegmentationQModel,
            566,
            "9a8e74ae7a9f4fb77fd763f2563521a896dd63dfce9eaf73487ee600dd1d367b",
        ),
        (
            _RELEASE.with_name("dab_detr"),
            DabDetrForObjectDetection,
            DabDetrQModel,
            608,
            "03b075aeac75c5895d697b86080d51add799f2a6a86ec8127c3eb9f4511d4a0c",
        ),
        (
            _TABLE,
            TableTransformerForObjectDetection,
            TableTransformerQModel,
            370,
            "8ea60d6b1f2099fc71735880c0964aed636b655694ea40484730c26356a5f7e5",
        ),
    ],
)
def test_checkpoint_inventory_and_encoder_plan(release, detector, definition, count, digest):
    config = detector.config_class.from_dict(json.loads((release / "config.json").read_text()))
    with torch.device("meta"):
        native = detector(config)
    shapes = {k: list(t.shape) for k, t in native.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in native.model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == _TARGETS
        assert all(plan.find(key).quantize or "!" in plan.find(key).flags for key in owners)
        assert definition.awq_fold_declarations(None, layer) == []


def test_conditional_detection_inventory():
    config = ConditionalDetrConfig.load(_RELEASE.with_name("conditional_detr"))
    with torch.device("meta"):
        native = ConditionalDetrForObjectDetection(config)
    shapes = {k: list(t.shape) for k, t in native.state_dict().items()}
    assert len(shapes) == 592
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "86105849d90ef243b8b14758bef58821ca2b5d821e25bb5f5ee8b5922c587562"
    )
    assert shapes["class_labels_classifier.weight"] == [91, 256]
    plan = ModulePlan.from_tree(ConditionalDetrQModel.module_tree)
    for layer in native.model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == _TARGETS
        assert ConditionalDetrQModel.awq_fold_declarations(None, layer) == []


_DEFORMABLE_TARGETS = {"self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_deformable_detection_inventory():
    config = DeformableDetrConfig.load(_RELEASE.with_name("deformable_detr"))
    with torch.device("meta"):
        native = DeformableDetrForObjectDetection(config)
    shapes = {k: list(t.shape) for k, t in native.state_dict().items()}
    assert len(shapes) == 549
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "2400b4a6e846db30854b5df00f8677e5eb9cbb873c3d2160854b3845ea7187c8"
    )
    plan = ModulePlan.from_tree(DeformableDetrQModel.module_tree)
    for layer in native.model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == _DEFORMABLE_TARGETS
        assert DeformableDetrQModel.awq_fold_declarations(None, layer) == []
    for flag in ("two_stage", "with_box_refine"):
        with pytest.raises(ValueError, match="single-stage"):
            DeformableDetrConfig(**{flag: True})


@torch.inference_mode()
def test_deformable_pixel_centers_and_padding():
    model = _model(DeformableDetrForObjectDetection)
    captured = {}

    def capture(module, args, kwargs):
        captured.update(kwargs)

    hook = model.model.encoder.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    pixels = torch.randn(2, 3, 96, 128)
    mask = torch.ones(2, 96, 128)
    mask[1, :, 64:] = 0
    result = model(pixels, pixel_mask=mask)
    hook.remove()
    assert result.logits.shape == (2, 5, 3)
    assert captured["shapes"] == [(12, 16), (6, 8), (3, 4), (2, 2)]
    assert not captured["visible"][1, 8]
    torch.testing.assert_close(captured["anchors"][0, 0, 0], torch.tensor([0.5 / 16, 0.5 / 12]))
    phase = torch.tensor(torch.pi / 12)
    torch.testing.assert_close(captured["position_embeddings"][0, 0, :2], torch.stack([phase.sin(), phase.cos()]))
    assert torch.isfinite(result.pred_boxes).all()


def _model(detector=DetrForObjectDetection):
    return detector(
        detector.config_class(
            num_labels=3,
            num_queries=5,
            hidden_size=128 if detector is DetrForSegmentation else 32,
            intermediate_size=64,
            num_hidden_layers=1,
            decoder_layers=2 if detector in (ConditionalDetrForObjectDetection, DabDetrForObjectDetection) else 1,
            decoder_ffn_dim=64,
        )
    ).eval()


@torch.inference_mode()
def test_padding_mask_excludes_spatial_tokens_from_queries():
    processor = DetrProcessor.load(_RELEASE)
    batch = processor(
        [torch.zeros(3, 64, 96, dtype=torch.uint8), torch.zeros(3, 64, 64, dtype=torch.uint8)], do_resize=False
    )
    assert batch.pixel_mask.sum((1, 2)).tolist() == [6144, 4096]
    model = _model()
    result = model(**batch)
    assert result.logits.shape == (2, 5, 4)
    assert result.pred_boxes.shape == (2, 5, 4)
    assert not torch.equal(result.logits[1], model(batch.pixel_values).logits[1])
    with pytest.raises(ValueError, match="mask"):
        model(batch.pixel_values, pixel_mask=batch.pixel_mask[:1])
    with pytest.raises(ValueError, match="nonempty"):
        model(batch.pixel_values[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize(
    ("release", "detector"),
    [
        (_RELEASE, DetrForObjectDetection),
        (_RELEASE, DetrModel),
        (_RELEASE / "panoptic", DetrForSegmentation),
        (_TABLE, TableTransformerForObjectDetection),
        (_RELEASE.with_name("dab_detr"), DabDetrForObjectDetection),
        (_RELEASE.with_name("conditional_detr"), ConditionalDetrForObjectDetection),
        (_RELEASE.with_name("deformable_detr"), DeformableDetrForObjectDetection),
    ],
)
def test_encoder_quantization_and_reload(tmp_path, method, release, detector):
    root = tmp_path / "dense"
    root.mkdir()
    shutil.copy(release / "preprocessor_config.json", root)
    dense = _model(detector)
    state = dense.state_dict()
    deformable = detector is DeformableDetrForObjectDetection
    targets = _DEFORMABLE_TARGETS if deformable else _TARGETS
    key_fn = deformable_key if deformable else checkpoint_key
    for key in (
        "model.backbone.conv_encoder.model.conv1.weight",
        "model.encoder.layers.0.self_attn.value_proj.weight" if deformable else "model.encoder.layers.0.self_attn.q_proj.weight",
        "model.decoder.layers.0.encoder_attn.out_proj.bias",
    ):
        state[key] = state.pop(key_fn(key))
    if deformable:
        for key in ("class_embed.0.weight", "bbox_embed.0.layers.2.bias", "model.level_embed",
                    "model.encoder.layers.0.self_attn.sampling_offsets.weight"):
            state[key] = state.pop(key_fn(key))
    if detector is ConditionalDetrForObjectDetection:
        for key in ("model.decoder.layers.0.ca_qpos_proj.weight", "model.decoder.layers.1.ca_qpos_sine_proj.bias"):
            state[key] = state.pop(conditional_key(key))
    if detector is DabDetrForObjectDetection:
        for key in (
            "model.decoder.layers.1.cross_attn.cross_attn_query_pos_sine_proj.weight",
            "model.encoder.layers.0.activation_fn.weight",
            "class_embed.bias",
        ):
            state[key] = state.pop(dab_key(key))
    panoptic = detector is DetrForSegmentation
    if panoptic:
        state["bbox_attention.q_linear.weight"] = state.pop("bbox_attn.q.weight")
        state["bbox_attention.k_linear.bias"] = state.pop("bbox_attn.k.bias")
        state = {("detr." + key if key.startswith(("model.", "class_labels_classifier.", "bbox_predictor.")) else key): t
                 for key, t in state.items()}
    if detector is DetrModel:
        state = {key.removeprefix("model."): value for key, value in state.items()}
    dense.save(root, state_dict=state)
    options = {
        "attn": EagerAttn() if detector is DabDetrForObjectDetection else SDPAttn(),
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    if panoptic:
        model = GPTQModel.load(tmp_path, quantization=config, **{**options, "hub": HubConfig(offline=True, subfolder="dense")})
        assert isinstance(model, DetrSegmentationQModel)
    else:
        model = GPTQModel.load(root, quantization=config, **options)
    if detector is DetrModel and method is AWQConfig:  # GPTQ defers materialization until calibration.
        torch.testing.assert_close(model.model.state_dict(), dense.bfloat16().state_dict(), atol=0, rtol=0)
    rows = [model.processor(torch.randint(256, (3, 96, 128), dtype=torch.uint8), do_resize=False) for _ in range(3)]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert {key for key in f.keys() if key.endswith(".qweight")} == {
            "model.encoder.layers.0." + leaf + ".qweight" for leaf in targets
        }
        retained = ["model.backbone.conv1.weight", "model.decoder.layers.0.cross_attn.out.bias"]
        if panoptic:
            retained.extend(("bbox_attn.q.weight", "bbox_attn.k.bias", "mask_head.out_lay.weight"))
        for key in retained:
            torch.testing.assert_close(f.get_tensor(key), dense.state_dict()[key].bfloat16())
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert isinstance(loaded.processor, DetrProcessor)
    assert type(loaded.model) is detector
    with torch.inference_mode():
        inputs = rows[0].to(dtype=torch.bfloat16)
        before, after = model(**inputs), loaded(**inputs)
        if detector is DetrModel:
            assert set(after) == {"last_hidden_state", "encoder_last_hidden_state"}
            assert after.last_hidden_state.shape == (1, 5, 32)
            assert after.encoder_last_hidden_state.shape == (1, 12, 32)
            for name in after:
                torch.testing.assert_close(before[name], after[name], atol=0, rtol=0)
            return
        torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
        torch.testing.assert_close(before.pred_boxes, after.pred_boxes, atol=0, rtol=0)
        if panoptic:
            assert after.pred_masks.shape == (1, 5, 24, 32)
            torch.testing.assert_close(before.pred_masks, after.pred_masks, atol=0, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_masked_features_cannot_affect_valid_encoder_tokens_or_object_queries(attention):
    from gptqmodel.models.ports.detr.modeling import DetrStack, spatial_positions

    config = DetrConfig(hidden_size=32, num_hidden_layers=2, decoder_layers=1, attn_implementation=attention)
    encoder = DetrStack(config).eval()
    decoder = DetrStack(config, decoder=True).eval()
    features = torch.randn(1, 6, 32)
    valid = torch.tensor([[[True, True, False], [True, True, False]]])
    positions = spatial_positions(valid, 32)
    mask = torch.zeros(1, 1, 1, 6).masked_fill(~valid.flatten(1)[:, None, None], -torch.inf)
    query = torch.randn(1, 3, 32)

    def detect(values):
        memory = encoder(values, position_embeddings=positions, attention_mask=mask)
        result = decoder(
            torch.zeros_like(query), position_embeddings=query, attention_mask=mask, memory=memory, spatial=positions
        )
        return memory, result

    memory, result = detect(features)
    features[:, 2::3] *= -50
    shifted, after = detect(features)
    assert not torch.equal(memory[:, 2::3], shifted[:, 2::3])
    torch.testing.assert_close(memory[valid.flatten(1)], shifted[valid.flatten(1)], atol=0, rtol=0)
    torch.testing.assert_close(result, after, atol=0, rtol=0)


def test_table_detector_scalar_long_edge_and_pre_norm():
    processor = DetrProcessor.load(_TABLE)
    image = torch.zeros(3, 100, 80, dtype=torch.uint8)
    assert processor(image).pixel_values.shape == (1, 3, 800, 640)
    layer = _model(TableTransformerForObjectDetection).model.encoder.layers[0]
    state = torch.randn(2, 6, 32)
    positions = torch.randn_like(state)
    with torch.no_grad():
        normalized = layer.input_layernorm(state)
        shifted = normalized + positions
        residual = state + layer.self_attn(shifted, shifted, normalized)
        expected = residual + layer.mlp(layer.pre_mlp_layernorm(residual))
        torch.testing.assert_close(layer(state, position_embeddings=positions), expected)


@torch.inference_mode()
def test_conditional_reference_points_and_sigmoid_postprocessing():
    model = _model(ConditionalDetrForObjectDetection)
    decoder = model.model.decoder
    assert decoder.layers[0].cross_attn.query_position is not None
    assert decoder.layers[1].cross_attn.query_position is None
    assert decoder.layers[1].cross_attn.query_sine is not None
    decoder.ref_point_head.layers[-1].weight.zero_()
    decoder.ref_point_head.layers[-1].bias.copy_(torch.tensor([-1.0, 2.0]))
    model.bbox_predictor.layers[-1].weight.zero_()
    model.bbox_predictor.layers[-1].bias.copy_(torch.tensor([0.25, 0.0, -1.5, 0.5]))
    output = model(torch.rand(1, 3, 64, 96))
    expected = torch.tensor([-0.75, 2.0, -1.5, 0.5]).sigmoid()
    torch.testing.assert_close(output.pred_boxes, expected.expand(1, 5, 4))
    assert output.logits.shape == (1, 5, 3)
    output.logits = torch.linspace(-3, 2, 150).view(1, 5, 30)
    processor = ConditionalDetrProcessor.load(_RELEASE.with_name("conditional_detr"))
    (result,) = processor.post_process_object_detection(output, threshold=0)
    torch.testing.assert_close(result["scores"], output.logits.flatten().flip(0)[:100].sigmoid())
    assert result["labels"][:2].tolist() == [29, 28]


@torch.inference_mode()
def test_dab_zero_refinements_preserve_learned_box_anchors():
    model = _model(DabDetrForObjectDetection)
    decoder = model.model.decoder
    decoder.bbox_embed.layers[-1].weight.zero_()
    decoder.bbox_embed.layers[-1].bias.zero_()
    result = model(torch.randn(1, 3, 64, 96))
    torch.testing.assert_close(result.pred_boxes[0], model.model.query_refpoint_embeddings.weight.sigmoid())
    assert result.logits.shape == (1, 5, 3)
    assert decoder.layers[1].cross_attn.query_position is None


@torch.inference_mode()
def test_dab_query_scaling_precedes_dot_product():
    config = DabDetrForObjectDetection.config_class(hidden_size=32, encoder_attention_heads=4, attn_implementation="eager")
    from gptqmodel.models.ports.detr.modeling import DetrAttn

    module = DetrAttn(config, 32, 4, 0.0).eval()
    state = torch.randn(2, 13, 32)
    q, k, v = (projection(state).view(2, 13, 4, 8).transpose(1, 2) for projection in (module.q, module.k, module.v))
    scores = (q * (8 ** -0.5)) @ k.transpose(-1, -2)
    expected = module.out((scores.softmax(-1) @ v).transpose(1, 2).flatten(-2))
    torch.testing.assert_close(module(state, state, state), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_panoptic_padded_queries_and_joint_spatial_normalization():
    with pytest.raises(ValueError, match="architecture"):
        detr_definition(["DetrForSegmentation", "DetrForObjectDetection"])
    model = _model(DetrForSegmentation)
    pixels = torch.randn(2, 3, 96, 128)
    valid = torch.ones(2, 96, 128)
    valid[1, :, 64:] = 0
    result = model(pixels, pixel_mask=valid)
    assert result.pred_masks.shape == (2, 5, 24, 32)
    _, _, mask, features, sides = model.model(pixels, valid)
    weights = model.bbox_attn(result.last_hidden_state, result.encoder_last_hidden_state, mask)
    torch.testing.assert_close(weights.sum((2, 3)), torch.ones(2, 5))
    assert weights[1, :, :, mask[1, 0, 0] < 0].count_nonzero() == 0
    # Repeat queries across the working-set boundary and retain batch ownership.
    expanded = model.mask_head(features, weights.repeat(1, 2, 1, 1), sides)
    torch.testing.assert_close(expanded, result.pred_masks.repeat(1, 2, 1, 1), atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_panoptic_reference_masks_on_rectangular_padded_batch():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    pytest.importorskip("timm")
    config = oracle.DetrConfig(
        backbone="resnet50", use_pretrained_backbone=False, d_model=128, encoder_layers=1, decoder_layers=1,
        encoder_ffn_dim=64, decoder_ffn_dim=64, num_queries=5, num_labels=3, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = oracle.DetrForSegmentation(config).eval()
    native = _model(DetrForSegmentation)
    # Transformers 5.26 stores the mask pyramid differently from the published checkpoint.
    paths = {"backbone.model.": "backbone.", "mask_head.output_conv.": "mask_head.out_lay.",
             "bbox_attention.q_proj.": "bbox_attn.q.", "bbox_attention.k_proj.": "bbox_attn.k."}
    for i in range(1, 6):
        src = f"conv{i}" if i <= 2 else f"fpn_stages.{i - 3}.refine"
        paths[f"mask_head.{src}.conv."] = f"mask_head.lay{i}."
        paths[f"mask_head.{src}.norm."] = f"mask_head.gn{i}."
        if i > 2:
            paths[f"mask_head.fpn_stages.{i - 3}.fpn_adapter."] = f"mask_head.adapter{i - 2}."
    state = {}
    for key, tensor in reference.state_dict().items():
        for src, dst in paths.items():
            key = key.replace(src, dst)
        state[checkpoint_key(key)] = tensor
    state.update({key: tensor for key, tensor in native.state_dict().items() if key.endswith("num_batches_tracked")})
    native.load_state_dict(state, strict=True)
    pixels = torch.randn(2, 3, 96, 128, generator=torch.Generator().manual_seed(19))
    valid = torch.ones(2, 96, 128, dtype=torch.long)
    valid[1, :, 64:] = 0
    actual = native(pixels, pixel_mask=valid)
    expected = reference(pixels, pixel_mask=valid)
    for key in ("pred_boxes", "logits", "pred_masks"):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_deformable_features_reload(tmp_path, recipe):
    from gptqmodel.models.local import local_model_loader_for_config

    loader = local_model_loader_for_config({"model_type": "deformable_detr", "architectures": ["DeformableDetrModel"]})
    assert loader.model_class.endswith(".DeformableDetrModel")
    source = tmp_path / "source"
    source.mkdir()
    shutil.copy(_RELEASE.with_name("deformable_detr") / "preprocessor_config.json", source)
    detector = _model(DeformableDetrForObjectDetection).bfloat16()
    dense = DeformableDetrModel(detector.config).eval()
    state = detector.model.state_dict()
    for name in ("model.backbone.conv_encoder.model.conv1.weight", "model.level_embed",
                 "model.encoder.layers.0.self_attn.value_proj.weight"):
        state[name] = state.pop(deformable_key(name).removeprefix("model."))
    dense.save(source, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    options = {"attn": SDPAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    config = recipe(bits=4, group_size=16, placement=cpu, fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    model = GPTQModel.load(source, placement=cpu, **options)
    assert type(model.model) is DeformableDetrModel
    rows = [model.processor(torch.randint(256, (3, 96, 128), dtype=torch.uint8), do_resize=False) for _ in range(3)]
    batch = rows[0].to(dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = detector(**batch)
        actual = model(**batch)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
        torch.testing.assert_close(actual.intermediate_hidden_states[:, -1], actual.last_hidden_state)
        torch.testing.assert_close(actual.intermediate_reference_points[:, 0], actual.init_reference_points)
    model = GPTQModel.load(source, quantization=config, **options)
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert {key for key in f.keys() if key.endswith(".qweight")} == {
            "encoder.layers.0." + leaf + ".qweight" for leaf in _DEFORMABLE_TARGETS
        }
    loaded = GPTQModel.load(dst, placement=cpu, **options)
    with torch.inference_mode():
        before, after = model(**batch), loaded(**batch)
        assert len(after) == 5
        for key in before:
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
