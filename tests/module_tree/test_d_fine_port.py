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
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.d_fine import DFineFeaturesQModel, DFineQModel
from gptqmodel.models.definitions.deimv2 import Deimv2FeaturesQModel, Deimv2QModel
from gptqmodel.models.definitions.pp_doclayout_v2 import PPDocLayoutV2QModel
from gptqmodel.models.definitions.pp_doclayout_v3 import PPDocLayoutV3QModel
from gptqmodel.models.definitions.pp_doclayout_v4 import PPDocLayoutV4FeaturesQModel, PPDocLayoutV4QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.d_fine.checkpoint import checkpoint_key, feature_key
from gptqmodel.models.ports.d_fine.features import DFineModel
from gptqmodel.models.ports.d_fine.modeling import DFineForObjectDetection
from gptqmodel.models.ports.deimv2.checkpoint import checkpoint_key as deim_key
from gptqmodel.models.ports.deimv2.features import Deimv2Model
from gptqmodel.models.ports.deimv2.modeling import Deimv2ForObjectDetection
from gptqmodel.models.ports.pp_doclayout_v2.checkpoint import checkpoint_key as layout_key
from gptqmodel.models.ports.pp_doclayout_v2.modeling import PPDocLayoutV2ForObjectDetection
from gptqmodel.models.ports.pp_doclayout_v3.checkpoint import checkpoint_key as page_key
from gptqmodel.models.ports.pp_doclayout_v3.modeling import PPDocLayoutV3ForObjectDetection
from gptqmodel.models.ports.pp_doclayout_v4.checkpoint import checkpoint_key as polygon_key
from gptqmodel.models.ports.pp_doclayout_v4.checkpoint import feature_key as polygon_feature_key
from gptqmodel.models.ports.pp_doclayout_v4.modeling import PPDocLayoutV4ForObjectDetection, PPDocLayoutV4Model
from gptqmodel.models.ports.runtime.vision import deformable_bilinear_sample
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/ports"
DETECTORS = pytest.mark.parametrize("definition, detector, translate", [
    (PPDocLayoutV2QModel, PPDocLayoutV2ForObjectDetection, layout_key),
    (PPDocLayoutV3QModel, PPDocLayoutV3ForObjectDetection, page_key),
    (PPDocLayoutV4QModel, PPDocLayoutV4ForObjectDetection, polygon_key),
    (PPDocLayoutV4FeaturesQModel, PPDocLayoutV4Model, polygon_feature_key),
    (DFineQModel, DFineForObjectDetection, checkpoint_key),
    (DFineFeaturesQModel, DFineModel, feature_key),
    (Deimv2QModel, Deimv2ForObjectDetection, deim_key),
])
TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def _release_config(detector):
    return json.loads((FIXTURES / detector.config_class.model_type / "config.json").read_text())


@DETECTORS
def test_d_fine_released_tensor_inventory_and_projection_plan(definition, detector, translate):
    with torch.device("meta"):
        model = detector(detector.config_class.from_dict(_release_config(detector)))
    owners = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if definition is PPDocLayoutV2QModel:
        assert len(owners) == 1003
        assert digest == "95fd582deeee4ef178b55c70984e202c2794c3404c1e2ac9b4a4b548fff04140"
    elif definition is PPDocLayoutV3QModel:
        assert len(owners) == 907
        assert digest == "2492cef07264d9d16e6d6532e630e671b17dfeb59f52b8ae1fce87e16b1639c7"
    elif issubclass(definition, PPDocLayoutV4QModel):
        assert len(owners) == 931
        assert digest == "c9eb1d48b1ae997a03c4b6eaf6b197e7408e68f398b38792231aca291916b488"
    elif definition is DFineFeaturesQModel:
        assert len(owners) == 620
        assert digest == "d6a7106ef759c8ee4f948e79b1a94398f826320383a73c4cc5b02e6cfe1b8205"
    elif definition is Deimv2QModel:
        assert len(owners) == 619
        assert digest == "67dea682b57b528092b9e0516db146b1bac9e67051d6d49c7e36f52d349548c7"
    else:
        assert len(owners) == 644
        assert digest == "4802a97e9feedd33241169db759aa43261313d61793305e0c8db451ddcbc5c9e"
    plan = ModulePlan.from_tree(definition.module_tree)
    layer = model.model.encoder.layers[0]
    paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    assert all(plan.find(path) is not None for path in paths)
    assert {path for path in paths if plan.find(path).quantize} == TARGETS
    assert plan.find("self_attn.query_position") is None
    wrapper = object.__new__(definition)
    assert wrapper.awq_fold_declarations(layer) == []


@pytest.mark.parametrize("layout", [{"encoder_type": "lite"}, {"use_gateway": False}, {"num_feature_levels": 3}])
def test_deimv2_rejects_unsupported_feature_layouts(layout):
    settings = {**_release_config(Deimv2ForObjectDetection), **layout}
    with pytest.raises(ValueError, match="Nano HGNetV2"):
        Deimv2ForObjectDetection.config_class.from_dict(settings)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deformable_sampler_with_unequal_points_and_zero_padding(dtype):
    memory = torch.tensor([1, 3, 5, 7, 20, 60], dtype=dtype).reshape(1, 6, 1, 1)
    points = torch.tensor([0.25, 0.25, 0.0, 0.0, 0.75, 0.5], dtype=dtype).reshape(1, 1, 1, 3, 2)
    weights = torch.tensor([0.125, 0.375, 0.5], dtype=dtype).reshape(1, 1, 1, 3)
    actual = deformable_bilinear_sample(memory, ((2, 2), (1, 2)), points, weights, (2, 1))
    # The points select 1, one quarter of 1 at the zero-padded edge, and 60.
    expected = torch.tensor(0.125 + 0.375 * 0.25 + 30, dtype=dtype).reshape(1, 1, 1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@DETECTORS
@torch.inference_mode()
def test_d_fine_rectangular_logits_and_boxes_match_reference(definition, detector, translate):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {**_release_config(detector), "num_queries": 12}
    if definition is PPDocLayoutV2QModel:
        settings["class_thresholds"] = [0.0] * 25
    with torch.random.fork_rng():
        torch.manual_seed(4)
        reference_cfg = getattr(transformers, detector.config_class.__name__)(**settings)
        reference_cfg._attn_implementation = "eager"
        reference = getattr(transformers, detector.__name__)(reference_cfg).eval()
    native = detector(detector.config_class(**settings, attn_implementation="eager")).eval()
    state = {
        translate(name): weight for name, weight in reference.state_dict().items()
        if not name.startswith(("class_embed.", "bbox_embed.", "reading_order.encoder.rel_pos_"))
    }
    native.load_state_dict(state, strict=True)
    pixels = torch.rand(2, 3, 96, 128, generator=torch.Generator().manual_seed(19))
    expected = reference(pixel_values=pixels)
    actual = native(pixel_values=pixels)
    if detector is DFineModel:
        assert tuple(actual) == tuple(expected)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=2e-4, rtol=1e-4)
        return
    if definition in (PPDocLayoutV2QModel, PPDocLayoutV3QModel):
        torch.testing.assert_close(actual.order_logits, expected.order_logits, atol=2e-4, rtol=1e-4)
    if definition is PPDocLayoutV3QModel:
        torch.testing.assert_close(actual.out_masks, expected.out_masks, atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(actual.init_reference_points, expected.init_reference_points)
    if issubclass(definition, PPDocLayoutV4QModel):
        for key in ("warp_params", "relative_order_logits", "successor_order_logits", "init_reference_points"):
            torch.testing.assert_close(actual[key], expected[key], atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-4, rtol=1e-4)
    if detector is PPDocLayoutV4Model:
        assert tuple(actual) == tuple(expected)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=2e-4, rtol=1e-4)
        return
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_deimv2_features(tmp_path, method):
    _round_trip(tmp_path, method, Deimv2FeaturesQModel, Deimv2Model, deim_key)


@DETECTORS
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_d_fine_nested_assets_and_encoder_quantization(tmp_path, method, definition, detector, translate):
    _round_trip(tmp_path, method, definition, detector, translate)


def _round_trip(tmp_path, method, definition, detector, translate):
    pytest.importorskip("torchvision")
    from PIL import Image

    from gptqmodel.models.ports.d_fine.processing import DFineImageProcessor, DFineProcessor

    source = tmp_path / "variants/nano"
    with torch.random.fork_rng():
        torch.manual_seed(12)
        settings = {**_release_config(detector), "num_queries": 12}
        native = detector(detector.config_class(**settings)).eval()
        # Keep synthetic HGNet features large enough to square in the FP32 Hessian.
        for module in native.model.backbone.modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(module.weight)
    released_aliases = {
        "model.backbone.model.embedder.stem1.convolution.weight": "model.backbone.stem.layers.0.conv.weight",
        "model.encoder.encoder.0.layers.0.self_attn.q_proj.weight": "model.encoder.layers.0.self_attn.q.weight",
        "model.encoder.encoder.0.layers.0.fc2.bias": "model.encoder.layers.0.mlp.down.bias",
        "model.decoder.layers.0.encoder_attn.attention_weights.weight":
            "model.decoder.layers.0.cross_attn.sampling_weights.weight",
    }
    if definition in (Deimv2QModel, Deimv2FeaturesQModel):
        released_aliases = {
            "model.conv_encoder.model.embedder.stem1.convolution.weight": "model.backbone.stem.layers.0.conv.weight",
            "model.conv_encoder.encoder_input_proj.0.conv.weight": "model.encoder_input_proj.0.0.weight",
            "model.encoder.aifi.0.layers.0.self_attn.q_proj.weight": "model.encoder.layers.0.self_attn.q.weight",
            "model.decoder.layers.0.mlp.gate_proj.weight": "model.decoder.layers.0.mlp.gate.weight",
        }
    if definition is PPDocLayoutV2QModel:
        released_aliases["reading_order.encoder.layer.0.attention.self.query.weight"] = (
            "reading_order.layers.0.self_attn.q.weight"
        )
    if definition is PPDocLayoutV3QModel:
        released_aliases["model.decoder_global_pointer.dense.weight"] = "model.fused_qk.weight"
    if issubclass(definition, PPDocLayoutV4QModel):
        released_aliases["model.decoder_roor_global_pointer.q_proj.weight"] = "model.successor.q.weight"
        released_aliases["model.decoder_order_head.5.bias"] = "model.relative.proj.5.bias"
    state = native.state_dict()
    for released, owner in released_aliases.items():
        assert translate(released) == owner
        state[released] = state.pop(owner)
    if definition in (DFineFeaturesQModel, Deimv2FeaturesQModel, PPDocLayoutV4FeaturesQModel):
        state = {key.removeprefix("model."): value for key, value in state.items()}
    native.save(source, state_dict=state)
    DFineProcessor(DFineImageProcessor(size={"height": 192, "width": 224})).save(source)
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": EagerAttn()}
    if detector in (DFineModel, PPDocLayoutV4Model):
        from gptqmodel.models.local import local_model_loader_for_config

        assert local_model_loader_for_config(json.loads((source / "config.json").read_text())) is definition.loader
        options["attn"] = SDPAttn()
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/nano", offline=True), **options)
    assert working.tokenizer is None
    generator = torch.Generator().manual_seed(55)
    images = [Image.fromarray(torch.randint(0, 256, (192, 224, 3), dtype=torch.uint8, generator=generator).numpy())
              for _ in range(6)]
    rows = [working.processor(image) for image in images]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    working.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == {
        f"model.encoder.layers.0.{name}" for name in TARGETS
    }
    assert packed.tokenizer is None
    assert packed.processor.image_processor.size == {"height": 192, "width": 224}
    channels = 32 if issubclass(definition, (PPDocLayoutV2QModel, PPDocLayoutV3QModel, PPDocLayoutV4QModel)) else 16
    assert packed.model.model.backbone.stem.layers[0].conv.weight.shape == (channels, 3, 3, 3)
    encoded = packed.processor(images[0]).to(torch.bfloat16)
    with torch.inference_mode():
        before, after = working(**encoded), packed(**encoded)
    if definition in (PPDocLayoutV2QModel, PPDocLayoutV3QModel):
        torch.testing.assert_close(after.order_logits, before.order_logits, atol=0, rtol=0)
    if definition is PPDocLayoutV3QModel:
        torch.testing.assert_close(after.out_masks, before.out_masks, atol=0, rtol=0)
    if issubclass(definition, PPDocLayoutV4QModel):
        for key in ("warp_params", "relative_order_logits", "successor_order_logits"):
            assert torch.isfinite(after[key]).all()
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
        assert after.warp_params.shape == (1, 5)
        if detector is PPDocLayoutV4Model:
            assert type(working) is type(packed) is definition
            assert after[0].shape == (1, 12, native.config.hidden_size)
            assert after.intermediate_reference_points.shape == (1, 6, 12, 10)
            assert "pred_boxes" not in after
            torch.testing.assert_close(before.to_tuple(), after.to_tuple(), atol=0, rtol=0)
            return
        assert after.pred_boxes.shape == (1, 12, 10)
    if definition in (DFineFeaturesQModel, Deimv2FeaturesQModel):
        assert type(working) is type(packed) is definition
        assert not hasattr(packed.model.model.decoder, "class_embed")
        assert after.last_hidden_state.shape == (1, 12, 128)
        torch.testing.assert_close(after.intermediate_hidden_states[-1], after.last_hidden_state)
        torch.testing.assert_close(after.init_reference_points.sigmoid(), after.enc_topk_bboxes)
        torch.testing.assert_close(dict(before), dict(after), atol=0, rtol=0)
        return
    assert torch.isfinite(after.logits).all()
    torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
    torch.testing.assert_close(before.pred_boxes, after.pred_boxes, atol=0, rtol=0)


@pytest.mark.parametrize("version", [2, 3])
def test_layout_page_processor_preserves_multilabel_regions_and_reading_order(version):
    from types import SimpleNamespace

    from PIL import Image

    from gptqmodel.models.ports.pp_doclayout_v2.processing import PPDocLayoutV2ImageProcessor
    from gptqmodel.models.ports.pp_doclayout_v3.processing import PPDocLayoutV3ImageProcessor

    processor_class = PPDocLayoutV3ImageProcessor if version == 3 else PPDocLayoutV2ImageProcessor
    processor = processor_class.load(FIXTURES / f"pp_doclayout_v{version}")
    outputs = SimpleNamespace(
        logits=torch.tensor([[[8.0, 7.0], [-1.0, 6.0], [-2.0, -3.0]]]),
        pred_boxes=torch.tensor([[[0.5, 0.5, 0.5, 0.5], [0.25, 0.5, 0.5, 1.0], [0.4, 0.5, 0.1, 0.1]]]),
        order_logits=torch.tensor([[[-10000.0, -10.0, 10.0], [-10000.0, -10000.0, 10.0],
                                    [-10000.0, -10000.0, -10000.0]]]),
    )
    result, = processor.post_process_object_detection(outputs, target_sizes=[(100, 200)])
    assert result["order_seq"].tolist() == [0, 1, 1]
    assert result["labels"].tolist() == [1, 0, 1]
    assert result["boxes"].tolist() == [[0, 0, 100, 100], [50, 25, 150, 75], [50, 25, 150, 75]]
    with pytest.raises(ValueError, match="per page"):
        processor.post_process_object_detection(outputs, target_sizes=[(5, 10), (6, 11)])
    image = Image.new("RGB", (17, 19), "white")
    image.putpixel((8, 9), (0, 0, 0))
    pixels = processor(image, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 800, 800)
    assert pixels[0, 0, 0, 0] == 1


def test_mask_boxes_use_exclusive_pixel_edges_and_zero_for_empty_queries():
    from gptqmodel.models.ports.pp_doclayout_v3.modeling import mask_boxes

    active = torch.zeros(1, 3, 4, 8, dtype=torch.bool)
    active[0, 0, 1:3, 2:6] = True
    active[0, 1, -1, -1] = True
    expected = torch.tensor([[[.5, .5, .5, .5], [15 / 16, 7 / 8, 1 / 8, 1 / 4], [0., 0., 0., 0.]]])
    torch.testing.assert_close(mask_boxes(active), expected)


def test_mask_boxes_normalize_corners_before_refinement():
    from gptqmodel.models.ports.pp_doclayout_v3.modeling import mask_boxes

    # Rounding extents before normalization changes the decoder's sampling grid.
    mask = torch.zeros(1, 1, 4, 80, dtype=torch.bool)
    mask[..., 72:73] = True
    left, right = torch.tensor([72., 73.]) / 80
    expected = torch.stack(((left + right) / 2, right - left))
    torch.testing.assert_close(mask_boxes(mask)[0, 0, ::2], expected, atol=0, rtol=0)


@pytest.mark.parametrize("overrides", [{"x4_feat_dim": 32}, {"mask_feature_channels": [32, 64]},
                                       {"learn_initial_query": True}])
def test_layout_v3_rejects_incompatible_mask_guidance(overrides):
    detector = PPDocLayoutV3ForObjectDetection
    with pytest.raises(ValueError, match="mask-guided"):
        detector.config_class.from_dict({**_release_config(detector), **overrides})


def test_layout_v4_quadrilaterals_and_reading_order():
    from types import SimpleNamespace

    from gptqmodel.models.ports.pp_doclayout_v4.modeling import OrderFusion, PolygonDecoder
    from gptqmodel.models.ports.pp_doclayout_v4.processing import PPDocLayoutV4ImageProcessor

    boxes = torch.tensor([[
        [0.75, 0.75, 0.25, 0.375, 0.75, 0.375, 0.75, 0.625, 0.25, 0.625],
        [0.25, 0.25, 0.25, 0.375, 0.75, 0.375, 0.75, 0.625, 0.25, 0.625],
    ]])
    torch.testing.assert_close(PolygonDecoder.sampling_boxes(boxes),
                               torch.tensor([[[0.75, 0.75, 0.5, 0.25], [0.25, 0.25, 0.5, 0.25]]]))
    fusion = OrderFusion(SimpleNamespace(s2r_a_init=1.0, s2r_b_init=1.0, s2r_steps=3, s2r_damping=0.5))
    order = fusion(torch.zeros(1, 2, 2), torch.tensor([[[-10000., -100.], [100., -10000.]]]))
    torch.testing.assert_close(order, torch.tensor([[[0., -1.], [1., 0.]]]))
    output = SimpleNamespace(pred_boxes=boxes, relative_order_logits=order, successor_order_logits=order,
                             logits=torch.tensor([[[4., -1.], [-1., 1.]]]), warp_params=torch.ones(1, 5))
    process = PPDocLayoutV4ImageProcessor().post_process_object_detection
    page, = process(output, target_sizes=[(80, 200)])
    assert page["labels"].tolist() == [1, 0]
    assert page["boxes"].tolist() == [[0., 10., 100., 30.], [100., 50., 200., 70.]]
    assert process(output, threshold=1, target_sizes=[(80, 200)])[0]["polygon_points"].shape == (0, 4, 2)
    output.logits[0, 0, 1] = 3
    duplicate, = process(output, target_sizes=[(80, 200)])
    assert duplicate["order_seq"].tolist() == [0, 0]
    assert duplicate["labels"].tolist() == [0, 1]
    assert duplicate["boxes"].tolist() == [[100., 50., 200., 70.]] * 2


def test_layout_v4_resize_rounds_after_bicubic_interpolation():
    from gptqmodel.models.ports.pp_doclayout_v4.processing import PPDocLayoutV4ImageProcessor
    from gptqmodel.models.ports.runtime.image_utils import SizeDict

    image = torch.randint(2, (1, 3, 48, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(42)) * 255
    expected = torch.nn.functional.interpolate(image.float(), (32, 32), mode="bicubic", align_corners=False)
    processor = PPDocLayoutV4ImageProcessor()
    actual = processor.resize(image, SizeDict(height=32, width=32), resample=processor.resample)
    torch.testing.assert_close(actual, expected.clamp(0, 255).round().to(torch.uint8))


def test_layout_v4_successor_chain_decays_over_three_hops():
    from types import SimpleNamespace

    from gptqmodel.models.ports.pp_doclayout_v4.modeling import OrderFusion

    fusion = OrderFusion(SimpleNamespace(s2r_a_init=2.0, s2r_b_init=1.0, s2r_steps=3, s2r_damping=0.5))
    successors = torch.full((1, 4, 4), -10000.)
    successors.diagonal(offset=1, dim1=-2, dim2=-1).fill_(100.)
    relative = torch.zeros_like(successors)
    relative[0, 3, 0] = 0.25
    order = fusion(relative, successors)
    torch.testing.assert_close(order[0, 0], torch.tensor([0., 2., 1., 0.25]))
    torch.testing.assert_close(order, -order.transpose(-1, -2))


def test_layout_v4_successor_links_keep_chains_together_and_break_cycles():
    from gptqmodel.models.ports.pp_doclayout_v4.processing import _reading_ranks

    relative = torch.full((5, 5), 10.).triu(1)
    relative = relative - relative.T
    successor = torch.full_like(relative, -10.)
    successor[3, 1] = 8
    successor[1, 4] = 6
    successor[4, 3] = 2
    assert _reading_ranks(relative, successor).argsort().tolist() == [0, 2, 3, 1, 4]


def _layout_v2_reference_pair(thresholds):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.pp_doclayout_v2.configuration import PPDocLayoutV2Config
    from gptqmodel.models.ports.pp_doclayout_v2.modeling import PPDocLayoutV2ForObjectDetection

    settings = {**_release_config(PPDocLayoutV2ForObjectDetection), "num_queries": 12, "class_thresholds": thresholds}
    with torch.random.fork_rng():
        torch.manual_seed(4)
        reference_config = transformers.PPDocLayoutV2Config(**settings)
        reference_config._attn_implementation = "eager"
        reference = transformers.PPDocLayoutV2ForObjectDetection(reference_config).eval()
    local = PPDocLayoutV2ForObjectDetection(
        PPDocLayoutV2Config(**settings, attn_implementation="eager")
    ).eval()
    mapped = {layout_key(name): value for name, value in reference.state_dict().items()}
    local.load_state_dict(
        {name: value for name, value in mapped.items() if name in local.state_dict()},
        strict=False,
    )
    return reference, local


def _zero_layout_heads(model):
    for module in model.model.decoder.class_embed:
        for parameter in module.parameters():
            parameter.data.zero_()
    for module in model.model.decoder.bbox_embed:
        for parameter in module.parameters():
            parameter.data.zero_()


@torch.inference_mode()
def test_layout_v2_includes_probabilities_equal_to_threshold():
    reference, local = _layout_v2_reference_pair([0.5] * 25)
    _zero_layout_heads(reference)
    _zero_layout_heads(local)
    pixels = torch.rand(2, 3, 96, 128, generator=torch.Generator().manual_seed(19))
    expected = reference(pixels)
    actual = local(pixels)
    torch.testing.assert_close(actual.order_logits, expected.order_logits, atol=1e-5, rtol=1e-5)
    assert (actual.order_logits > -9999).sum() == (expected.order_logits > -9999).sum() == 132


@torch.inference_mode()
def test_layout_v2_clamps_reading_order_boxes():
    reference, local = _layout_v2_reference_pair([0.0] * 25)
    for model in (reference, local):
        _zero_layout_heads(model)
        for head in model.model.decoder.bbox_embed:
            head.layers[-1].bias.data.copy_(torch.tensor([0.5, 0.5, 2.0, 2.0]))
    pixels = torch.rand(2, 3, 96, 128, generator=torch.Generator().manual_seed(19))
    expected = reference(pixels)
    actual = local(pixels)
    torch.testing.assert_close(actual.order_logits, expected.order_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes, atol=0, rtol=0)


@torch.inference_mode()
def test_layout_v2_bf16_reading_order_matches_reference():
    reference, local = _layout_v2_reference_pair([0.0] * 25)
    reference = reference.to(torch.bfloat16)
    local = local.to(torch.bfloat16)
    pixels = torch.rand(2, 3, 96, 128, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(19))
    expected = reference(pixels)
    actual = local(pixels)
    torch.testing.assert_close(actual.order_logits, expected.order_logits, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_layout_v2_fp16_reading_order_stays_finite():
    _, local = _layout_v2_reference_pair([0.0] * 25)
    local = local.to(torch.float16)
    pixels = torch.rand(2, 3, 96, 128, dtype=torch.float16, generator=torch.Generator().manual_seed(19))
    assert torch.isfinite(local(pixels).order_logits).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_deformable_sampler_cpu_half_precision_matches_grid_sample(dtype):
    memory = torch.randn(1, 6, 2, 4, generator=torch.Generator().manual_seed(6), dtype=dtype)
    locations = torch.rand(1, 2, 2, 3, 2, generator=torch.Generator().manual_seed(7), dtype=dtype)
    weights = torch.softmax(
        torch.randn(1, 2, 2, 3, generator=torch.Generator().manual_seed(8), dtype=dtype), dim=-1
    )
    spatial_shapes = ((2, 2), (1, 2))
    sample_counts = (2, 1)
    actual = deformable_bilinear_sample(memory, spatial_shapes, locations, weights, sample_counts)

    batch, _, heads, width = memory.shape
    per_level = memory.permute(0, 2, 3, 1).flatten(0, 1).split([4, 2], dim=-1)
    per_query = locations.permute(0, 2, 1, 3, 4).flatten(0, 1).split(sample_counts, dim=-2)
    sampled = []
    for flat, xy, (height, level_width) in zip(per_level, per_query, spatial_shapes, strict=True):
        feature = flat.reshape(batch * heads, width, height, level_width)
        sampled.append(torch.nn.functional.grid_sample(feature, 2 * xy - 1, align_corners=False))
    combined = torch.cat(sampled, dim=-1) * weights.transpose(1, 2).flatten(0, 1).unsqueeze(1)
    expected = combined.sum(-1).reshape(batch, heads * width, -1).transpose(1, 2).contiguous()
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layout_v3_mask_boxes_match_reference_dtype(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3 import mask_to_box_coordinate

    from gptqmodel.models.ports.pp_doclayout_v3.modeling import mask_boxes

    mask = torch.rand(2, 7, 9, generator=torch.Generator().manual_seed(5)) > 0.6
    mask[0, 0] = False
    expected = mask_to_box_coordinate(mask, dtype)
    actual = mask_boxes(mask, dtype=dtype)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layout_v4_page_warp_matches_reference(dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.pp_doclayout_v4.modeling_pp_doclayout_v4 import PPDocLayoutV4DeformHead

    from gptqmodel.models.ports.pp_doclayout_v4.configuration import PPDocLayoutV4Config
    from gptqmodel.models.ports.pp_doclayout_v4.modeling import PageWarp

    settings = {
        **_release_config(PPDocLayoutV4ForObjectDetection),
        "deform_conv_width": 8,
        "deform_kbins": 5,
        "deform_krange": 1.5,
    }
    reference = PPDocLayoutV4DeformHead(transformers.PPDocLayoutV4Config(**settings))
    local = PageWarp(PPDocLayoutV4Config(**settings))
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.normal_(0, 0.1)
    reference.load_state_dict(local.state_dict(), strict=True)
    reference, local = reference.to(dtype), local.to(dtype)
    features = torch.randn(
        1, settings["encoder_hidden_dim"], 4, 4, generator=torch.Generator().manual_seed(4), dtype=dtype
    )
    with torch.inference_mode():
        expected = reference(features)
        actual = local(features)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_layout_v4_order_scores_dropout_matches_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.pp_doclayout_v4.modeling_pp_doclayout_v4 import PPDocLayoutV4SuccessorOrderHead

    from gptqmodel.models.ports.pp_doclayout_v4.configuration import PPDocLayoutV4Config
    from gptqmodel.models.ports.pp_doclayout_v4.modeling import OrderScores

    settings = {**_release_config(PPDocLayoutV4ForObjectDetection), "num_queries": 5, "gp_dropout_value": 0.5}
    reference = PPDocLayoutV4SuccessorOrderHead(transformers.PPDocLayoutV4Config(**settings)).train()
    local = OrderScores(PPDocLayoutV4Config(**settings)).train()
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.normal_(0, 0.1)
    state = reference.state_dict()
    for index in range(len(local.proj)):
        for name in ("weight", "bias"):
            state[f"proj.{index}.{name}"] = getattr(local.proj[index], name).detach().clone()
            state[f"global_pointer.q_proj.{name}"] = getattr(local.q, name).detach().clone()
            state[f"global_pointer.k_proj.{name}"] = getattr(local.k, name).detach().clone()
    reference.load_state_dict(state, strict=True)
    features = torch.randn(
        1, 5, settings["hidden_size"], generator=torch.Generator().manual_seed(4), dtype=torch.float32
    )
    with torch.no_grad():
        torch.manual_seed(7)
        actual = local(features) - torch.eye(5) * 1e4
        torch.manual_seed(7)
        expected = reference(features)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_page_v3_standalone_stage_outputs(tmp_path, method):
    from gptqmodel.models.definitions.pp_doclayout_v3 import feature_key
    from gptqmodel.models.ports.pp_doclayout_v3.modeling import PPDocLayoutV3Model
    from gptqmodel.models.ports.pp_doclayout_v3.processing import PPDocLayoutV3ImageProcessor, PPDocLayoutV3Processor

    detector = PPDocLayoutV3ForObjectDetection
    config = detector.config_class.from_dict({**_release_config(detector), "num_queries": 12})
    with torch.random.fork_rng():
        torch.manual_seed(12)
        model = PPDocLayoutV3Model(config).eval()
        full = detector(config).eval()
        full.load_state_dict(model.state_dict())
        pixels = torch.randn(2, 3, 96, 128)
    with torch.inference_mode():
        expected = full(pixel_values=pixels)
        actual = model(pixel_values=pixels)
    assert actual.out_masks.shape == (2, 6, 12, 24, 32)
    assert actual.out_order_logits.shape == (2, 6, 12, 12)
    torch.testing.assert_close(actual.out_masks[:, -1], expected.out_masks)
    torch.testing.assert_close(actual.out_order_logits[:, -1], expected.order_logits)
    torch.testing.assert_close(actual.intermediate_logits[:, -1], expected.logits)
    assert feature_key("decoder_global_pointer.dense.weight") == "model.fused_qk.weight"
    source = tmp_path / "features"
    model.save(source, state_dict={k.removeprefix("model."): v for k, v in model.state_dict().items()})
    PPDocLayoutV3Processor(PPDocLayoutV3ImageProcessor()).save(source)
    cpu = PlacementConfig(device="cpu")
    quant = method(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": EagerAttn(),
               "hub": HubConfig(offline=True)}
    working = GPTQModel.load(source, quantization=quant, **options)
    rows = [{"pixel_values": image} for image in pixels.bfloat16().split(1)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    working.save(destination)
    packed = GPTQModel.load(destination, placement=cpu, **options)
    assert sum(isinstance(layer, BaseQuantLinear) for layer in packed.model.modules()) == 6
    with torch.inference_mode():
        torch.testing.assert_close(dict(packed(**rows[0])), dict(working(**rows[0])), atol=0, rtol=0)
