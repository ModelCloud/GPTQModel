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
)
from gptqmodel.models.definitions.owlv2 import Owlv2QModel
from gptqmodel.models.definitions.owlvit import OwlViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.owlv2.checkpoint import checkpoint_key as owlv2_key
from gptqmodel.models.ports.owlv2.configuration import Owlv2Config
from gptqmodel.models.ports.owlv2.modeling import Owlv2ForObjectDetection
from gptqmodel.models.ports.owlvit.checkpoint import checkpoint_key
from gptqmodel.models.ports.owlvit.modeling import OwlViTForObjectDetection
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


_RELEASED = {
    "owlvit.vision_model.pre_layernorm.weight": "owlvit.vision_model.pre_layrnorm.weight",
    "owlvit.vision_model.encoder.layers.0.self_attn.q_proj.weight": "owlvit.vision_model.encoder.layers.0.self_attn.q.weight",
    "owlvit.text_model.encoder.layers.0.mlp.fc2.bias": "owlvit.text_model.encoder.layers.0.mlp.down.bias",
    "box_head.dense1.weight": "box_head.layers.1.weight",
}


_V2_RELEASED = {key.replace("owlvit.", "owlv2."): owner for key, owner in _RELEASED.items()}
_V2_RELEASED["objectness_head.dense2.weight"] = "objectness_head.layers.2.weight"


@pytest.mark.parametrize("model_cls, wrapper_cls, translate, aliases, count, digest", [
    (OwlViTForObjectDetection, OwlViTQModel, checkpoint_key, _RELEASED, 412,
     "92d7be77253f582f226d5195e2360ee8ffe6ecd922de9c92a502bd0fc9260b43"),
    (Owlv2ForObjectDetection, Owlv2QModel, owlv2_key, _V2_RELEASED, 418,
     "dd8915b8de3210729ac3001a8956c106de89bd3129823ec5fce0074953a8c8ee"),
])
def test_owlvit_checkpoint_and_visual_encoder_plan(model_cls, wrapper_cls, translate, aliases, count, digest):
    source = Path(__file__).resolve().parents[1] / "fixtures/ports" / model_cls.config_class.model_type
    with torch.device("meta"):
        model = model_cls(model_cls.config_class.load(source))
    # Release shapes after boundary translation. OWL-ViT also drops two derived position buffers.
    owners = {name: list(t.shape) for name, t in model.state_dict().items()}
    assert len(owners) == count
    assert digest == hashlib.sha256(json.dumps(owners, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert all(translate(k) == k for k in owners)
    assert all(translate(k) == v for k, v in aliases.items())
    released, owner = next(iter(aliases.items()))
    with pytest.raises(ValueError, match="Multiple OWL"):
        model._normalize_checkpoint_state_dict({released: 0, owner: 1})
    plan = ModulePlan.from_tree(wrapper_cls.module_tree)
    wrapper = object.__new__(wrapper_cls)
    assert plan.find("self_attn.query_hint") is None
    for layer in model.owlvit.vision_model.encoder.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert all(plan.find(path) is not None for path in paths)
        assert {path for path in paths if plan.find(path).quantize} == TARGETS
        assert wrapper.awq_fold_declarations(layer) == []


@pytest.mark.parametrize("detector", [OwlViTForObjectDetection, Owlv2ForObjectDetection])
@torch.inference_mode()
def test_owlvit_detector_matches_reference(detector):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    config = dict(**TINY, attn_implementation="eager")
    size = {"height": 64, "width": 64}
    if detector is Owlv2ForObjectDetection:
        config["text_config"] = dict(TINY["text_config"], bos_token_id=62, eos_token_id=63, pad_token_id=0)
        processor = Owlv2ImageProcessor(size=size)
        expected_processor = reference.Owlv2ImageProcessor(size=size)
        reference_model = reference.Owlv2ForObjectDetection
    else:
        processor = OwlViTImageProcessor(size=size)
        expected_processor = reference.OwlViTImageProcessor(size=size)
        reference_model = reference.OwlViTForObjectDetection
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        oracle = reference_model(reference_model.config_class(**config)).eval()
        model = detector(detector.config_class(**config)).eval()
        replacement = torch.nn.Embedding(64, 32)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    model.load_state_dict(model._normalize_checkpoint_state_dict(oracle.state_dict()), strict=True)
    sizes = [(129, 84), (35, 46)]
    images = [torch.arange(3 * h * w).view(3, h, w).byte() for h, w in sizes]
    batch = processor(images, return_tensors="pt")
    expected_batch = expected_processor(images, return_tensors="pt")
    torch.testing.assert_close(batch.pixel_values, expected_batch.pixel_values)
    ids = torch.tensor([[62, 3, 63, 0], [62, 3, 4, 63], [62, 12, 63, 0], [0, 0, 0, 0]])
    actual = model(input_ids=ids, attention_mask=ids.ne(0).long(), **batch)
    expected = oracle(input_ids=ids, attention_mask=ids.ne(0).long(), **expected_batch)
    for key in ("logits", "pred_boxes", "text_embeds", "image_embeds", "class_embeds"):
        torch.testing.assert_close(actual[key], expected[key])
    if detector is Owlv2ForObjectDetection:
        torch.testing.assert_close(actual.objectness_logits, expected.objectness_logits)
        pixels = batch.pixel_values
        actual_pair = model.image_guided_detection(pixel_values=pixels, query_pixel_values=pixels.flip(0))
        expected_pair = oracle.image_guided_detection(pixel_values=pixels, query_pixel_values=pixels.flip(0))
        for key in ("logits", "target_pred_boxes", "query_pred_boxes", "class_embeds"):
            torch.testing.assert_close(actual_pair[key], expected_pair[key])
        torch.testing.assert_close(
            # Compare postprocessors on identical inputs because NMS is discontinuous.
            processor.post_process_image_guided_detection(actual_pair, target_sizes=sizes),
            expected_processor.post_process_image_guided_detection(actual_pair, target_sizes=torch.tensor(sizes)),
        )
    options = {"threshold": 0.0, "target_sizes": sizes}
    torch.testing.assert_close(processor.post_process_object_detection(actual, **options),
                               expected_processor.post_process_object_detection(expected, **options))
    with pytest.raises(ValueError, match="queries per image"):
        model(input_ids=ids[:3], **batch)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model, aliases", [(OwlViTForObjectDetection, _RELEASED), (Owlv2ForObjectDetection, _V2_RELEASED)])
def test_owlvit_packed_reload(tmp_path, method, model, aliases):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    processor = Owlv2ImageProcessor if model is Owlv2ForObjectDetection else OwlViTImageProcessor
    source = tmp_path / "nested"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        native = model(model.config_class(**TINY)).eval()
    state = native.state_dict()
    for released, owner in aliases.items():
        state[released] = state.pop(owner)
    native.save(source, state_dict=state)
    processor(size={"height": 64, "width": 64}).save(source)
    write_clip_tokenizer(source)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="nested", offline=True), **options)
    generator = torch.Generator().manual_seed(19)
    images = torch.randint(0, 256, (4, 3, 73, 82), dtype=torch.uint8, generator=generator)
    rows = [loaded.processor(images=image) for image in images]
    inputs = loaded.processor(images=images[:2], text=[["a", "b"], ["b", "a"]])
    assert inputs.input_ids[:, :4].tolist() == [[62, index, 63, 0] for index in (1, 2, 2, 1)]
    with pytest.raises(ValueError, match="equal nonempty"):
        loaded.processor(images=images[:2], text=[["a", "b"], "ab"])
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert {path for path, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"owlvit.vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    torch.testing.assert_close(packed.model.box_head.layers[1].weight, native.box_head.layers[1].weight.bfloat16(),
                               atol=0, rtol=0)
    restored = packed.processor(images=images[:2], text=[["a", "b"], ["b", "a"]])
    torch.testing.assert_close(dict(inputs), dict(restored), atol=0, rtol=0)
    with torch.inference_mode():
        before, after = loaded(**inputs.to(torch.bfloat16)), packed(**restored.to(torch.bfloat16))
    assert after.logits.shape == (2, 64, 2) and after.logits.isfinite().all()
    labels = [["a", "b"], ["b", "a"]]
    detections = packed.processor.post_process_grounded_object_detection(after, threshold=0.0, text_labels=labels)
    for result, queries in zip(detections, labels, strict=True):
        assert result["text_labels"] == [queries[i] for i in result["labels"].tolist()]
    torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
    torch.testing.assert_close(before.pred_boxes, after.pred_boxes, atol=0, rtol=0)
    guided = packed.processor(images=images[:2], query_images=images[:2].flip(0)).to(torch.bfloat16)
    with torch.inference_mode():
        live = loaded.model.image_guided_detection(**guided)
        saved = packed.model.image_guided_detection(**guided)
    assert saved.logits.shape == (2, 64, 1) and saved.logits.isfinite().all()
    torch.testing.assert_close(saved.logits, live.logits, atol=0, rtol=0)
    torch.testing.assert_close(saved.target_pred_boxes, after.pred_boxes, atol=0, rtol=0)
    torch.testing.assert_close(saved.query_pred_boxes, after.pred_boxes.flip(0), atol=0, rtol=0)
    with pytest.raises(ValueError, match="one query"):
        packed.model.image_guided_detection(guided.pixel_values, guided.query_pixel_values[:1])
    decode = packed.processor.post_process_image_guided_detection
    torch.testing.assert_close(decode(live), decode(saved), atol=0, rtol=0)
    if model is Owlv2ForObjectDetection:
        assert after.objectness_logits.shape == (2, 64)
        torch.testing.assert_close(before.objectness_logits, after.objectness_logits, atol=0, rtol=0)
        torch.testing.assert_close(packed.model.objectness_head.layers[2].weight,
                                   native.objectness_head.layers[2].weight.bfloat16(), atol=0, rtol=0)


def test_owlv2_objectness_gradient_boundary():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9)
        model = Owlv2ForObjectDetection(Owlv2Config(**TINY)).eval()
        output = model(input_ids=torch.tensor([[62, 3, 63]]), pixel_values=torch.randn(1, 3, 64, 64))
    output.objectness_logits.sum().backward()
    assert model.objectness_head.layers[-1].bias.grad.item() == 64
    assert model.layer_norm.weight.grad is None


def test_owlv2_square_padding_and_query_scores():
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
    from gptqmodel.models.ports.owlvit.modeling import OwlViTObjectDetectionOutput

    processor = Owlv2ImageProcessor(size={"height": 4, "width": 4})
    image = torch.full((3, 2, 4), 255, dtype=torch.uint8)
    pixels = processor([image, image.transpose(-1, -2)], do_normalize=False, return_tensors="pt").pixel_values
    expected = torch.zeros(3, 4, 4)
    expected[:, :2] = 1
    torch.testing.assert_close(pixels, torch.stack([expected, expected.transpose(-1, -2)]))
    with pytest.raises(ValueError, match="square padding"):
        processor(image, do_pad=False)

    # The independent objectness logit does not suppress a matching text query.
    output = OwlViTObjectDetectionOutput(
        logits=torch.tensor([[[-2., 2.]], [[2., -2.]]]),
        objectness_logits=torch.full((2, 1), -100.),
        pred_boxes=torch.tensor([[[0.5, 0.25, 1., 0.5]], [[0.25, 0.5, 0.5, 1.]]]),
    )
    results = processor.post_process_object_detection(output, threshold=0.5, target_sizes=[(2, 4), (4, 2)])
    assert [row["labels"].item() for row in results] == [1, 0]
    torch.testing.assert_close(results[0]["boxes"], torch.tensor([[0., 0., 4., 2.]]))
    torch.testing.assert_close(results[1]["boxes"], torch.tensor([[0., 0., 2., 4.]]))


@pytest.mark.parametrize("square", [False, True])
def test_image_query_suppression_and_display_scores(square):
    from types import SimpleNamespace

    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    processor = Owlv2ImageProcessor() if square else OwlViTImageProcessor()
    outputs = SimpleNamespace(
        logits=torch.logit(torch.tensor([[[0.5], [0.8], [0.7], [0.01], [0.2]]])),
        target_pred_boxes=torch.tensor([[
            [0.5, 0.5, 0.3, 0.3], [0.8, 0.8, 0.2, 0.2], [0.8, 0.8, 0.2, 0.2],
            [0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.1, 0.1],
        ]]),
    )
    decode = processor.post_process_image_guided_detection
    result, = decode(outputs, threshold=0.5, target_sizes=[(50, 100)])
    assert result["labels"] is None
    torch.testing.assert_close(result["scores"], torch.tensor([7 / 12, 1.0]))
    expected = torch.tensor([[35., 35., 65., 65.], [70., 70., 90., 90.]])
    if not square:
        expected[:, 1::2] /= 2
    torch.testing.assert_close(result["boxes"], expected)
    assert decode(outputs, nms_threshold=1)[0]["scores"].numel() == 4
    assert decode(outputs, threshold=0.9)[0]["boxes"].shape == (0, 4)


def _verify_owl_calibration_interpolation(checkpoint_dir, dense_tower, tower_getter):
    recipe = GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None,
                        offload=OffloadConfig(enabled=False))
    load_kw = {"quantization": recipe, "backend": BACKEND.TORCH, "hub": HubConfig(offline=True),
               "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}

    def dense_first_block(pixels, interpolate):
        expected = []
        handle = dense_tower.encoder.layers[0].register_forward_pre_hook(
            lambda _m, args: expected.append(args[0].detach().clone()))
        try:
            with torch.inference_mode():
                dense_tower(pixels.bfloat16(), interpolate_pos_encoding=interpolate)
        finally:
            handle.remove()
        return expected[0]

    def run_quantize(rows):
        loaded = GPTQModel.load(checkpoint_dir, **load_kw)
        captured = []
        handle = tower_getter(loaded.model).encoder.layers[0].register_forward_pre_hook(
            lambda _m, args: captured.append(args[0].detach().clone()))
        try:
            loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
        finally:
            handle.remove()
        return loaded, captured

    rect = torch.randn(2, 3, 72, 80, generator=torch.Generator().manual_seed(41))
    native_px = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(42))
    expected_rect, expected_native = dense_first_block(rect, True), dense_first_block(native_px, False)
    flags = torch.tensor([True, True])
    row = {"pixel_values": rect, "interpolate_pos_encoding": flags}
    loaded, captured = run_quantize([{"pixel_values": native_px}, row])
    assert len(captured) >= 2 and captured[0].shape[0] == 2 and captured[1].shape[0] == 2
    assert set(row) == {"pixel_values", "interpolate_pos_encoding"} and row["interpolate_pos_encoding"] is flags
    torch.testing.assert_close(captured[0], expected_native)
    torch.testing.assert_close(captured[1], expected_rect)
    assert any(isinstance(layer, BaseQuantLinear) for layer in loaded.model.modules())

    _, false_captured = run_quantize([{"pixel_values": native_px, "interpolate_pos_encoding": torch.tensor([False, False])}])
    torch.testing.assert_close(false_captured[0], expected_native)

    for bad_px, bad_flags, match in (
        (rect, torch.tensor([False, False]), "configured size"),
        (native_px, torch.tensor([True, False]), "interpolate_pos_encoding"),
        (native_px, torch.tensor([False, True]), "interpolate_pos_encoding"),
    ):
        loaded = GPTQModel.load(checkpoint_dir, **load_kw)
        captured = []
        handle = tower_getter(loaded.model).encoder.layers[0].register_forward_pre_hook(
            lambda _m, args: captured.append(args[0].detach().clone()))
        try:
            with pytest.raises(ValueError, match=match):
                loaded.quantize(CalibrationConfig(
                    dataset=[{"pixel_values": bad_px, "interpolate_pos_encoding": bad_flags}],
                    batch_size=1, min_length=1), backend=BACKEND.TORCH)
        finally:
            handle.remove()
        assert not captured


@pytest.mark.parametrize("variant", ["owlvit", "owlv2"])
def test_owlvit_detector_calibration_interpolates_larger_images(tmp_path, variant):
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    cls = OwlViTForObjectDetection if variant == "owlvit" else Owlv2ForObjectDetection
    native = cls(cls.config_class(**TINY)).eval()
    write_clip_tokenizer(tmp_path)
    native.save(tmp_path)
    OwlViTImageProcessor(size={"height": 64, "width": 64}).save(tmp_path)
    _verify_owl_calibration_interpolation(
        tmp_path, native.owlvit.vision_model.bfloat16(), lambda m: m.owlvit.vision_model,
    )


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("detector_cls", [OwlViTForObjectDetection, Owlv2ForObjectDetection])
def test_owl_standalone_vision(tmp_path, method, detector_cls):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlv2.modeling import Owlv2VisionModel
    from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
    from gptqmodel.models.ports.owlvit.modeling import OwlViTVisionModel
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    v2 = detector_cls is Owlv2ForObjectDetection
    vision_cls = Owlv2VisionModel if v2 else OwlViTVisionModel
    processor = Owlv2ImageProcessor if v2 else OwlViTImageProcessor
    source = tmp_path / "vision"
    detector = detector_cls(detector_cls.config_class(**TINY)).eval()
    state = detector.state_dict()
    for released, owner in (_V2_RELEASED if v2 else _RELEASED).items():
        state[released] = state.pop(owner)
    if v2:
        state = {key.replace("owlvit.", "owlv2."): value for key, value in state.items()}
    detector.save(source, state_dict=state)
    config = {**TINY["vision_config"], "model_type": vision_cls.config_class.model_type,
              "architectures": [vision_cls.__name__]}
    (source / "config.json").write_text(json.dumps(config))
    processor(size={"height": 64, "width": 64}).save(source)
    cpu = PlacementConfig(device="cpu")
    options = {"hub": HubConfig(offline=True), "attn": EagerAttn(), "backend": BACKEND.TORCH}
    dense = GPTQModel.load(source, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **options)
    assert type(dense.model) is vision_cls
    assert dense.tokenizer is None
    images = torch.randint(256, (4, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(17))
    pixels = dense.processor(images=images).pixel_values
    with torch.inference_mode():
        reference = detector.owlvit.vision_model(pixels)
        result = dense(pixel_values=pixels)
        for key in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(result[key], reference[key])

    options["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    quant = method(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    loaded = GPTQModel.load(source, quantization=quant, **options)
    rows = [loaded.processor(images=image) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=cpu, **options)
    assert {path for path, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        before = loaded(pixel_values=pixels.bfloat16())
        after = packed(pixel_values=pixels.bfloat16())
        for key in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)


@pytest.mark.parametrize("variant", ["owlvit", "owlv2"])
def test_owlvit_vision_interpolates_calibration_batch(tmp_path, variant):
    from gptqmodel.models.ports.owlv2.modeling import Owlv2VisionModel
    from gptqmodel.models.ports.owlvit.modeling import OwlViTVisionModel
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    cls = OwlViTVisionModel if variant == "owlvit" else Owlv2VisionModel
    native = cls(cls.config_class(**TINY["vision_config"])).eval()
    native.save(tmp_path)
    OwlViTImageProcessor(size={"height": 64, "width": 64}).save(tmp_path)
    _verify_owl_calibration_interpolation(
        tmp_path, native.vision_model.bfloat16(), lambda m: m.vision_model,
    )


@torch.inference_mode()
def test_shared_vision_interpolation_across_paired_and_standalone_ports():
    import numpy as np

    import gptqmodel.models.definitions.blip as blip_def
    import gptqmodel.models.definitions.siglip as sig_def
    import gptqmodel.models.ports.blip.modeling as blip_mod
    import gptqmodel.models.ports.native.siglip.modeling_siglip as sig_mod
    from gptqmodel.models.definitions.altclip import AltCLIPQModel, AltCLIPVisionQModel
    from gptqmodel.models.definitions.owlvit import OwlViTDualQModel
    from gptqmodel.models.definitions.vit import resolve_vision_interpolation, with_vision_interpolation
    from gptqmodel.models.definitions.xclip import XCLIPQModel, XCLIPVisionQModel
    from gptqmodel.models.ports.altclip.configuration import AltCLIPConfig, AltCLIPVisionConfig
    from gptqmodel.models.ports.altclip.modeling import AltCLIPModel, AltCLIPVisionModel
    from gptqmodel.models.ports.blip.configuration import BlipConfig, BlipVisionConfig
    from gptqmodel.models.ports.native.siglip.configuration_siglip import SiglipConfig, SiglipVisionConfig
    from gptqmodel.models.ports.owlvit.modeling import OwlViTModel
    from gptqmodel.models.ports.xclip.modeling import XCLIPConfig, XCLIPModel, XCLIPVisionConfig, XCLIPVisionModel

    assert resolve_vision_interpolation({}) is None and resolve_vision_interpolation({"interpolate_pos_encoding": None}) is None
    for val, expected in ((True, True), (np.bool_(False), False), (torch.tensor(True), True),
                          (torch.tensor([[True, True]]), True), (torch.tensor([[False], [False]]), False),
                          (np.array([[True, True]]), True), ([False, False], False)):
        assert resolve_vision_interpolation({"interpolate_pos_encoding": val}) is expected
    source = {"pixel_values": 1, "interpolate_pos_encoding": None}
    assert with_vision_interpolation(source) == {"pixel_values": 1} and "interpolate_pos_encoding" in source
    for bad in (torch.tensor([], dtype=torch.bool), torch.tensor([1, 1]), torch.ones((2, 2), dtype=torch.bool),
                torch.tensor([[True, False], [False, True]]), torch.ones((1, 1, 2), dtype=torch.bool),
                np.array([], dtype=bool), np.ones((2, 2), dtype=bool), [], [[True], [True]], [1], "true"):
        with pytest.raises(ValueError, match="interpolate_pos_encoding"):
            resolve_vision_interpolation({"interpolate_pos_encoding": bad})

    v_tiny, t_tiny = dict(TINY["vision_config"], attn_implementation="eager"), dict(TINY["text_config"], attn_implementation="eager")
    sig_cfg = SiglipConfig(attn_implementation="eager", vision_config=v_tiny, text_config=t_tiny)
    alt_cfg = AltCLIPConfig(attn_implementation="eager", vision_config=v_tiny, projection_dim=32,
                            text_config={"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
                                         "intermediate_size": 64, "vocab_size": 16, "project_dim": 32})
    blip_v = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
              "image_size": 64, "patch_size": 16}
    blip_cfg = BlipConfig(attn_implementation="eager", vision_config=blip_v,
                          text_config={"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
                                       "encoder_hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4})
    x_v = dict(v_tiny, num_frames=2, mit_num_attention_heads=4, mit_num_hidden_layers=1, mit_intermediate_size=64)
    x_cfg = XCLIPConfig(attn_implementation="eager", vision_config=x_v, text_config=t_tiny, projection_dim=32,
                        prompt_layers=1, prompt_alpha=0.1, prompt_num_attention_heads=4, prompt_hidden_act="quick_gelu")
    rect_img, native_img = torch.randn(2, 3, 72, 80), torch.randn(2, 3, 64, 64)
    rect_vid, native_vid = torch.randn(2, 2, 3, 72, 80), torch.randn(2, 2, 3, 64, 64)
    cases = (
        (sig_def.SiglipQModel, sig_mod.SiglipModel(sig_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (sig_def.SiglipClassificationQModel, sig_mod.SiglipForImageClassification(sig_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (sig_def.SiglipVisionQModel, sig_mod.SiglipVisionModel(SiglipVisionConfig(**v_tiny)).eval(), lambda m: m, rect_img, native_img, {}),
        (OwlViTDualQModel, OwlViTModel(OwlViTModel.config_class(**TINY)).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (AltCLIPQModel, AltCLIPModel(alt_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (AltCLIPVisionQModel, AltCLIPVisionModel(AltCLIPVisionConfig(**v_tiny)).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (blip_def.BlipQModel, blip_mod.BlipForConditionalGeneration(blip_cfg).eval(), lambda m: m.vision_model, rect_img, native_img,
         {"input_ids": torch.tensor([[5, 7, 3], [5, 8, 3]])}),
        (blip_def.BlipRetrievalQModel, blip_mod.BlipForImageTextRetrieval(blip_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (blip_def.BlipFeaturesQModel, blip_mod.BlipModel(blip_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (blip_def.BlipVQAQModel, blip_mod.BlipForQuestionAnswering(blip_cfg).eval(), lambda m: m.vision_model, rect_img, native_img, {}),
        (blip_def.BlipVisionQModel, blip_mod.BlipVisionModel(BlipVisionConfig(**blip_v, attn_implementation="eager")).eval(), lambda m: m, rect_img, native_img, {}),
        (XCLIPQModel, XCLIPModel(x_cfg).eval(), lambda m: m.vision_model, rect_vid, native_vid, {}),
        (XCLIPVisionQModel, XCLIPVisionModel(XCLIPVisionConfig(**x_v)).eval(), lambda m: m, rect_vid, native_vid, {}),
    )
    for wrapper_cls, model, get_tower, pixels, native_pixels, extra in cases:
        wrapper = object.__new__(wrapper_cls)
        torch.nn.Module.__init__(wrapper)
        wrapper.model = model
        tower = get_tower(model)
        captured, expected = [], []
        h_ref = tower.encoder.layers[0].register_forward_pre_hook(lambda _m, a: expected.append(a[0].detach().clone()))
        try:
            tower(pixels.flatten(0, 1) if pixels.ndim == 5 and tower is not model else pixels, interpolate_pos_encoding=True)
            tower(native_pixels.flatten(0, 1) if native_pixels.ndim == 5 and tower is not model else native_pixels)
        finally:
            h_ref.remove()
        h_cap = tower.encoder.layers[0].register_forward_pre_hook(lambda _m, a: captured.append(a[0].detach().clone()))
        try:
            batch = {"pixel_values": pixels, "interpolate_pos_encoding": torch.tensor([True, True]), **extra}
            wrapper.run_input_capture(batch, False, torch.device("cpu"))
            wrapper.run_input_capture({"pixel_values": native_pixels, **extra}, False, torch.device("cpu"))
            false_batch = {"pixel_values": native_pixels, "interpolate_pos_encoding": torch.tensor([False, False]), **extra}
            wrapper.run_input_capture(false_batch, False, torch.device("cpu"))
            torch.testing.assert_close(captured[0], expected[0])
            for out in captured[1:3]:
                torch.testing.assert_close(out, expected[1])
            assert torch.equal(batch["interpolate_pos_encoding"], torch.tensor([True, True]))
            captured.clear()
            for mixed in (torch.tensor([True, False]), torch.tensor([False, True])):
                with pytest.raises(ValueError, match="interpolate_pos_encoding"):
                    wrapper.run_input_capture(
                        {"pixel_values": native_pixels, "interpolate_pos_encoding": mixed, **extra},
                        False, torch.device("cpu"))
            assert not captured
        finally:
            h_cap.remove()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("detector_cls", [OwlViTForObjectDetection, Owlv2ForObjectDetection])
def test_owl_text_encoder_padded_queries(tmp_path, method, detector_cls):
    from gptqmodel.models.ports.owlv2.modeling import Owlv2TextModel
    from gptqmodel.models.ports.owlvit.modeling import OwlViTTextModel
    from gptqmodel.utils.loading import load_tokenizer

    source = tmp_path / "text"
    text = {**TINY["text_config"], "hidden_size": 64, "intermediate_size": 128}
    v2 = detector_cls is Owlv2ForObjectDetection
    text_cls = Owlv2TextModel if v2 else OwlViTTextModel
    detector = detector_cls(detector_cls.config_class(
        **{**TINY, "text_config": text, "projection_dim": 64}
    )).eval()
    state = detector.state_dict()
    for released, owner in (_V2_RELEASED if v2 else _RELEASED).items():
        state[released] = state.pop(owner)
    if v2:
        state = {key.replace("owlvit.", "owlv2."): value for key, value in state.items()}
    detector.save(source, state_dict=state)
    config = {**text, "model_type": text_cls.config_class.model_type, "architectures": [text_cls.__name__]}
    (source / "config.json").write_text(json.dumps(config))
    options = {"hub": HubConfig(offline=True), "attn": EagerAttn(), "backend": BACKEND.TORCH}
    cpu = PlacementConfig(device="cpu")
    dense = GPTQModel.load(source, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **options)
    assert type(dense.model) is text_cls
    assert dense.tokenizer is None
    write_clip_tokenizer(source)
    tokenizer = load_tokenizer(source, model_config=dense.model.config, return_tokenicer=True)
    batch = tokenizer(["a", "a b"], padding=True, return_tensors="pt")
    assert batch.input_ids.tolist() == [[62, 1, 63, 0], [62, 1, 2, 63]]
    with torch.inference_mode():
        expected = detector.owlvit.text_model(**batch)
        actual = dense(**batch)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, actual.last_hidden_state[[0, 1], [2, 3]])

    quant = method(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    options["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    loaded = GPTQModel.load(source, quantization=quant, **options)
    rows = [{key: value[i:i + 1] for key, value in batch.items()} for i in range(2)]
    if v2 and method is AWQConfig:
        # Exceed the eight-token budget so some batches have no sampled rows.
        rows *= 8
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=cpu, **options)
    assert {path for path, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"text_model.encoder.layers.0.{path}" for path in TARGETS
    }
    with torch.inference_mode():
        before, after = loaded(**batch), packed(**batch)
        for key in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
