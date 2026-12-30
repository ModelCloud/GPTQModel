# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.owlvit import OwlViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.owlvit.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.owlvit.configuration import OwlViTConfig
from gptqmodel.models.ports.owlvit.modeling import OwlViTForObjectDetection
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


_RELEASED = {
    "owlvit.vision_model.pre_layernorm.weight": "owlvit.vision_model.pre_layrnorm.weight",
    "owlvit.vision_model.encoder.layers.0.self_attn.q_proj.weight": "owlvit.vision_model.encoder.layers.0.self_attn.q.weight",
    "owlvit.text_model.encoder.layers.0.mlp.fc2.bias": "owlvit.text_model.encoder.layers.0.mlp.down.bias",
    "box_head.dense1.weight": "box_head.layers.1.weight",
}


def test_owlvit_checkpoint_and_visual_encoder_plan():
    source = Path(__file__).resolve().parents[1] / "fixtures/ports/owlvit"
    with torch.device("meta"):
        model = OwlViTForObjectDetection(OwlViTConfig.load(source))
    # Released safetensors shapes after boundary translation and removal of two derived position buffers.
    owners = {name: list(t.shape) for name, t in model.state_dict().items()}
    assert len(owners) == 412
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "92d7be77253f582f226d5195e2360ee8ffe6ecd922de9c92a502bd0fc9260b43"
    assert all(checkpoint_key(k) == k for k in owners)
    assert all(checkpoint_key(k) == v for k, v in _RELEASED.items())
    with pytest.raises(ValueError, match="Multiple OWL"):
        normalize_checkpoint_state({"box_head.dense1.weight": 0, "box_head.layers.1.weight": 1})
    plan = ModulePlan.from_tree(OwlViTQModel.module_tree)
    wrapper = object.__new__(OwlViTQModel)
    for layer in model.owlvit.vision_model.encoder.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert all(plan.find(path) is not None for path in paths)
        assert {path for path in paths if plan.find(path).quantize} == TARGETS
        assert wrapper.awq_fold_declarations(layer) == []


@torch.inference_mode()
def test_owlvit_detector_matches_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    config = dict(**TINY, attn_implementation="eager")
    oracle = reference.OwlViTForObjectDetection(reference.OwlViTConfig(**config)).eval()
    model = OwlViTForObjectDetection(OwlViTConfig(**config)).eval()
    replacement = torch.nn.Embedding(64, 32)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    model.load_state_dict(normalize_checkpoint_state(oracle.state_dict()), strict=True)
    images = [torch.arange(3 * h * w).view(3, h, w).byte() for h, w in ((81, 62), (38, 69))]
    size = {"height": 64, "width": 64}
    processor = OwlViTImageProcessor(size=size)
    expected_processor = reference.OwlViTImageProcessor(size=size)
    batch = processor(images, return_tensors="pt")
    expected_batch = expected_processor(images, return_tensors="pt")
    torch.testing.assert_close(batch.pixel_values, expected_batch.pixel_values)
    ids = torch.tensor([[62, 3, 63, 0], [62, 3, 4, 63], [62, 12, 63, 0], [0, 0, 0, 0]])
    actual = model(input_ids=ids, attention_mask=ids.ne(0).long(), **batch)
    expected = oracle(input_ids=ids, attention_mask=ids.ne(0).long(), **expected_batch)
    for key in ("logits", "pred_boxes", "text_embeds", "image_embeds", "class_embeds"):
        torch.testing.assert_close(actual[key], expected[key])
    options = {"threshold": 0.0, "target_sizes": [(81, 62), (38, 69)]}
    torch.testing.assert_close(processor.post_process_object_detection(actual, **options),
                               expected_processor.post_process_object_detection(expected, **options))
    with pytest.raises(ValueError, match="queries per image"):
        model(input_ids=ids[:3], **batch)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_owlvit_packed_reload(tmp_path, method):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor

    source = tmp_path / "nested"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        native = OwlViTForObjectDetection(OwlViTConfig(**TINY)).eval()
    state = native.state_dict()
    for released, owner in _RELEASED.items():
        state[released] = state.pop(owner)
    native.save(source, state_dict=state)
    OwlViTImageProcessor(size={"height": 64, "width": 64}).save(source)
    write_clip_tokenizer(source)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH}
    quant = method(bits=4, group_size=32, device="cpu", fallback=None, offload_to_disk=method is GPTQConfig)
    loaded = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="nested", offline=True), **options)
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
    packed = GPTQModel.load(dst, device="cpu", hub=HubConfig(offline=True), **options)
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
