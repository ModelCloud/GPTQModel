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
from gptqmodel.models.definitions.yolos import YolosFeaturesQModel, YolosQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vit.checkpoint import checkpoint_key
from gptqmodel.models.ports.yolos.checkpoint import feature_key
from gptqmodel.models.ports.yolos.configuration import YolosConfig
from gptqmodel.models.ports.yolos.modeling import YolosForObjectDetection, YolosModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/yolos/config.json"
TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def _release_config():
    return json.loads(RELEASE.read_text())


def test_yolos_released_tensor_inventory_and_projection_plan():
    with torch.device("meta"):
        model = YolosForObjectDetection(YolosConfig.from_dict(_release_config()))
    owners = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(owners) == 211
    assert digest == "64b8f3e22d381ed483700a223295b81c93219485a596257be0b9719a3084f567"

    with torch.device("meta"):
        features = YolosModel(YolosConfig.from_dict(_release_config()))
    encoder_owners = {feature_key(k): v for k, v in owners.items() if k.startswith("vit.")}
    assert len(encoder_owners) == 199
    assert {k: list(t.shape) for k, t in features.state_dict().items()} == encoder_owners
    assert YolosFeaturesQModel.module_tree == YolosQModel.module_tree[1:]
    for definition, encoder in ((YolosQModel, model.vit), (YolosFeaturesQModel, features)):
        _assert_projection_plan(definition, encoder.encoder.layers[0])


def _assert_projection_plan(definition, layer):
    plan = ModulePlan.from_tree(definition.module_tree)
    paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    assert all(plan.find(path) is not None for path in paths)
    assert {path for path in paths if plan.find(path).quantize} == TARGETS
    assert plan.find("self_attn.query_position") is None
    wrapper = object.__new__(definition)
    assert wrapper.awq_fold_declarations(layer) == []


_TINY = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 128,
             "image_size": [48, 64], "patch_size": 16, "num_detection_tokens": 6, "num_labels": 4,
             "use_mid_position_embeddings": False}


@torch.inference_mode()
def test_rectangular_detection_and_padded_images():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.yolos.processing import YolosImageProcessor

    config = dict(**_TINY, attn_implementation="eager")
    oracle = reference.YolosForObjectDetection(reference.YolosConfig(**config)).eval()
    model = YolosForObjectDetection(YolosConfig(**config)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in oracle.state_dict().items()}, strict=True)
    images = [torch.arange(3 * h * w).view(3, h, w).byte() for h, w in ((81, 62), (38, 69))]
    size = {"shortest_edge": 64, "longest_edge": 112}
    processor = YolosImageProcessor(size=size)
    expected_processor = reference.YolosImageProcessor(size=size)
    batch = processor(images, return_tensors="pt")
    expected_batch = expected_processor(images, return_tensors="pt")
    torch.testing.assert_close(batch.pixel_values, expected_batch.pixel_values)
    actual, expected = model(**batch), oracle(**expected_batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes)
    features = YolosModel(YolosConfig(**config)).eval()
    features.load_state_dict(model.vit.state_dict(), strict=True)
    states = features(**batch, output_hidden_states=True)
    assert len(states.hidden_states) == 3
    torch.testing.assert_close(states.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(features(**batch, return_dict=False)[0], expected.last_hidden_state)
    options = {"threshold": 0.0, "target_sizes": [(81, 62), (38, 69)]}
    torch.testing.assert_close(processor.post_process_object_detection(actual, **options),
                               expected_processor.post_process_object_detection(expected, **options))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [YolosModel, YolosForObjectDetection])
def test_yolos_nested_assets_and_encoder_quantization(tmp_path, method, architecture):
    pytest.importorskip("torchvision")
    from PIL import Image

    from gptqmodel.models.ports.yolos.processing import YolosImageProcessor, YolosProcessor

    source = tmp_path / "variants/tiny"
    with torch.random.fork_rng():
        torch.manual_seed(12)
        native = YolosForObjectDetection(YolosConfig(**_TINY)).eval()
    released_aliases = {
        "vit.embeddings.detection_tokens": "vit.embedder.detection_tokens",
        "vit.encoder.layer.0.attention.attention.query.weight": "vit.encoder.layers.0.self_attn.q.weight",
        "vit.encoder.layer.0.output.dense.bias": "vit.encoder.layers.0.mlp.down.bias",
    }
    state = native.state_dict()
    for released, owner in released_aliases.items():
        assert checkpoint_key(released) == owner
        assert feature_key(released) == feature_key(released.removeprefix("vit.")) == owner.removeprefix("vit.")
        state[released] = state.pop(owner)
    native.save(source, state_dict=state)
    config_path = source / "config.json"
    if architecture is YolosModel:
        config = json.loads(config_path.read_text())
        config["architectures"] = ["YolosModel"]
        config_path.write_text(json.dumps(config))
    YolosProcessor(YolosImageProcessor(size={"height": 64, "width": 80})).save(source)
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": EagerAttn()}
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/tiny", offline=True), **options)
    assert isinstance(working.model, architecture)
    assert working.tokenizer is None
    generator = torch.Generator().manual_seed(55)
    images = [Image.fromarray(torch.randint(0, 256, (64, 80, 3), dtype=torch.uint8, generator=generator).numpy())
              for _ in range(6)]
    rows = [working.processor(image) for image in images]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    working.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert isinstance(packed.model, architecture)
    prefix = "" if architecture is YolosModel else "vit."
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == {
        f"{prefix}encoder.layers.{index}.{name}" for index in range(2) for name in TARGETS
    }
    assert packed.tokenizer is None
    assert packed.processor.image_processor.size == {"height": 64, "width": 80}
    encoder = packed.model if architecture is YolosModel else packed.model.vit
    torch.testing.assert_close(encoder.embedder.detection_tokens,
                               native.vit.embedder.detection_tokens.bfloat16(), rtol=0, atol=0)
    encoded = packed.processor(images[0]).to(torch.bfloat16)
    with torch.inference_mode():
        before, after = working(**encoded), packed(**encoded)
    assert after.last_hidden_state.shape == (1, 1 + 4 * 5 + 6, 64)
    assert torch.isfinite(after.last_hidden_state).all()
    torch.testing.assert_close(before.last_hidden_state, after.last_hidden_state, atol=0, rtol=0)
    if architecture is YolosModel:
        assert list(after.keys()) == ["last_hidden_state"]
        assert set(dict(encoder.named_children())) == {"embedder", "encoder", "final_layernorm"}
        return
    assert torch.isfinite(after.logits).all()
    torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
    torch.testing.assert_close(before.pred_boxes, after.pred_boxes, atol=0, rtol=0)
