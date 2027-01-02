# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from packaging.version import Version
from PIL import Image, ImageDraw

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.rt_detr_v2 import RTDetrQModel, RTDetrV2FeaturesQModel, RTDetrV2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.rt_detr_v2.checkpoint import base_checkpoint_key, checkpoint_key
from gptqmodel.models.ports.rt_detr_v2.modeling import (
    RTDetrForObjectDetection,
    RTDetrV2ForObjectDetection,
    RTDetrV2Model,
)
from gptqmodel.weight_loader import safe_open


_CONFIGS = Path(__file__).parents[1] / "fixtures" / "ports"
_DETECTORS = (RTDetrForObjectDetection, RTDetrV2ForObjectDetection, RTDetrV2Model)
_TINY = {
    "num_labels": 5,
    "num_queries": 9,
    "num_denoising": 2,
    "d_model": 32,
    "encoder_hidden_dim": 32,
    "encoder_in_channels": [16, 32, 64],
    "encoder_attention_heads": 4,
    "encoder_ffn_dim": 64,
    "hidden_expansion": 0.5,
    "decoder_in_channels": [32, 32, 32],
    "decoder_attention_heads": 4,
    "decoder_layers": 2,
    "decoder_ffn_dim": 64,
    "backbone_config": {
        "model_type": "rt_detr_resnet",
        "embedding_size": 8,
        "hidden_sizes": [8, 16, 32, 64],
        "depths": [1, 1, 1, 1],
        "layer_type": "basic",
        "out_features": ["stage2", "stage3", "stage4"],
        "out_indices": [2, 3, 4],
    },
    "attn_implementation": "eager",
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_BASE_FIELDS = (
    "last_hidden_state", "intermediate_hidden_states", "intermediate_logits", "intermediate_reference_points",
    "encoder_last_hidden_state", "init_reference_points", "enc_topk_logits", "enc_topk_bboxes",
    "enc_outputs_class", "enc_outputs_coord_logits",
)
_FIELDS = ("logits", "pred_boxes", "enc_topk_logits", "enc_topk_bboxes",
           "intermediate_logits", "intermediate_reference_points")


@pytest.mark.parametrize(("detector", "definition", "count", "expected_digest"), [
    (RTDetrV2Model, RTDetrV2FeaturesQModel, 505, "390ca35068f9847a1960e64d2508b534dbcd279328df191e4b8782d77b38c130"),
    (RTDetrForObjectDetection, RTDetrQModel, 526, "00b2626ae1ddd35c90fd79ab9188b300268f5f48739e3e92e88bf6718163f3dd"),
    (RTDetrV2ForObjectDetection, RTDetrV2QModel, 529, "c3f3e1dea4f391e0e64a671039ff6448ad67e1b69fb3e9e747fcd4867565ea11"),
])
def test_published_r18_owner_inventory_and_native_plan(detector, definition, count, expected_digest):
    path = _CONFIGS / detector.config_class.model_type / "r18vd.json"
    config = detector.config_class.from_dict(json.loads(path.read_text()))
    with torch.device("meta"):
        native = detector(config)
    shapes = {key: list(value.shape) for key, value in native.state_dict().items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert len(shapes) == count
    assert digest == expected_digest
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in native.model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in owners)
        assert definition.awq_fold_declarations(None, layer) == []


@pytest.fixture(scope="module", params=_DETECTORS)
def rectangular_reference(tmp_path_factory, request):
    try:
        version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("Transformers is required for the reference detector")
    if Version(version) < Version("5.26.0"):
        pytest.skip("The reference detector requires Transformers 5.26.0")
    destination = tmp_path_factory.mktemp("rt-detr-v2-oracle") / "reference.pt"
    fields = _BASE_FIELDS if request.param is RTDetrV2Model else _FIELDS
    subprocess.run([sys.executable, "-c", """
import json
import sys
import torch
import transformers

config, fields, name = json.load(sys.stdin)
detector = getattr(transformers, name)
torch.manual_seed(20)
model = detector(detector.config_class(**config)).eval()
pixels = torch.rand(2, 3, 64, 96, generator=torch.Generator().manual_seed(41))
with torch.inference_mode():
    output = model(pixel_values=pixels)
state = {name: value for name, value in model.state_dict().items() if name.startswith("model.") or detector is transformers.RTDetrV2Model}
torch.save((state, pixels, {name: output[name] for name in fields}), sys.argv[1])
""", str(destination)], input=json.dumps((_TINY, fields, request.param.__name__)), text=True, check=True)
    return request.param, torch.load(destination, weights_only=True)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_rectangular_detector_and_iterative_boxes_match_reference(attention, rectangular_reference):
    detector, (state, pixels, expected) = rectangular_reference
    native = detector(detector.config_class(**{**_TINY, "attn_implementation": attention})).eval()
    translate = base_checkpoint_key if detector is RTDetrV2Model else checkpoint_key
    source = {translate(key): tensor for key, tensor in state.items()}
    native.load_state_dict(source, strict=True)
    result = native(pixel_values=pixels)
    if detector is RTDetrV2Model:
        assert result.intermediate_logits == ()
        assert result.last_hidden_state.shape == (2, _TINY["num_queries"], _TINY["d_model"])
    else:
        assert result.logits.shape == (2, _TINY["num_queries"], _TINY["num_labels"])
    for field in expected:
        torch.testing.assert_close(result[field], expected[field], atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="divisible by 32"):
        native(pixel_values=pixels[..., :-1])


@pytest.fixture(params=_DETECTORS)
def nested_checkpoint(tmp_path, request):
    detector = request.param
    subfolder = "vision/rt_detr"
    root = tmp_path / subfolder
    root.mkdir(parents=True)
    (root / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "RTDetrImageProcessor", "size": {"height": 64, "width": 96},
        "do_normalize": False, "do_pad": False, "do_rescale": True,
    }), encoding="utf-8")
    with torch.random.fork_rng():
        torch.manual_seed(72)
        native = detector(detector.config_class(**_TINY)).eval()
    state = native.state_dict()
    for name in (
        "model.backbone.model.embedder.embedder.0.convolution.weight",
        "model.encoder.encoder.0.layers.0.self_attn.out_proj.weight",
        "model.decoder.layers.0.encoder_attn.value_proj.weight",
    ):
        state[name] = state.pop(checkpoint_key(name))
    if detector is RTDetrV2ForObjectDetection:
        scale = "model.decoder.layers.0.encoder_attn.n_points_scale"
        state[scale] = state.pop(checkpoint_key(scale))
    native.save(root, state_dict=state)
    return subfolder, native


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_detector_reloads_processor_scores_and_boxes(tmp_path, nested_checkpoint, method):
    subfolder, dense = nested_checkpoint
    options = {"attn": SDPAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    model = GPTQModel.load(tmp_path, quantization=config, hub=HubConfig(subfolder=subfolder, offline=True), **options)
    images = [Image.new("RGB", (67, 39), color) for color in ("gray", "blue", "green")]
    for index, image in enumerate(images):
        ImageDraw.Draw(image).rectangle((index + 4, 4, 23, 15), fill="white")
    rows = [model.processor(image) for image in images]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    model.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as checkpoint:
        packed = {name for name in checkpoint.keys() if name.endswith(".qweight")}
        assert packed == {"model.encoder.layers.0." + projection + ".qweight" for projection in _PROJECTIONS}
        for name in ("model.backbone.stem.0.conv.weight", "model.decoder.layers.0.cross_attn.v.weight"):
            torch.testing.assert_close(checkpoint.get_tensor(name), dense.state_dict()[name].to(torch.bfloat16))
    reloaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert type(reloaded.model) is type(dense)
    assert type(model.processor) is type(reloaded.processor)
    fresh = reloaded.processor(images[0])
    torch.testing.assert_close(fresh.pixel_values, rows[0].pixel_values, atol=0, rtol=0)
    fresh = fresh.to(dtype=torch.bfloat16)
    with torch.inference_mode():
        before, after = model(**fresh), reloaded(**fresh)
    fields = _BASE_FIELDS if type(dense) is RTDetrV2Model else _FIELDS
    for field in fields:
        torch.testing.assert_close(after[field], before[field], atol=0, rtol=0)
