# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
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
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.depth_anything import DepthAnythingQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.depth_anything.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.depth_anything.configuration import DepthAnythingConfig
from gptqmodel.models.ports.depth_anything.modeling import DepthAnythingForDepthEstimation
from gptqmodel.models.ports.native.auto import NativeForDepthEstimation, NativeProcessor


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/depth_anything"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {
    "backbone_config": {
        "model_type": "dinov2", "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4,
        "out_indices": [1, 2, 3, 4], "reshape_hidden_states": False, "image_size": 28, "mlp_ratio": 2,
    },
    "reassemble_hidden_size": 32,
    "neck_hidden_sizes": [8, 8, 12, 16],
    "fusion_hidden_size": 12,
    "head_hidden_size": 8,
}


def test_released_inventory_and_dinov2_plan():
    config = DepthAnythingConfig.load(_FIXTURE)
    with torch.device("meta"):
        model = DepthAnythingForDepthEstimation(config)
    # The pinned inventory uses the original LayerScale owner.
    inventory = sorted(
        (key.replace(".attn_scale.", ".attention_scale."), list(tensor.shape))
        for key, tensor in model.state_dict().items()
    )
    # Hash the owner names and shapes from the released safetensors header after checkpoint-key translation.
    assert len(inventory) == 287
    assert hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest() == (
        "5765d2b7e97ea3828d6366696f8a2f060e33a7daf9a3e7d6a83a3ad783e290c4"
    )
    plan = ModulePlan.from_tree(DepthAnythingQModel.module_tree)
    wrapper = object.__new__(DepthAnythingQModel)
    assert len(model.backbone.encoder.layers) == 12
    for layer in model.backbone.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert all(plan.find(owner) is not None for owner in owners)
        assert {owner for owner in owners if plan.find(owner).quantize} == _PROJECTIONS
        assert wrapper.awq_fold_declarations(layer) == []


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.inference_mode()
def test_pixels_interpolated_tokens_and_depth_match_reference(implementation):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.AutoModelForDepthEstimation.from_config(
        oracle.DepthAnythingConfig(**_TINY), attn_implementation="eager",
    ).eval()
    model = DepthAnythingForDepthEstimation(DepthAnythingConfig(**_TINY, attn_implementation=implementation)).eval()
    assert model.config.backbone_config._attn_implementation == implementation
    model.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)

    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(21))
    expected = reference(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    assert actual.predicted_depth.shape == (2, 42, 70)
    torch.testing.assert_close(actual.predicted_depth, expected.predicted_depth, rtol=3e-5, atol=1e-7)
    for native, external in zip(actual.hidden_states, expected.hidden_states, strict=True):
        torch.testing.assert_close(native, external, rtol=1e-5, atol=1e-6)

    image = Image.new("RGB", (121, 77), (153, 91, 33))
    geometry = {"height": 42, "width": 56}
    processor = oracle.DPTImageProcessor.from_pretrained(_FIXTURE, local_files_only=True)
    native_processor = NativeProcessor.load(_FIXTURE, local_files_only=True)
    torch.testing.assert_close(
        native_processor(image, size=geometry).pixel_values,
        processor(image, size=geometry, return_tensors="pt").pixel_values,
        rtol=0, atol=0,
    )
    restored = native_processor.post_process_depth_estimation(actual, [(17, 19), (1, 4)])
    target = processor.post_process_depth_estimation(expected, [(17, 19), (1, 4)])
    assert restored[1]["predicted_depth"].shape == (1, 4)
    for observed, requested, external in zip(restored, [(17, 19), (1, 4)], target, strict=True):
        torch.testing.assert_close(observed["predicted_depth"], external["predicted_depth"].reshape(requested))


@pytest.fixture()
def tiny_release(tmp_path):
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        model = DepthAnythingForDepthEstimation(DepthAnythingConfig(**_TINY)).eval().to(torch.bfloat16)
    state = model.state_dict()
    legacy = {
        "backbone.embeddings.patch_embeddings.projection.weight": "backbone.embedder.patch_embedding.weight",
        "backbone.encoder.layer.0.attention.attention.query.weight": "backbone.encoder.layers.0.self_attn.q.weight",
        "backbone.encoder.layer.0.layer_scale1.lambda1": "backbone.encoder.layers.0.attn_scale.weight",
        "neck.fusion_stage.layers.0.residual_layer1.convolution1.bias": "neck.fusion.0.skip_residual.conv1.bias",
        "head.conv3.weight": "depth_head.conv3.weight",
    }
    for published, owner in legacy.items():
        assert checkpoint_key(published) == owner
        state[published] = state.pop(owner)
    model.save(source, state_dict=state)
    processor = json.loads((_FIXTURE / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 84, "width": 112}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return source, model


@torch.inference_mode()
def test_native_nested_processor_and_depth_load(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    native = NativeForDepthEstimation.load(bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16)
    wrapper = GPTQModel.load(bundle, placement=PlacementConfig(device="cpu"), hub=HubConfig(subfolder=subfolder, offline=True), attn=EagerAttn())
    pixels = proc(Image.new("RGB", (38, 29), (13, 119, 76)))
    assert wrapper.tokenizer is None
    assert wrapper.processor.image_processor.size == {"height": 84, "width": 112}
    result = expected(**pixels).predicted_depth
    torch.testing.assert_close(native(**pixels).predicted_depth, result, rtol=0, atol=0)
    torch.testing.assert_close(wrapper(**pixels).predicted_depth, result, rtol=0, atol=0)


@pytest.mark.parametrize("recipe", ["gptq", "awq"])
def test_calibration_save_and_reload_preserve_dense_depth_owners(tiny_release, tmp_path, recipe):
    source, dense = tiny_release
    quant = (
        GPTQConfig(bits=4, group_size=-1, desc_act=False, fallback=None, placement=PlacementConfig(device="cpu"))
        if recipe == "gptq" else AWQConfig(bits=4, group_size=-1, sym=False, placement=PlacementConfig(device="cpu"))
    )
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH,
            "hub": HubConfig(offline=True), "attn": SDPAttn()}
    working = GPTQModel.load(source, quantization=quant, **opts)
    random = torch.Generator().manual_seed(19)
    examples = [working.processor(torch.randint(0, 256, (3, 80, 106), generator=random, dtype=torch.uint8))
                for _ in range(4)]
    working.quantize(CalibrationConfig(dataset=examples, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"backbone.encoder.layers.{index}.{projection}"
             for index in range(4) for projection in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), **opts)
    assert packed.processor.image_processor.size == {"height": 84, "width": 112}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    with torch.inference_mode():
        before = working(**working.processor(held_out)).predicted_depth
        after = packed(**packed.processor(held_out)).predicted_depth
    assert after.dtype == torch.bfloat16 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)
