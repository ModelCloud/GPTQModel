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
from gptqmodel.models.definitions.zoedepth import ZoeDepthQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForDepthEstimation, NativeProcessor
from gptqmodel.models.ports.zoedepth.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.zoedepth.configuration import ZoeDepthConfig
from gptqmodel.models.ports.zoedepth.modeling import ZoeDepthForDepthEstimation


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/zoedepth"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {
    "backbone_config": {
        "model_type": "beit",
        "use_relative_position_bias": True,
        "reshape_hidden_states": False,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "image_size": 64,
        "patch_size": 16,
        "out_indices": [1, 2, 3, 4],
    },
    "bin_embedding_dim": 8,
    "num_relative_features": 8,
    "neck_hidden_sizes": [8, 8, 12, 16],
    "fusion_hidden_size": 12,
}


def test_released_inventory_and_beit_plan():
    config = ZoeDepthConfig.load(_FIXTURE)
    with torch.device("meta"):
        model = ZoeDepthForDepthEstimation(config)
    # The pinned inventory uses the original LayerScale owner.
    inventory = sorted(
        (key.replace(".attn_scale.", ".attention_scale."), list(tensor.shape))
        for key, tensor in model.state_dict().items()
    )
    # Hash the owner names and shapes from the released safetensors header after checkpoint-key translation.
    assert len(inventory) == 553
    assert hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest() == (
        "046b04bd48e45d7d04c3b5e4228cf9d577e7c60b11653b41322dcbb61ff14036"
    )
    plan = ModulePlan.from_tree(ZoeDepthQModel.module_tree)
    wrapper = object.__new__(ZoeDepthQModel)
    assert len(model.backbone.encoder.layers) == 24
    for layer in model.backbone.encoder.layers:
        owners = {key.removesuffix(".weight") for key in layer.state_dict() if key.endswith(".weight")}
        assert {owner for owner in owners if plan.find(owner) is None} == {"attn_scale", "mlp_scale"}
        assert {owner for owner in owners if plan.find(owner) and plan.find(owner).quantize} == _PROJECTIONS
        assert wrapper.awq_fold_declarations(layer) == []


def test_reject_multidomain_and_colliding_weights():
    with pytest.raises(ValueError, match="single-domain"):
        ZoeDepthConfig(**_TINY, bin_configurations=[{}, {}])
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_checkpoint_state({"backbone.embeddings.cls_token": None, "backbone.embedder.class_embedding": None})


@pytest.fixture()
def tiny_release(tmp_path):
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        model = (
            ZoeDepthForDepthEstimation(ZoeDepthConfig(**_TINY, attn_implementation="eager")).eval().to(torch.bfloat16)
        )
    state = model.state_dict()
    legacy = {
        "backbone.embeddings.patch_embeddings.projection.weight": "backbone.embedder.patch_embedding.weight",
        "backbone.encoder.layer.0.attention.attention.query.weight": "backbone.encoder.layers.0.self_attn.q.weight",
        "neck.reassemble_stage.readout_projects.2.0.weight": "neck.readouts.2.weight",
        "neck.fusion_stage.layers.1.residual_layer1.convolution1.bias": "neck.fusion.1.skip_residual.conv1.bias",
    }
    for published, owner in legacy.items():
        assert checkpoint_key(published) == owner
        state[published] = state.pop(owner)
    model.save(source, state_dict=state)
    processor = json.loads((_FIXTURE / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 64, "width": 96}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return source, model


@torch.inference_mode()
def test_native_nested_processor_and_depth_load(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    native = NativeForDepthEstimation.load(
        bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    )
    wrapper = GPTQModel.load(bundle, placement=PlacementConfig(device="cpu"), hub=HubConfig(subfolder=subfolder, offline=True), attn=EagerAttn())
    pixels = proc(Image.new("RGB", (38, 29), (13, 119, 76)))
    assert wrapper.tokenizer is None
    assert wrapper.processor.image_processor.size == {"height": 64, "width": 96}
    torch.testing.assert_close(native.state_dict(), expected.state_dict(), rtol=0, atol=0)
    result = expected(**pixels).predicted_depth
    torch.testing.assert_close(native(**pixels).predicted_depth, result, rtol=0, atol=0)
    torch.testing.assert_close(wrapper(**pixels).predicted_depth, result, rtol=0, atol=0)


@pytest.mark.parametrize("recipe", ["gptq", "awq"])
def test_calibration_save_and_reload_preserve_dense_depth_owners(tiny_release, tmp_path, recipe):
    source, dense = tiny_release
    quant = (
        GPTQConfig(bits=4, group_size=-1, desc_act=False, fallback=None, placement=PlacementConfig(device="cpu"))
        if recipe == "gptq"
        else AWQConfig(bits=4, group_size=-1, sym=False, placement=PlacementConfig(device="cpu"))
    )
    opts = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
        "attn": SDPAttn(),
    }
    working = GPTQModel.load(source, quantization=quant, **opts)
    random = torch.Generator().manual_seed(19)
    examples = [
        working.processor(torch.randint(0, 256, (3, 80, 106), generator=random, dtype=torch.uint8)) for _ in range(4)
    ]
    working.quantize(CalibrationConfig(dataset=examples, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"backbone.encoder.layers.{index}.{projection}" for index in range(4) for projection in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), **opts)
    assert packed.processor.image_processor.size == {"height": 64, "width": 96}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    with torch.inference_mode():
        before = working(**working.processor(held_out)).predicted_depth
        after = packed(**packed.processor(held_out)).predicted_depth
    assert after.dtype == torch.float32 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)


@torch.inference_mode()
def test_zoedepth_bicubic_override():
    from gptqmodel.models.ports.runtime.image_utils import PILImageResampling
    from gptqmodel.models.ports.zoedepth.processing import ZoeDepthImageProcessor

    processor = ZoeDepthImageProcessor.load(_FIXTURE)
    pixels = torch.zeros(3, 16, 16)
    pixels[:, 8, 8] = 1
    expected = torch.nn.functional.interpolate(pixels[None], (32, 32), mode="bicubic", align_corners=True)
    actual = processor(pixels, do_pad=False, do_rescale=False, do_normalize=False,
                       size={"height": 32, "width": 32}, resample=PILImageResampling.BICUBIC,
                       return_tensors="pt").pixel_values
    torch.testing.assert_close(actual, expected)


@torch.inference_mode()
def test_padding_and_rectangular_relative_bias_match_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    processor = NativeProcessor.load(_FIXTURE, local_files_only=True)
    external = oracle.ZoeDepthImageProcessor.from_pretrained(_FIXTURE, local_files_only=True)
    image = torch.randint(0, 256, (3, 60, 85), generator=torch.Generator().manual_seed(872), dtype=torch.uint8)
    pixels = processor(image, size={"height": 64, "width": 96}).pixel_values
    expected = external(image, size={"height": 64, "width": 96}, return_tensors="pt").pixel_values
    torch.testing.assert_close(pixels, expected, rtol=0, atol=0)
    config = oracle.ZoeDepthConfig(
        **_TINY,
        backbone_hidden_size=32,
        bottleneck_features=12,
        bin_centers_type="softplus",
        attn_implementation="eager",
    )
    reference = oracle.ZoeDepthForDepthEstimation(config).eval()
    native = ZoeDepthForDepthEstimation(ZoeDepthConfig(**_TINY, attn_implementation="eager")).eval()
    state = {key.replace("backbone.beit.", "backbone."): tensor for key, tensor in reference.state_dict().items()}
    native.load_state_dict(normalize_checkpoint_state(state), strict=True)
    actual = native(pixels)
    target = reference(pixels)
    torch.testing.assert_close(actual.predicted_depth, target.predicted_depth)
    output = processor.post_process_depth_estimation(actual, [(60, 85)])
    wanted = external.post_process_depth_estimation(target, source_sizes=[(60, 85)])
    torch.testing.assert_close(output[0]["predicted_depth"], wanted[0]["predicted_depth"])


def test_zoedepth_defaults_follow_released_preprocessing():
    from gptqmodel.models.ports.zoedepth.processing import ZoeDepthImageProcessor

    pixels = torch.full((3, 240, 320), 255, dtype=torch.uint8)
    expected = ZoeDepthImageProcessor.load(_FIXTURE)(pixels, return_tensors="pt").pixel_values
    actual = ZoeDepthImageProcessor()(pixels, return_tensors="pt").pixel_values
    torch.testing.assert_close(actual, expected)
    assert ZoeDepthImageProcessor().size == {"height": 384, "width": 512}
