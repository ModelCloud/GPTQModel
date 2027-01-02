# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.dinov3_vit import DINOv3ViTBackboneQModel, DINOv3ViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dinov3_vit.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.dinov3_vit.configuration import DINOv3ViTConfig
from gptqmodel.models.ports.dinov3_vit.modeling import DINOv3ViTBackbone, DINOv3ViTModel
from gptqmodel.models.ports.native.auto import NativeModel, NativeProcessor


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/dinov3_vit"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_hidden_layers": 2, "num_register_tokens": 4, "image_size": 56, "patch_size": 14}


@pytest.mark.parametrize("model_cls, definition", [(DINOv3ViTModel, DINOv3ViTQModel), (DINOv3ViTBackbone, DINOv3ViTBackboneQModel)])
def test_released_dinov3_plan(model_cls, definition):
    config = DINOv3ViTConfig.load(_FIXTURE)
    with torch.device("meta"):
        model = model_cls(config)
    assert len(model.state_dict()) == 211
    plan = ModulePlan.from_tree(definition.module_tree)
    assert len(model.encoder.layers) == 12
    for layer in model.encoder.layers:
        assert layer.self_attn.k.bias is None
        names = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in names if plan.find(name).quantize} == _PROJECTIONS


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.inference_mode()
def test_masked_rectangular_grid(implementation):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    ref = oracle.DINOv3ViTModel(oracle.DINOv3ViTConfig(**_TINY, attn_implementation="eager")).eval()
    ref.embeddings.register_tokens.normal_()
    native = DINOv3ViTModel(DINOv3ViTConfig(**_TINY, attn_implementation=implementation)).eval()
    native.load_state_dict(normalize_checkpoint_state(ref.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(21))
    mask = torch.arange(30).reshape(2, 15) % 5 == 1
    actual = native(pixels, bool_masked_pos=mask, output_hidden_states=True)
    expected = ref(pixels, bool_masked_pos=mask, output_hidden_states=True)
    for field in ("pooler_output", "last_hidden_state", "hidden_states"):
        torch.testing.assert_close(actual[field], expected[field], rtol=1e-5, atol=2e-6)


@pytest.fixture
def tiny_release(tmp_path, request):
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        model = getattr(request, "param", NativeModel.build)(DINOv3ViTConfig(**_TINY)).eval().to(torch.bfloat16)
    state = model.state_dict()
    legacy = {
        "embeddings.patch_embeddings.weight": "embedder.patch_embedding.weight",
        "layer.0.attention.q_proj.weight": "encoder.layers.0.self_attn.q.weight",
        "layer.0.layer_scale1.lambda1": "encoder.layers.0.attn_scale.weight",
    }
    for published, owner in legacy.items():
        assert checkpoint_key(published) == owner
        state[published] = state.pop(owner)
    model.save(source, state_dict=state)
    processor = json.loads((_FIXTURE / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 56, "width": 56}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return source, model


def test_nested_image_features(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    native = NativeModel.load(bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(native.state_dict(), expected.state_dict(), rtol=0, atol=0)
    source_pixels = torch.randint(0, 256, (3, 72, 96), generator=torch.Generator().manual_seed(19), dtype=torch.uint8)
    pixels = proc(source_pixels)
    from torchvision.transforms.v2 import functional as vision

    resized = vision.resize(source_pixels * (1 / 255), [56, 56])
    expected_pixels = vision.normalize(resized, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    torch.testing.assert_close(pixels.pixel_values[0], expected_pixels, rtol=0, atol=0)
    assert native(**pixels).last_hidden_state.shape == (1, 21, 64)


@pytest.mark.parametrize("tiny_release", [DINOv3ViTModel, DINOv3ViTBackbone], indirect=True)
@pytest.mark.parametrize("recipe", ["gptq", "awq"])
def test_calibration_save_and_reload_preserve_dense_image_owners(tiny_release, tmp_path, recipe):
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
    paths = {f"encoder.layers.{index}.{projection}"
             for index in range(2) for projection in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), **opts)
    assert packed.processor.image_processor.size == {"height": 56, "width": 56}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    with torch.inference_mode():
        before = working(**working.processor(held_out))[0]
        after = packed(**packed.processor(held_out))[0]
    if isinstance(dense, DINOv3ViTBackbone):
        assert isinstance(packed.model, DINOv3ViTBackbone)
        after, before = after[0], before[0]
        assert after.shape == (1, 64, 4, 4)
    assert after.dtype == torch.bfloat16 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)


@pytest.mark.parametrize("reshape, normalize", [(True, True), (False, False)])
@torch.inference_mode()
def test_dinov3_backbone_rectangular_features(reshape, normalize):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(**_TINY, out_indices=[0, 1, -1], reshape_hidden_states=reshape,
                   apply_layernorm=normalize, attn_implementation="eager")
    ref = oracle.DINOv3ViTBackbone(oracle.DINOv3ViTConfig(**options)).eval()
    native = DINOv3ViTBackbone(DINOv3ViTConfig(**options)).eval()
    native.load_state_dict(normalize_checkpoint_state(ref.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(41))
    expected = ref(pixels, output_hidden_states=True)
    actual = native(pixels, output_hidden_states=True)
    assert native.channels == [64, 64, 64]
    torch.testing.assert_close(actual.feature_maps, expected.feature_maps)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(native(pixels, return_dict=False), (actual.feature_maps,))
