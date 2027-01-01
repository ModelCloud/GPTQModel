# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BiT stem, released ViT Hybrid tensor inventory and packed checkpoint coverage."""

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
    Flash2Attn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.vit_hybrid import ViTHybridFeaturesQModel, ViTHybridQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vit_hybrid.configuration import ViTHybridConfig
from gptqmodel.models.ports.vit_hybrid.modeling import ViTHybridForImageClassification, ViTHybridModel
from gptqmodel.weight_loader import safe_open


_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def _tiny():
    return ViTHybridConfig(
        image_size=32, num_hidden_layers=2, num_attention_heads=4, hidden_size=32, intermediate_size=64,
        num_labels=5, attn_implementation="eager",
        backbone_config={"depths": [1, 1, 1], "hidden_sizes": [32, 64, 128], "embedding_size": 16, "num_groups": 4},
    )


@pytest.mark.parametrize("model_class, definition, count, digest", [
    (ViTHybridForImageClassification, ViTHybridQModel, 356,
     "f9749ffd82cb53e080bcfe54874840d00aad503c9fe5ffaafef1f569a30d0537"),
    (ViTHybridModel, ViTHybridFeaturesQModel, 354,
     "a359cb9336ffcfcf94262b8781cc825f946fd7e507aee12d9bae8525b95b000a"),
])
def test_vit_hybrid_release_plan(model_class, definition, count, digest):
    config = ViTHybridConfig.load(Path(__file__).parents[1] / "fixtures/ports/vit_hybrid")
    with torch.device("meta"):
        model = model_class(config)
    # Translated shape inventory of google/vit-hybrid-base-bit-384@e8cc9d5fe904240b3b0035837daeabff06202bf2.
    inventory = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(inventory) == count
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.base_model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert owners == _PROJECTIONS | {"input_layernorm", "post_attn_layernorm"}
        assert {owner for owner in owners if plan.find(owner).quantize} == _PROJECTIONS


def test_vit_hybrid_rejects_unsupported_profiles():
    with pytest.raises(ValueError, match="classification"):
        ViTHybridConfig(architectures=["ViTHybridForMaskedImageModeling"])
    with pytest.raises(ValueError, match="layer_type"):
        ViTHybridConfig(backbone_config={"layer_type": "preactivation"})
    with pytest.raises(ValueError, match="unit patches"):
        ViTHybridConfig(patch_size=16)


@torch.inference_mode()
def test_vit_hybrid_bit_features():
    # Isolated 4.57.6 reference on a deterministic tiny model. The retired
    # family has no 5.26 implementation. Check all spatial positions.
    model = ViTHybridForImageClassification(_tiny()).eval()
    for name, tensor in model.state_dict().items():
        if tensor.ndim == 1:
            tensor.fill_(0 if name.endswith(".bias") else 1)
        else:
            tensor.copy_(torch.sin(torch.arange(tensor.numel()) * 0.119).view_as(tensor) * 0.02)
    pixels = torch.linspace(-1, 1, 3 * 32 * 32).view(1, 3, 32, 32)
    expected = torch.tensor([
        [0.07566369, -0.08157294, 0.01612365],
        [0.18440446, -0.11142904, 0.08842252],
        [0.19306344, -0.19079843, 0.08184812],
        [0.20684654, -0.13035516, 0.05118812],
    ])
    torch.testing.assert_close(model.vit.embedder(pixels)[0, 1:, :3], expected, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def test_vit_hybrid_features_match_classifier_backbone():
    classifier = ViTHybridForImageClassification(_tiny()).eval()
    model = ViTHybridModel(_tiny()).eval()
    model.load_state_dict(classifier.vit.state_dict())
    pixels = torch.linspace(-1, 1, 3 * 32 * 32).view(1, 3, 32, 32)
    expected = classifier.vit(pixels)
    output = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(output.last_hidden_state, expected)
    assert len(output.hidden_states) == 3
    torch.testing.assert_close(model(pixels, return_dict=False), (expected,))


@pytest.mark.parametrize("features", [False, True])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_vit_hybrid_nested_quantization(tmp_path, recipe, features):
    source = tmp_path / "nested"
    model_class = ViTHybridModel if features else ViTHybridForImageClassification
    dense = model_class(_tiny()).eval().bfloat16()
    state = dense.state_dict()
    prefix = "vit.embeddings.patch_embeddings.backbone.bit."
    for external, local in (
        (prefix + "embedder.convolution.weight", "vit.embedder.backbone.stem.conv.weight"),
        (prefix + "encoder.stages.1.layers.0.conv2.weight", "vit.embedder.backbone.stages.1.layers.0.conv2.weight"),
        ("vit.embeddings.patch_embeddings.projection.weight", "vit.embedder.patch_embedding.weight"),
        ("vit.encoder.layer.0.attention.attention.query.weight", "vit.encoder.layers.0.self_attn.q.weight"),
    ):
        if features:
            local = local.removeprefix("vit.")
            if recipe is AWQConfig:
                external = external.removeprefix("vit.")
        state[external] = state.pop(local)
    with pytest.raises(ValueError, match="Multiple"):
        dense._normalize_checkpoint_state_dict({**dense.state_dict(), **state})
    dense.save(source, state_dict=state)
    processing = {"size": {"shortest_edge": 32}, "crop_size": {"height": 32, "width": 32}}
    (source / "preprocessor_config.json").write_text(json.dumps(processing))
    attn = SDPAttn() if features and recipe is AWQConfig else EagerAttn()
    options = {"backend": BACKEND.TORCH, "attn": attn, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    if features and recipe is GPTQConfig:
        with pytest.raises(ValueError, match="vit-hybrid does not support"):
            GPTQModel.load(source, attn=Flash2Attn(), placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True))
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="nested", offline=True), **options)
    definition = ViTHybridFeaturesQModel if features else ViTHybridQModel
    assert type(wrapped) is definition
    assert wrapped.model.base_model.encoder.layers[0].self_attn.config._attn_implementation == attn.implementation
    assert wrapped.awq_fold_declarations(wrapped.model.base_model.encoder.layers[0]) == []
    images = torch.randint(0, 256, (4, 3, 37, 43), generator=torch.Generator().manual_seed(98), dtype=torch.uint8)
    rows = [dict(wrapped.processor(im, return_tensors="pt")) for im in images]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapped.save(dest)
    root = "" if features else "vit."
    paths = {f"{root}encoder.layers.{i}.{name}" for i in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {key.removesuffix(".qweight") for key in tensors.keys() if key.endswith(".qweight")} == paths
        for key, value in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), value, atol=0, rtol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert type(packed) is definition
    inputs = packed.processor(images[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 32, 32)
    torch.testing.assert_close(inputs.pixel_values, rows[-1]["pixel_values"], atol=0, rtol=0)
    with torch.inference_mode():
        field = "last_hidden_state" if features else "logits"
        result = packed(**inputs)[field]
        assert result.shape == ((1, 5, 32) if features else (1, 5))
        assert result.isfinite().all()
        torch.testing.assert_close(result, wrapped(**inputs)[field], atol=0, rtol=0)
