# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
    PlacementConfig,
)
from gptqmodel.models.definitions.hiera import HieraQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.hiera.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.hiera.configuration import HieraConfig
from gptqmodel.models.ports.hiera.modeling import (
    HieraBackbone,
    HieraForImageClassification,
    HieraForPreTraining,
    HieraModel,
)
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": [64, 64],
    "embed_dim": 16,
    "depths": [1, 2, 7, 2],
    "num_heads": [1, 2, 4, 8],
    "num_labels": 5,
}
_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_hiera_released_projection_plan():
    config = HieraConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "hiera")
    with torch.device("meta"):
        model = HieraForImageClassification(config)
    assert len(model.state_dict()) == 157
    assert model.embeddings.position_embedding.shape == (1, 3136, 96)
    assert model.classifier.weight.shape == (1000, 768)
    assert model.encoder.stage_ends == {1, 3, 10, 12}
    plan = ModulePlan.from_tree(HieraQModel.module_tree)
    for idx, layer in enumerate(model.encoder.layers):
        owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS
        assert ("residual_projection" in owners) == (idx in {1, 3, 10})
    with pytest.raises(ValueError, match="depths"):
        HieraConfig(depths=[2, 3, 16, 3])
    with pytest.raises(ValueError, match="mask units"):
        HieraConfig(image_size=[56, 64])
    with pytest.raises(ValueError, match="Multiple Hiera"):
        normalize_checkpoint_state(
            {"encoder.layers.1.self_attn.out.bias": 1, "hiera.encoder.stages.1.layers.0.attn.proj.bias": 2}
        )


@torch.inference_mode()
def test_hiera_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.HieraForImageClassification(oracle.HieraConfig(**_TINY, attn_implementation="eager")).eval()
    native = HieraForImageClassification(HieraConfig(**_TINY)).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(17))
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)


@torch.inference_mode()
def test_hiera_standalone_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = {**_TINY, "image_size": [64, 96], "architectures": ["HieraModel"]}
    reference = oracle.HieraModel(oracle.HieraConfig(**options, attn_implementation="eager")).eval()
    native = HieraModel(HieraConfig(**options)).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 64, 96, generator=torch.Generator().manual_seed(27))
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("last_hidden_state", "pooler_output", "hidden_states", "reshaped_hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    assert len(actual.reshaped_hidden_states) == 5
    assert actual.reshaped_hidden_states[-1].shape == (2, 2, 3, 128)
    with pytest.raises(ValueError, match="unsupported"):
        HieraConfig(architectures=["HieraUnknown"])


@torch.inference_mode()
def test_hiera_backbone_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = {**_TINY, "architectures": ["HieraBackbone"], "out_indices": [1, 3, 4]}
    reference = oracle.HieraBackbone(oracle.HieraConfig(**options, attn_implementation="eager")).eval()
    native = HieraBackbone(HieraConfig(**options)).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(67))
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("feature_maps", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    assert tuple(native(pixels).keys()) == ("feature_maps",)
    with pytest.raises(ValueError, match="disagree"):
        HieraConfig(**options, out_features=["stage1"])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [HieraForPreTraining, HieraForImageClassification, HieraModel, HieraBackbone])
def test_hiera_nested_checkpoint_and_packed_reload(tmp_path, recipe, architecture):
    source = tmp_path / "variants/base"
    masked = architecture is HieraForPreTraining
    if architecture is HieraBackbone:
        dense = architecture(HieraConfig(**_TINY, architectures=["HieraBackbone"], out_features=["stage2", "stage4"]))
    elif masked:
        dense = HieraForPreTraining(_masked_config())
    else:
        dense = HieraForImageClassification(HieraConfig(**_TINY))
    dense = dense.eval().bfloat16()
    state = dense.state_dict()
    for name in (
        "hiera.embeddings.position_embeddings",
        "hiera.encoder.stages.1.layers.0.proj.bias",
        "hiera.encoder.stages.2.layers.6.attn.qkv.weight",
        "hiera.encoder.stages.3.layers.1.mlp.fc2.weight",
    ):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    if architecture is HieraModel:
        config = json.loads((source / "config.json").read_text())
        config["architectures"] = ["HieraModel"]
        (source / "config.json").write_text(json.dumps(config))
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 64, "crop_size": 64}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 71, 69), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in images[:4]]
    assert type(working.model) is architecture
    if architecture is HieraModel:
        assert not hasattr(working.model, "classifier")
        with torch.inference_mode():
            pixels = rows[0]["pixel_values"].bfloat16()
            encoder = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
            features = encoder.model(pixel_values=pixels)
            torch.testing.assert_close(dense.classifier(features.pooler_output), dense(pixels).logits)
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{idx}.{name}" for idx in range(12) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        if architecture is HieraModel:
            assert not any(key.startswith("classifier.") for key in tensors.keys())
        for key, weight in dense.state_dict().items():
            if architecture is HieraModel and key.startswith("classifier."):
                continue
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 64, 64)
    if masked:
        inputs["noise"] = torch.rand(1, 4, generator=rng)
    with torch.inference_mode():
        assert type(packed.model) is architecture
        if architecture is HieraModel:
            inputs["output_hidden_states"] = True
        live, restored = working(**inputs), packed(**inputs)
        fields = ("last_hidden_state", "pooler_output", "reshaped_hidden_states") if architecture is HieraModel else ("logits",)
        if architecture is HieraBackbone:
            fields = ("feature_maps",)
            assert [x.shape[1:] for x in live.feature_maps] == [(32, 8, 8), (128, 2, 2)]
        for field in fields:
            torch.testing.assert_close(restored[field], live[field], atol=0, rtol=0)


def _masked_config():
    return HieraConfig(
        **_TINY,
        architectures=["HieraForPreTraining"],
        num_query_pool=2,
        decoder_hidden_size=32,
        decoder_depth=1,
        decoder_num_heads=2,
        mask_ratio=0.5,
    )


@torch.inference_mode()
def test_hiera_masked_reconstruction():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    release = HieraConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "hiera" / "mae")
    with torch.device("meta"):
        assert len(HieraForPreTraining(release).state_dict()) == 263
    reference = oracle.HieraForPreTraining(
        oracle.HieraConfig(
            **_TINY,
            num_query_pool=2,
            decoder_hidden_size=32,
            decoder_depth=1,
            decoder_num_heads=2,
            mask_ratio=0.5,
            attn_implementation="eager",
        )
    ).eval()
    native = HieraForPreTraining(_masked_config()).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(43))
    noise = torch.tensor([[0.4, 0.1, 0.3, 0.2], [0.3, 0.4, 0.2, 0.1]])
    actual = native(x, noise=noise)
    expected = reference(x, noise=noise)
    for key in ("logits", "loss", "ids_restore", "bool_masked_pos"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="noise"):
        native(x, noise=noise[:1])


def test_variant_owns_patch_order_and_mask_without_mutating_shared_config():
    cfg = HieraConfig(**_TINY)
    with torch.device("meta"):
        backbone = HieraBackbone(cfg)
        mae = HieraForPreTraining(_masked_config())
        classifier = HieraForImageClassification(cfg)
    assert backbone.embeddings.raster_order and not backbone.config.masked
    assert not classifier.embeddings.raster_order and not classifier.config.masked
    assert not mae.embeddings.raster_order and mae.config.masked
    assert 0 < mae.config.visible_units < cfg.visible_units
    assert not cfg.masked and not cfg.raster_order
