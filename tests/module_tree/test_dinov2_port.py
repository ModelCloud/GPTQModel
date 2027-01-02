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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.dinov2 import (
    Dinov2BackboneQModel,
    Dinov2ClassificationQModel,
    Dinov2QModel,
    Dinov2WithRegistersBackboneQModel,
    Dinov2WithRegistersClassificationQModel,
    Dinov2WithRegistersQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dinov2.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.dinov2.configuration import Dinov2Config, Dinov2WithRegistersConfig
from gptqmodel.models.ports.dinov2.modeling import (
    Dinov2Backbone,
    Dinov2ForImageClassification,
    Dinov2Model,
    Dinov2WithRegistersBackbone,
    Dinov2WithRegistersForImageClassification,
    Dinov2WithRegistersModel,
)
from gptqmodel.models.ports.native.auto import NativeModel, NativeProcessor


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/dinov2"
_BACKBONES = (Dinov2Backbone, Dinov2WithRegistersBackbone)
_CLASSIFIERS = (Dinov2ForImageClassification, Dinov2WithRegistersForImageClassification)
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2, "image_size": 56, "patch_size": 14}


@pytest.mark.parametrize("model_class, definition, owners", [
    (Dinov2Model, Dinov2QModel, 223),
    (Dinov2Backbone, Dinov2BackboneQModel, 223),
    (Dinov2ForImageClassification, Dinov2ClassificationQModel, 225),
    (Dinov2WithRegistersModel, Dinov2WithRegistersQModel, 224),
    (Dinov2WithRegistersBackbone, Dinov2WithRegistersBackboneQModel, 224),
    (Dinov2WithRegistersForImageClassification, Dinov2WithRegistersClassificationQModel, 226),
])
def test_released_dinov2_plan(model_class, definition, owners):
    config = model_class.config_class.load(_FIXTURE.parent / model_class.config_class.model_type)
    if model_class in _CLASSIFIERS:
        config.num_labels = 1000
        config.architectures = [model_class.__name__]
    with torch.device("meta"):
        model = model_class(config)
    assert len(model.state_dict()) == owners
    if model_class in _CLASSIFIERS:
        inventory = {key: list(value.shape) for key, value in model.state_dict().items()}
        digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        assert digest == {
            Dinov2ForImageClassification: "c514607bb0e00bfa6710f9bdea6e0f94443c6179a95a8b7c64343069aba178f6",
            Dinov2WithRegistersForImageClassification: "e47e5fb56ef2b3990d65037bf84abb76281ee4ae51b7d9dcaadc23fe0ba763cc",
        }[model_class]
        assert definition.lm_head == "classifier"
    plan = ModulePlan.from_tree(definition.module_tree)
    assert len(model.encoder.layers) == 12
    for layer in model.encoder.layers:
        names = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in names if plan.find(name).quantize} == _PROJECTIONS


@pytest.mark.parametrize("model_class", [Dinov2Model, Dinov2WithRegistersModel])
@torch.inference_mode()
def test_masked_rectangular_grid(model_class):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    cfg = model_class.config_class
    ref_config = getattr(oracle, cfg.__name__)(**_TINY, attn_implementation="eager")
    ref = getattr(oracle, model_class.__name__)(ref_config).eval()
    if model_class is Dinov2WithRegistersModel:
        ref.embeddings.register_tokens.normal_()
    native = model_class(cfg(**_TINY, attn_implementation="eager")).eval()
    native.load_state_dict(normalize_checkpoint_state(ref.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(21))
    mask = torch.arange(30).reshape(2, 15) % 5 == 1
    actual = native(pixels, bool_masked_pos=mask, output_hidden_states=True)
    expected = ref(pixels, bool_masked_pos=mask, output_hidden_states=True)
    for field in ("pooler_output", "last_hidden_state", "hidden_states"):
        torch.testing.assert_close(actual[field], expected[field], rtol=1e-5, atol=2e-6)


@pytest.fixture(params=[Dinov2Config, Dinov2WithRegistersConfig, *_CLASSIFIERS, *_BACKBONES])
def tiny_release(tmp_path, request):
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        if request.param in _BACKBONES:
            model = request.param(request.param.config_class(
                **_TINY, architectures=[request.param.__name__], out_indices=[0, 1, -1],
            ))
        elif request.param in _CLASSIFIERS:
            model = request.param(request.param.config_class(**_TINY, num_labels=7))
        else:
            model = NativeModel.build(request.param(**_TINY))
        model = model.eval().to(torch.bfloat16)
        if isinstance(model, Dinov2WithRegistersModel):
            with torch.no_grad():
                model.embedder.register_embedding.normal_()
    state = model.state_dict()
    legacy = {
        "embeddings.patch_embeddings.projection.weight": "embedder.patch_embedding.weight",
        "encoder.layer.0.attention.attention.query.weight": "encoder.layers.0.self_attn.q.weight",
        "encoder.layer.0.layer_scale1.lambda1": "encoder.layers.0.attn_scale.weight",
    }
    if isinstance(model, Dinov2WithRegistersModel):
        legacy["embeddings.register_tokens"] = "embedder.register_embedding"
    for published, owner in legacy.items():
        assert checkpoint_key(published) == owner
        state[published] = state.pop(owner)
    if request.param in _CLASSIFIERS:
        state = {k if k.startswith("classifier.") else model.base_model_prefix + "." + k: v for k, v in state.items()}
    model.save(source, state_dict=state)
    processor = json.loads((_FIXTURE / "preprocessor_config.json").read_text())
    processor["crop_size"] = {"height": 56, "width": 56}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return source, model


def test_nested_image_features(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    if isinstance(expected, _CLASSIFIERS + _BACKBONES):
        loaded = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), dtypes=DtypeConfig(compute=torch.bfloat16))
        torch.testing.assert_close(loaded.model.state_dict(), expected.state_dict(), rtol=0, atol=0)
        return
    native = NativeModel.load(bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(native.state_dict(), expected.state_dict(), rtol=0, atol=0)
    pixels = proc(Image.new("RGB", (98, 29), (13, 119, 76)))
    tokens = 21 if isinstance(expected, Dinov2WithRegistersModel) else 17
    assert native(**pixels).last_hidden_state.shape == (1, tokens, 64)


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
    assert packed.processor.image_processor.crop_size == {"height": 56, "width": 56}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    field = "logits" if isinstance(dense, _CLASSIFIERS) else "last_hidden_state"
    if isinstance(dense, _BACKBONES):
        field = "feature_maps"
    with torch.inference_mode():
        before = working(**working.processor(held_out))[field]
        after = packed(**packed.processor(held_out))[field]
    if field == "feature_maps":
        assert len(after) == 3
        assert all(feature.dtype == torch.bfloat16 and feature.isfinite().all() for feature in after)
    else:
        assert after.dtype == torch.bfloat16 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)


def test_attn_scale_native_and_published_owners():
    from gptqmodel.models.ports.dinov2.checkpoint import checkpoint_key

    runtime = "encoder.layers.0.attn_scale.weight"
    assert checkpoint_key("encoder.layer.0.layer_scale1.lambda1") == runtime
    assert checkpoint_key("encoder.layers.0.attention_scale.weight") == runtime
    assert checkpoint_key(runtime) == runtime


@pytest.mark.parametrize("model_class", _CLASSIFIERS)
@torch.inference_mode()
def test_dinov2_classifier_rectangular_feature_pooling(model_class):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    kwargs = dict(**_TINY, num_labels=7, reshape_hidden_states=True,
                  architectures=[model_class.__name__], attn_implementation="eager")
    if model_class is Dinov2WithRegistersForImageClassification:
        kwargs["num_register_tokens"] = 3
    config_class = model_class.config_class
    ref_config = getattr(oracle, config_class.__name__)(**kwargs)
    ref = getattr(oracle, model_class.__name__)(ref_config).eval()
    if model_class is Dinov2WithRegistersForImageClassification:
        ref.dinov2_with_registers.embeddings.register_tokens.normal_()
    model = model_class(config_class(**kwargs)).eval()
    model.load_state_dict(normalize_checkpoint_state(ref.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(24))
    expected = ref(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    assert actual.logits.shape == (2, 7)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(model(pixels, return_dict=False)[0], expected.logits)


@pytest.mark.parametrize("model_class", _BACKBONES)
@pytest.mark.parametrize("spatial", [True, False])
@torch.inference_mode()
def test_dinov2_backbone_stages(model_class, spatial):
    options = {"num_register_tokens": 3} if model_class is Dinov2WithRegistersBackbone else {}
    config = model_class.config_class(
        **_TINY, **options, architectures=[model_class.__name__], out_features=["stem", "stage2"],
        reshape_hidden_states=spatial, apply_layernorm=spatial, attn_implementation="eager",
    )
    model = model_class(config).eval()
    pixels = torch.randn(2, 3, 42, 70)
    output = model(pixels, output_hidden_states=True)
    assert len(output.hidden_states) == 3
    assert len(output.feature_maps) == 2
    assert output.hidden_states[0].shape[1] == 16 + options.get("num_register_tokens", 0)
    for index, feature in zip((0, 2), output.feature_maps):
        expected = output.hidden_states[index]
        if spatial:
            expected = model.final_layernorm(expected)[:, -15:].transpose(1, 2).reshape(2, 64, 3, 5)
        torch.testing.assert_close(feature, expected)
    with pytest.raises(ValueError, match="in order"):
        model_class.config_class(**_TINY, architectures=[model_class.__name__], out_indices=[2, 1])
