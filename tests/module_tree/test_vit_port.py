# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    ATTN,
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
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.beit import BeitQModel
from gptqmodel.models.definitions.data2vec_vision import Data2VecVisionFeaturesQModel, Data2VecVisionQModel
from gptqmodel.models.definitions.deit import DeiTMaskedQModel, DeiTQModel
from gptqmodel.models.definitions.ijepa import IJepaClassificationQModel, IJepaQModel
from gptqmodel.models.definitions.vit import ViTMaskedQModel, ViTQModel
from gptqmodel.models.definitions.vit_msn import ViTMSNClassificationQModel, ViTMSNQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.beit.checkpoint import checkpoint_key as beit_key
from gptqmodel.models.ports.beit.configuration import BeitConfig
from gptqmodel.models.ports.beit.modeling import BeitForImageClassification
from gptqmodel.models.ports.data2vec_vision.checkpoint import checkpoint_key as data2vec_vision_key
from gptqmodel.models.ports.data2vec_vision.configuration import Data2VecVisionConfig
from gptqmodel.models.ports.data2vec_vision.modeling import Data2VecVisionForImageClassification, Data2VecVisionModel
from gptqmodel.models.ports.deit.checkpoint import checkpoint_key as deit_key
from gptqmodel.models.ports.deit.checkpoint import feature_key as deit_feature_key
from gptqmodel.models.ports.deit.configuration import DeiTConfig
from gptqmodel.models.ports.deit.modeling import (
    DeiTForImageClassification,
    DeiTForImageClassificationWithTeacher,
    DeiTForMaskedImageModeling,
    DeiTModel,
)
from gptqmodel.models.ports.ijepa.checkpoint import classifier_key as ijepa_key
from gptqmodel.models.ports.ijepa.configuration import IJepaConfig
from gptqmodel.models.ports.ijepa.modeling import IJepaForImageClassification, IJepaModel
from gptqmodel.models.ports.vit.checkpoint import checkpoint_key
from gptqmodel.models.ports.vit.configuration import ViTConfig
from gptqmodel.models.ports.vit.features import ViTModel
from gptqmodel.models.ports.vit.masked import ViTForMaskedImageModeling
from gptqmodel.models.ports.vit.modeling import ViTForImageClassification
from gptqmodel.models.ports.vit_msn.checkpoint import checkpoint_key as msn_key
from gptqmodel.models.ports.vit_msn.checkpoint import classifier_key
from gptqmodel.models.ports.vit_msn.configuration import ViTMSNConfig
from gptqmodel.models.ports.vit_msn.modeling import ViTMSNForImageClassification, ViTMSNModel
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "patch_size": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_labels": 5,
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


_FEATURES = {
    "architectures": ["Data2VecVisionModel"],
    "use_relative_position_bias": False,
    "use_shared_relative_position_bias": True,
    "use_mean_pooling": False,
}


_VARIANTS = pytest.mark.parametrize(
    "config_cls,model_cls,key_fn,prefix,field",
    [
        (BeitConfig, BeitForImageClassification, beit_key, "beit.", "logits"),
        (Data2VecVisionConfig, Data2VecVisionForImageClassification, data2vec_vision_key, "data2vec_vision.", "logits"),
        (Data2VecVisionConfig, Data2VecVisionModel, data2vec_vision_key, "", "last_hidden_state"),
        (ViTConfig, ViTForImageClassification, checkpoint_key, "vit.", "logits"),
        (ViTConfig, ViTModel, msn_key, "", "pooler_output"),
        (DeiTConfig, DeiTModel, deit_feature_key, "", "last_hidden_state"),
        (DeiTConfig, DeiTForImageClassification, deit_key, "deit.", "logits"),
        (DeiTConfig, DeiTForImageClassificationWithTeacher, deit_key, "deit.", "logits"),
        (IJepaConfig, IJepaModel, msn_key, "", "last_hidden_state"),
        (ViTMSNConfig, ViTMSNForImageClassification, classifier_key, "vit.", "logits"),
        (ViTMSNConfig, ViTMSNModel, msn_key, "", "last_hidden_state"),
    ],
    ids=["beit", "data2vec_vision", "data2vec_features", "vit", "vit_features", "deit_features", "deit_single", "deit", "ijepa", "vit_msn_classifier", "vit_msn"],
)


@pytest.mark.parametrize(
    "config_cls,model_cls,definition,fixture",
    [
        (BeitConfig, BeitForImageClassification, BeitQModel, "beit"),
        (Data2VecVisionConfig, Data2VecVisionForImageClassification, Data2VecVisionQModel, "data2vec_vision"),
    ],
)
def test_beit_released_projection_plan(config_cls, model_cls, definition, fixture):
    config = config_cls.load(Path(__file__).parents[1] / "fixtures" / "ports" / fixture)
    with torch.device("meta"):
        model = model_cls(config)
    assert len(model.state_dict()) == 235
    assert model.classifier.weight.shape == (1000, 768)
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.base_model.encoder.layers:
        owners = {key.removesuffix(".weight") for key in layer.state_dict() if key.endswith(".weight")}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS
        assert layer.self_attn.k.bias is None
        assert layer.self_attn.relative_position_bias.shape == (732, 12)
    with pytest.raises(ValueError, match="per-layer"):
        config_cls(use_shared_relative_position_bias=True)
    with pytest.raises(ValueError, match="classification"):
        config_cls(architectures=["Data2VecVisionForSemanticSegmentation"])


_DIT = {
    "architectures": ["BeitForImageClassification"],
    "use_absolute_position_embeddings": True,
    "use_relative_position_bias": False,
}


def test_dit_position_table():
    model = BeitForImageClassification(BeitConfig(**_TINY, **_DIT))
    assert model.beit.embedder.position_embedding.shape == (1, 17, 32)
    assert not any("relative_position" in name for name in model.state_dict())
    for field in ("use_relative_position_bias", "use_shared_relative_position_bias", "use_mask_token"):
        with pytest.raises(ValueError):
            BeitConfig(**_TINY, **{**_DIT, field: True})


@torch.inference_mode()
def test_dit_position_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = dict(**_TINY, **_DIT, attn_implementation="eager")
    reference = oracle.BeitForImageClassification(oracle.BeitConfig(**config)).eval()
    native = BeitForImageClassification(BeitConfig(**config)).eval()
    reference.beit.embeddings.position_embeddings.normal_()
    native.load_state_dict({beit_key(k): v for k, v in reference.state_dict().items()})
    pixels = torch.linspace(-1, 1, 1536).reshape(2, 3, 16, 16)
    torch.testing.assert_close(native(pixels).logits, reference(pixels).logits)


def test_beit_relative_positions():
    model = BeitForImageClassification(BeitConfig(**_TINY))
    index = model.beit.encoder.layers[0].self_attn.relative_position_index
    assert index.shape == (17, 17)
    assert index[0, 0] == 51
    assert (index[0, 1:] == 49).all() and (index[1:, 0] == 50).all()
    assert index[1, -1] == 0 and index[-1, 1] == 48
    assert index[1, 2] == 23 and index[1, 5] == 17


def test_deit_released_projection_plan():
    config = DeiTConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "deit")
    with torch.device("meta"):
        model = DeiTForImageClassificationWithTeacher(config)
    assert len(model.state_dict()) == 203
    assert model.cls_classifier.weight.shape == model.distillation_classifier.weight.shape == (1000, 192)
    assert model.deit.embedder.position_embedding.shape == (1, 198, 192)
    plan = ModulePlan.from_tree(DeiTQModel.module_tree)
    for layer in model.deit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Unsupported DeiT"):
        DeiTConfig(architectures=["DeiTForSemanticSegmentation"])


def test_deit_manuscripts_projection_plan():
    config = DeiTConfig.load(Path(__file__).parents[1] / "fixtures/ports/deit/masked")
    with torch.device("meta"):
        model = DeiTForMaskedImageModeling(config)
    plan = ModulePlan.from_tree(DeiTMaskedQModel.module_tree)
    for layer in model.deit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    released = {
        "embeddings.cls_token": (1, 1, 768),
        "embeddings.distillation_token": (1, 1, 768),
        "embeddings.mask_token": (1, 1, 768),
        "embeddings.position_embeddings": (1, 198, 768),
    }
    _check_encoder_inventory(
        model, released, deit_key, "d53409deae9446ad0f85517ae0fdfc59037c5284d274e70cc5474f954e25925e",
        prefix="deit.",
        head={"decoder.0.weight": (768, 768, 1, 1), "decoder.0.bias": (768,)},
    )


def test_deit_feature_inventory():
    config = DeiTConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "deit")
    config.architectures = ["DeiTModel"]
    with torch.device("meta"):
        model = DeiTModel(config)
    released = {
        "embeddings.cls_token": (1, 1, 192),
        "embeddings.distillation_token": (1, 1, 192),
        "embeddings.position_embeddings": (1, 198, 192),
    }
    _check_encoder_inventory(model, released, deit_feature_key, "19c1c47e9c5f9530889dc510ec9385b375df440a075e92f255330b5b993d3fa0")
    with pytest.raises(ValueError, match="Multiple DeiT"):
        model._normalize_checkpoint_state_dict({"deit.embeddings.distillation_token": 1, "embedder.distillation_embedding": 2})


def test_vit_msn_released_projection_plan():
    config = ViTMSNConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vit_msn")
    with torch.device("meta"):
        model = ViTMSNModel(config)
    assert len(model.state_dict()) == 198
    assert model.get_input_embeddings().weight.shape == (384, 3, 16, 16)
    plan = ModulePlan.from_tree(ViTMSNQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


@pytest.mark.parametrize("model_cls, definition, width", [
    (ViTForImageClassification, ViTQModel, 768),
    (ViTMSNForImageClassification, ViTMSNClassificationQModel, 384),
])
def test_vit_released_projection_plan(model_cls, definition, width):
    cfg = model_cls.config_class
    config = cfg.load(Path(__file__).parents[1] / "fixtures" / "ports" / cfg.model_type)
    if model_cls is ViTMSNForImageClassification:
        config.num_labels = 1000
    with torch.device("meta"):
        model = model_cls(config)
    assert len(model.state_dict()) == 200
    assert model.classifier.weight.shape == (1000, width)
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.vit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}


@_VARIANTS
@torch.inference_mode()
def test_vit_matches_reference(config_cls, model_cls, key_fn, prefix, field):
    _check_vit_reference(config_cls, model_cls, key_fn, prefix, field)


@torch.inference_mode()
def test_ijepa_classifier_reference():
    _check_vit_reference(IJepaConfig, IJepaForImageClassification, ijepa_key, "ijepa.", "logits")


def _check_vit_reference(config_cls, model_cls, key_fn, prefix, field):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    if prefix in {"beit.", "data2vec_vision."}:
        opts["use_relative_position_bias"] = True
    if model_cls is Data2VecVisionModel:
        opts.update(_FEATURES)
    kwargs = {"add_pooling_layer": False} if model_cls is DeiTModel else {}
    reference = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**opts), **kwargs).eval()
    native = model_cls(config_cls(**opts)).eval()
    assert (prefix + "embeddings.cls_token" in reference.state_dict()) == (config_cls is not IJepaConfig)
    if model_cls is Data2VecVisionModel:
        reference.encoder.relative_position_bias.relative_position_bias_table.normal_()
    weights = {key_fn(key): value for key, value in reference.state_dict().items()}
    if issubclass(config_cls, BeitConfig):
        # Newer checkpoints omit the deterministic patch-offset indices.
        weights.update({k: v for k, v in native.state_dict().items() if k.endswith(".relative_position_index")})
    native.load_state_dict(weights, strict=True)
    for width in ((16,) if issubclass(config_cls, BeitConfig) else (16, 24)):
        inputs = {
            "pixel_values": torch.linspace(-1, 1, 96 * width).reshape(2, 3, 16, width),
            "interpolate_pos_encoding": width != 16,
            "output_hidden_states": True,
            "output_attentions": True,
        }
        actual, expected = native(**inputs), reference(**inputs)
        if model_cls is DeiTForImageClassificationWithTeacher:
            torch.testing.assert_close(actual.cls_logits, expected.cls_logits)
            torch.testing.assert_close(actual.distillation_logits, expected.distillation_logits)
        for name in (field, "hidden_states", "attentions"):
            torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-6)


def test_vit_masked_inventory():
    # ImageNet-21k ViT Base with a seeded SimMIM decoder and mask token.
    with torch.device("meta"):
        model = ViTForMaskedImageModeling(ViTConfig())
    layout = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "2e605296fc88614ab4be8c3c73491e9d04b66518db1a209a5639f45e32893bbf"


_MASKED = pytest.mark.parametrize(
    "config_cls,model_cls,key_fn,prefix,definition",
    [
        (ViTConfig, ViTForMaskedImageModeling, checkpoint_key, "vit.", ViTMaskedQModel),
        (DeiTConfig, DeiTForMaskedImageModeling, deit_key, "deit.", DeiTMaskedQModel),
    ],
)


@_MASKED
@torch.inference_mode()
def test_masked_patch_reference(config_cls, model_cls, key_fn, prefix, definition):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, encoder_stride=4, architectures=[model_cls.__name__], attn_implementation="eager")
    reference = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**opts)).eval()
    reference.get_parameter(prefix + "embeddings.mask_token").normal_()
    model = model_cls(config_cls(**opts)).eval()
    model.load_state_dict({key_fn(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 1536).reshape(2, 3, 16, 16)
    for mask in (None, torch.arange(32).view(2, 16) % 3 == 1):
        inputs = {"pixel_values": pixels, "bool_masked_pos": mask, "output_hidden_states": True, "output_attentions": True}
        expected, actual = reference(**inputs), model(**inputs)
        for field in ("reconstruction", "loss", "hidden_states", "attentions"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=2e-6, rtol=2e-5)


@_MASKED
@torch.inference_mode()
def test_masked_patch_visibility_and_plan(config_cls, model_cls, key_fn, prefix, definition):
    config = config_cls(**_TINY, architectures=[model_cls.__name__], encoder_stride=4)
    assert select_model_definition(config.model_type, config) is definition
    caps = GPTQModel.capabilities(config.model_type, config=config)
    assert caps.attention == {ATTN.EAGER, ATTN.SDPA}
    with pytest.raises(ValueError, match="does not support"):
        caps.validate(config.model_type, ATTN.FLASH2)
    model = definition.loader.build(config).eval()
    assert type(model) is model_cls
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.base_model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
    pixels = torch.randn(2, 3, 16, 16)
    mask = torch.zeros(2, 16, dtype=torch.bool)
    assert model(pixels, bool_masked_pos=mask).loss == 0
    mask[1, 6] = True
    actual = model(pixels, bool_masked_pos=mask)
    selected = (1, slice(None), slice(4, 8), slice(8, 12))
    torch.testing.assert_close(actual.loss, (actual.reconstruction[selected] - pixels[selected]).abs().mean())
    pixels[selected] += 3
    loss, reconstruction = model(pixels, bool_masked_pos=mask, return_dict=False)
    assert loss != actual.loss
    torch.testing.assert_close(actual.reconstruction, reconstruction, atol=0, rtol=0)
    for invalid in (mask.float(), mask[:, :-1], mask[:1]):
        with pytest.raises(ValueError, match="one boolean"):
            model(pixels, bool_masked_pos=invalid)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@_MASKED
def test_masked_patch_packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, definition):
    _packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, "reconstruction")


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@_VARIANTS
def test_vit_nested_checkpoint_and_packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, field):
    _packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, field)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_dit_packed_reload(tmp_path, recipe):
    _packed_reload(tmp_path, recipe, BeitConfig, BeitForImageClassification, beit_key, "beit.", "logits", dit=True)


def _packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, field, *, dit=False):
    source = tmp_path / "variants/base"
    options = _FEATURES if model_cls is Data2VecVisionModel else {}
    if model_cls in (ViTModel, ViTMSNForImageClassification, DeiTModel, DeiTForImageClassification):
        options = {"architectures": [model_cls.__name__]}
    elif field == "reconstruction":
        options = {"architectures": [model_cls.__name__], "encoder_stride": 4}
    elif dit:
        options = _DIT
    dense = model_cls(config_cls(**_TINY, **options)).eval().bfloat16()
    if model_cls is Data2VecVisionModel:
        with torch.no_grad():
            dense.position_bias.relative_position_bias.normal_()
    state = dense.state_dict()
    if field == "reconstruction":
        state[prefix + "embeddings.mask_token"] = state.pop(prefix + "embedder.mask_embedding").normal_()
    if model_cls is Data2VecVisionModel:
        state["encoder.relative_position_bias.relative_position_bias_table"] = state.pop("position_bias.relative_position_bias")
        state["encoder.relative_position_bias.relative_position_index"] = state.pop("position_bias.relative_position_index")
    if config_cls is IJepaConfig:
        state["embeddings.position_embeddings"] = state.pop("embedder.position_embedding")
    else:
        state[prefix + "embeddings.cls_token"] = state.pop(prefix + "embedder.class_embedding")
    state[prefix + "encoder.layer.0.attention.attention.query.weight"] = state.pop(
        prefix + "encoder.layers.0.self_attn.q.weight"
    )
    if config_cls is DeiTConfig:
        state[prefix + "embeddings.distillation_token"] = state.pop(prefix + "embedder.distillation_embedding")
    if dit:
        state["beit.embeddings.position_embeddings"] = state.pop("beit.embedder.position_embedding")
    elif prefix in {"beit.", "data2vec_vision."}:
        for old, new in (
            ("lambda_1", "attn_scale.weight"),
            ("lambda_2", "mlp_scale.weight"),
            ("attention.attention.relative_position_bias.relative_position_bias_table", "self_attn.relative_position_bias"),
            ("attention.attention.relative_position_bias.relative_position_index", "self_attn.relative_position_index"),
        ):
            state[f"{prefix}encoder.layer.0.{old}"] = state.pop(f"{prefix}encoder.layers.0.{new}")
    if model_cls is ViTMSNForImageClassification:
        state = {k.removeprefix("vit.") if k.startswith("vit.encoder.layer.") else k: v for k, v in state.items()}
    assert set(map(key_fn, state)) == set(dense.state_dict())
    if model_cls is DeiTModel:
        state = {"deit." + key: tensor for key, tensor in state.items()}
        for head in ("cls_classifier", "distillation_classifier"):
            state[f"{head}.weight"] = torch.zeros(dense.config.num_labels, dense.config.hidden_size)
            state[f"{head}.bias"] = torch.zeros(dense.config.num_labels)
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in images[:4]]
    if field == "reconstruction":
        for i, row in enumerate(rows):
            row["bool_masked_pos"] = torch.arange(16).unsqueeze(0) % 4 == i
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"{prefix}encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 16, 16)
    if field == "reconstruction":
        inputs["bool_masked_pos"] = torch.arange(16).unsqueeze(0) % 3 == 0
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs)[field], working(**inputs)[field], atol=0, rtol=0)


def test_data2vec_features_released_projection_plan():
    config = Data2VecVisionConfig.load(Path(__file__).parents[1] / "fixtures/ports/data2vec_vision/base")
    with torch.device("meta"):
        model = Data2VecVisionModel(config)
    assert model.position_bias.relative_position_bias.shape == (732, 12)
    assert model.position_bias.relative_position_index.shape == (197, 197)
    assert len(model.encoder.layers) == 12
    plan = ModulePlan.from_tree(Data2VecVisionFeaturesQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="shared relative position bias"):
        Data2VecVisionConfig(architectures=["Data2VecVisionModel"])
    released = {
        "embeddings.cls_token": model.embedder.class_embedding.shape,
        "encoder.relative_position_bias.relative_position_bias_table": model.position_bias.relative_position_bias.shape,
        "encoder.relative_position_bias.relative_position_index": model.position_bias.relative_position_index.shape,
    }
    for i, layer in enumerate(model.encoder.layers):
        released[f"encoder.layer.{i}.lambda_1"] = layer.attn_scale.weight.shape
        released[f"encoder.layer.{i}.lambda_2"] = layer.mlp_scale.weight.shape
    _check_encoder_inventory(model, released, data2vec_vision_key, "93b3aa170c6c5c79b29b53423a6ce61d1d6a7413399cc7633eeda25f3cd29c26")


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_ijepa_classifier_packed_reload(tmp_path, recipe):
    _packed_reload(tmp_path, recipe, IJepaConfig, IJepaForImageClassification, ijepa_key, "", "logits")


def test_ijepa_released_projection_plan():
    config = IJepaConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "ijepa")
    with torch.device("meta"):
        model = IJepaModel(config)
    # Pin names and shapes from facebook/ijepa_vith14_1k at f157467e.
    released = {
        "embeddings.position_embeddings": model.embedder.position_embedding.shape,
    }
    _check_encoder_inventory(model, released, msn_key, "6bca71e7fd83e5fd20b689c5b7555a35f8d031bd0c29e778246cc7431dea08d2")
    with pytest.raises(ValueError, match="feature encoder"):
        IJepaConfig(architectures=["IJepaUnknown"])
    config.architectures = ["IJepaForImageClassification"]
    with torch.device("meta"):
        classifier = IJepaForImageClassification(config)
    assert set(classifier.state_dict()) - set(model.state_dict()) == {"classifier.weight", "classifier.bias"}
    assert IJepaClassificationQModel.module_tree == IJepaQModel.module_tree
    with pytest.raises(ValueError, match="Multiple"):
        classifier._normalize_checkpoint_state_dict({"ijepa.embeddings.position_embeddings": 1, "embedder.position_embedding": 2})
    assert model.embedder.position_embedding.shape == (1, 256, 1280)
    assert len(model.encoder.layers) == 32
    plan = ModulePlan.from_tree(IJepaQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


def _check_encoder_inventory(task, released, key_fn, expected_digest, *, prefix="", head=None):
    model = task.base_model
    for leaf in ("weight", "bias"):
        released[f"embeddings.patch_embeddings.projection.{leaf}"] = model.embedder.patch_embedding.get_parameter(leaf).shape
    slots = {
        "attention.attention.query": "self_attn.q",
        "attention.attention.key": "self_attn.k",
        "attention.attention.value": "self_attn.v",
        "attention.output.dense": "self_attn.out",
        "layernorm_before": "input_layernorm",
        "layernorm_after": "post_attn_layernorm",
        "intermediate.dense": "mlp.up",
        "output.dense": "mlp.down",
    }
    for leaf in ("weight", "bias"):
        released[f"layernorm.{leaf}"] = getattr(model.final_layernorm, leaf).shape
        for i, layer in enumerate(model.encoder.layers):
            for old, new in slots.items():
                if leaf == "bias" and new == "self_attn.k" and layer.self_attn.k.bias is None:
                    continue
                released[f"encoder.layer.{i}.{old}.{leaf}"] = layer.get_parameter(f"{new}.{leaf}").shape
    released = {prefix + name: shape for name, shape in released.items()}
    if head:
        released.update(head)
    assert {key_fn(k): shape for k, shape in released.items()} == {k: t.shape for k, t in task.state_dict().items()}
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == expected_digest
