# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.beit import BeitQModel
from gptqmodel.models.definitions.data2vec_vision import Data2VecVisionQModel
from gptqmodel.models.definitions.deit import DeiTQModel
from gptqmodel.models.definitions.ijepa import IJepaQModel
from gptqmodel.models.definitions.vit import ViTQModel
from gptqmodel.models.definitions.vit_msn import ViTMSNQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.beit.checkpoint import checkpoint_key as beit_key
from gptqmodel.models.ports.beit.configuration import BeitConfig
from gptqmodel.models.ports.beit.modeling import BeitForImageClassification
from gptqmodel.models.ports.data2vec_vision.checkpoint import checkpoint_key as data2vec_vision_key
from gptqmodel.models.ports.data2vec_vision.configuration import Data2VecVisionConfig
from gptqmodel.models.ports.data2vec_vision.modeling import Data2VecVisionForImageClassification
from gptqmodel.models.ports.deit.checkpoint import checkpoint_key as deit_key
from gptqmodel.models.ports.deit.configuration import DeiTConfig
from gptqmodel.models.ports.deit.modeling import DeiTForImageClassificationWithTeacher
from gptqmodel.models.ports.ijepa.configuration import IJepaConfig
from gptqmodel.models.ports.ijepa.modeling import IJepaModel
from gptqmodel.models.ports.vit.checkpoint import checkpoint_key
from gptqmodel.models.ports.vit.configuration import ViTConfig
from gptqmodel.models.ports.vit.modeling import ViTForImageClassification
from gptqmodel.models.ports.vit_msn.checkpoint import checkpoint_key as msn_key
from gptqmodel.models.ports.vit_msn.configuration import ViTMSNConfig
from gptqmodel.models.ports.vit_msn.modeling import ViTMSNModel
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


_VARIANTS = pytest.mark.parametrize(
    "config_cls,model_cls,key_fn,prefix,field",
    [
        (BeitConfig, BeitForImageClassification, beit_key, "beit.", "logits"),
        (Data2VecVisionConfig, Data2VecVisionForImageClassification, data2vec_vision_key, "data2vec_vision.", "logits"),
        (ViTConfig, ViTForImageClassification, checkpoint_key, "vit.", "logits"),
        (DeiTConfig, DeiTForImageClassificationWithTeacher, deit_key, "deit.", "logits"),
        (IJepaConfig, IJepaModel, msn_key, "", "last_hidden_state"),
        (ViTMSNConfig, ViTMSNModel, msn_key, "", "last_hidden_state"),
    ],
    ids=["beit", "data2vec_vision", "vit", "deit", "ijepa", "vit_msn"],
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
    with pytest.raises(ValueError, match="both prediction heads"):
        DeiTConfig(architectures=["DeiTForImageClassification"])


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


def test_vit_released_projection_plan():
    config = ViTConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vit")
    with torch.device("meta"):
        model = ViTForImageClassification(config)
    assert len(model.state_dict()) == 200
    assert model.classifier.weight.shape == (1000, 768)
    plan = ModulePlan.from_tree(ViTQModel.module_tree)
    for layer in model.vit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}


@_VARIANTS
@torch.inference_mode()
def test_vit_matches_reference(config_cls, model_cls, key_fn, prefix, field):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    if prefix in {"beit.", "data2vec_vision."}:
        opts["use_relative_position_bias"] = True
    reference = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**opts)).eval()
    native = model_cls(config_cls(**opts)).eval()
    assert (prefix + "embeddings.cls_token" in reference.state_dict()) == (model_cls is not IJepaModel)
    weights = {key_fn(key): value for key, value in reference.state_dict().items()}
    if prefix in {"beit.", "data2vec_vision."}:
        # Newer checkpoints omit the deterministic patch-offset indices.
        weights.update({k: v for k, v in native.state_dict().items() if k.endswith(".relative_position_index")})
    native.load_state_dict(weights, strict=True)
    for width in ((16,) if prefix in {"beit.", "data2vec_vision."} else (16, 24)):
        inputs = {
            "pixel_values": torch.linspace(-1, 1, 96 * width).reshape(2, 3, 16, width),
            "interpolate_pos_encoding": width != 16,
            "output_hidden_states": True,
            "output_attentions": True,
        }
        actual, expected = native(**inputs), reference(**inputs)
        if prefix == "deit.":
            torch.testing.assert_close(actual.cls_logits, expected.cls_logits)
            torch.testing.assert_close(actual.distillation_logits, expected.distillation_logits)
        for name in (field, "hidden_states", "attentions"):
            torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@_VARIANTS
def test_vit_nested_checkpoint_and_packed_reload(tmp_path, recipe, config_cls, model_cls, key_fn, prefix, field):
    source = tmp_path / "variants/base"
    dense = model_cls(config_cls(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    if model_cls is IJepaModel:
        state["embeddings.position_embeddings"] = state.pop("embedder.position_embedding")
    else:
        state[prefix + "embeddings.cls_token"] = state.pop(prefix + "embedder.class_embedding")
    state[prefix + "encoder.layer.0.attention.attention.query.weight"] = state.pop(
        prefix + "encoder.layers.0.self_attn.q.weight"
    )
    if prefix == "deit.":
        state["deit.embeddings.distillation_token"] = state.pop("deit.embedder.distillation_embedding")
    if prefix in {"beit.", "data2vec_vision."}:
        for old, new in (
            ("lambda_1", "attention_scale.weight"),
            ("lambda_2", "mlp_scale.weight"),
            ("attention.attention.relative_position_bias.relative_position_bias_table", "self_attn.relative_position_bias"),
            ("attention.attention.relative_position_bias.relative_position_index", "self_attn.relative_position_index"),
        ):
            state[f"{prefix}encoder.layer.0.{old}"] = state.pop(f"{prefix}encoder.layers.0.{new}")
    assert set(map(key_fn, state)) == set(dense.state_dict())
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"{prefix}encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, device="cpu", hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 16, 16)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs)[field], working(**inputs)[field], atol=0, rtol=0)


def test_ijepa_released_projection_plan():
    config = IJepaConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "ijepa")
    with torch.device("meta"):
        model = IJepaModel(config)
    # Pin names and shapes from facebook/ijepa_vith14_1k at f157467e.
    released = {
        "embeddings.position_embeddings": model.embedder.position_embedding.shape,
        "embeddings.patch_embeddings.projection.weight": model.embedder.patch_embedding.weight.shape,
        "embeddings.patch_embeddings.projection.bias": model.embedder.patch_embedding.bias.shape,
    }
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
                released[f"encoder.layer.{i}.{old}.{leaf}"] = layer.get_parameter(f"{new}.{leaf}").shape
    assert {msn_key(k): shape for k, shape in released.items()} == {k: t.shape for k, t in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "6bca71e7fd83e5fd20b689c5b7555a35f8d031bd0c29e778246cc7431dea08d2"
    with pytest.raises(ValueError, match="feature encoder"):
        IJepaConfig(architectures=["IJepaForImageClassification"])
    assert model.embedder.position_embedding.shape == (1, 256, 1280)
    assert len(model.encoder.layers) == 32
    plan = ModulePlan.from_tree(IJepaQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
