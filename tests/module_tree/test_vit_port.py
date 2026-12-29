# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.deit import DeiTQModel
from gptqmodel.models.definitions.vit import ViTQModel
from gptqmodel.models.definitions.vit_msn import ViTMSNQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deit.checkpoint import checkpoint_key as deit_key
from gptqmodel.models.ports.deit.configuration import DeiTConfig
from gptqmodel.models.ports.deit.modeling import DeiTForImageClassificationWithTeacher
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
        (ViTConfig, ViTForImageClassification, checkpoint_key, "vit.", "logits"),
        (DeiTConfig, DeiTForImageClassificationWithTeacher, deit_key, "deit.", "logits"),
        (ViTMSNConfig, ViTMSNModel, msn_key, "", "last_hidden_state"),
    ],
    ids=["vit", "deit", "vit_msn"],
)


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
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attention_layernorm"}


@_VARIANTS
@torch.inference_mode()
def test_vit_matches_reference(config_cls, model_cls, key_fn, prefix, field):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**opts)).eval()
    native = model_cls(config_cls(**opts)).eval()
    assert prefix + "embeddings.cls_token" in reference.state_dict()
    weights = {key_fn(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    for width in (16, 24):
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
    state[prefix + "embeddings.cls_token"] = state.pop(prefix + "embedder.class_embedding")
    state[prefix + "encoder.layer.0.attention.attention.query.weight"] = state.pop(
        prefix + "encoder.layers.0.self_attn.q.weight"
    )
    if prefix == "deit.":
        state["deit.embeddings.distillation_token"] = state.pop("deit.embedder.distillation_embedding")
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
