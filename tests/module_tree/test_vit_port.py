# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.vit import ViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vit.checkpoint import checkpoint_key
from gptqmodel.models.ports.vit.configuration import ViTConfig
from gptqmodel.models.ports.vit.modeling import ViTForImageClassification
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


@torch.inference_mode()
def test_vit_classifier_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.ViTForImageClassification(oracle.ViTConfig(**opts)).eval()
    native = ViTForImageClassification(ViTConfig(**opts)).eval()
    weights = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    for width in (16, 24):
        inputs = {
            "pixel_values": torch.linspace(-1, 1, 96 * width).reshape(2, 3, 16, width),
            "interpolate_pos_encoding": width != 16,
            "output_hidden_states": True,
            "output_attentions": True,
        }
        actual, expected = native(**inputs), reference(**inputs)
        for field in ("logits", "hidden_states", "attentions"):
            torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_vit_nested_checkpoint_and_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = ViTForImageClassification(ViTConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    state["vit.embeddings.cls_token"] = state.pop("vit.embedder.class_embedding")
    state["vit.encoder.layer.0.attention.attention.query.weight"] = state.pop(
        "vit.encoder.layers.0.self_attn.q.weight"
    )
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vit.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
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
        torch.testing.assert_close(packed(**inputs).logits, working(**inputs).logits, atol=0, rtol=0)
