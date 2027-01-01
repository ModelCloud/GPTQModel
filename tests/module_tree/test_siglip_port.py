# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.siglip import checkpoint_key
from gptqmodel.models.ports.native.siglip.configuration_siglip import SiglipConfig
from gptqmodel.models.ports.native.siglip.modeling_siglip import SiglipForImageClassification, SiglipModel
from gptqmodel.models.ports.native.siglip2.configuration_siglip2 import Siglip2TextConfig
from gptqmodel.models.ports.native.siglip2.modeling_siglip2 import Siglip2TextModel
from gptqmodel.weight_loader import safe_open


_FIXTURES = Path(__file__).parents[1] / "fixtures"


def _config():
    block = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2}
    return {
        "text_config": dict(**block, vocab_size=64, max_position_embeddings=8, bos_token_id=1, eos_token_id=2),
        "vision_config": dict(**block, image_size=48, patch_size=8),
    }


@torch.inference_mode()
def test_siglip_pair_scores():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.SiglipModel(oracle.SiglipConfig(**_config())).eval()
    native = SiglipModel(SiglipConfig(**_config())).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {"pixel_values": torch.linspace(-1, 1, 3 * 48 * 48).reshape(1, 3, 48, 48),
                  "input_ids": torch.tensor([[4, 6, 2], [7, 2, 0]]), "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]])}
    actual, expected = native(**inputs), reference(**inputs)
    for name in ("image_embeds", "text_embeds", "logits_per_image", "logits_per_text"):
        torch.testing.assert_close(actual[name], expected[name])


def test_siglip_classifier_release():
    # prithivMLmods/open-scene-detection at 9aa3c3dc474a18a3067601655fc9c13de6983867
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = {"num_labels": 6, "vision_config": {"image_size": 224, "patch_size": 16}}
    with torch.device("meta"):
        reference = oracle.SiglipForImageClassification(oracle.SiglipConfig(**config))
        native = SiglipForImageClassification(SiglipConfig(**config))
    released = {name: list(tensor.shape) for name, tensor in reference.state_dict().items()}
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == (
        "f873525ba245efa8b6d61ee69113366d4ef0b9434ed673b01d6fd594839876a7"
    )
    assert {checkpoint_key(name): shape for name, shape in released.items()} == {
        name: list(tensor.shape) for name, tensor in native.state_dict().items()
    }


@torch.inference_mode()
def test_siglip_classifier_parity():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = dict(_config(), num_labels=6)
    reference = oracle.SiglipForImageClassification(oracle.SiglipConfig(**config)).eval()
    native = SiglipForImageClassification(SiglipConfig(**config)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {"pixel_values": torch.linspace(-1, 1, 6 * 48 * 48).reshape(2, 3, 48, 48), "labels": torch.tensor([4, 1])}
    expected = reference(**inputs)
    actual = native(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@pytest.mark.parametrize("model_cls", [SiglipModel, SiglipForImageClassification])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_siglip_packed_reload(tmp_path, recipe, model_cls):
    source = tmp_path / "variants/siglip"
    config = SiglipConfig(**_config(), architectures=[model_cls.__name__], num_labels=6)
    dense = model_cls(config).eval().bfloat16()
    state = dense.state_dict()
    state["vision_model.head.attention.out_proj.weight"] = state.pop("vision_model.head.self_attn.out_proj.weight")
    state["vision_model.encoder.layers.0.self_attn.q_proj.weight"] = state.pop(
        "vision_model.encoder.layers.0.self_attn.q.weight"
    )
    dense.save(source, state_dict=state)
    if model_cls is SiglipModel:
        (source / "spiece.model").write_bytes((_FIXTURES / "tokenizer_engines/interns1.model").read_bytes())
        (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "SiglipTokenizer", "model_max_length": 8}))
    (source / "preprocessor_config.json").write_text(json.dumps({
        "size": {"height": 48, "width": 48}, "image_processor_type": "SiglipImageProcessor",
        "processor_class": "SiglipProcessor",
    }))
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
                   "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    nested = {**options, "hub": HubConfig(subfolder="variants/siglip", offline=True)}
    working = GPTQModel.load(tmp_path, quantization=quant, **nested)
    assert type(working.model) is model_cls
    if model_cls is SiglipForImageClassification:
        assert working.tokenizer is None
        assert working.model.get_input_embeddings() is working.model.vision_model.embeddings.patch_embedding
    plan = working.module_plan()
    for layer in working.model.vision_model.encoder.layers:
        assert working.awq_fold_declarations(layer) == []
        for name in layer.state_dict():
            owner = name.rpartition(".")[0]
            spec = plan.find(owner)
            assert spec is not None
            assert spec.quantize == (owner not in {"input_layernorm", "post_attn_layernorm"})
    assert plan.find("self_attn.q.extra") is None
    images = torch.randint(0, 256, (4, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(images=image, return_tensors="pt")) for image in images[:3]]
    rows.append({"pixel_values": torch.randn(2, 3, 40, 64), "interpolate_pos_encoding": torch.tensor([True, True])})
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    paths = {f"vision_model.encoder.layers.{i}.{name}" for i in range(2)
             for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")}
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.rpartition(".")[0] not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        if model_cls is SiglipModel:
            inputs = packed.processor(images=images[-1], text=["hello", "world"], padding="max_length", return_tensors="pt")
            assert inputs.input_ids.shape == (2, 8)
            field, shape = "logits_per_image", (1, 2)
        else:
            assert packed.tokenizer is None
            inputs = packed.processor(images=images[-1], return_tensors="pt")
            field, shape = "logits", (1, 6)
        logits = packed.model(**inputs)[field]
        assert logits.shape == shape and logits.isfinite().all()
        torch.testing.assert_close(logits, working.model(**inputs)[field], atol=0, rtol=0)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_siglip_vision_reload(tmp_path, recipe):
    source = tmp_path / "vision"
    dense = SiglipModel(SiglipConfig(**_config())).vision_model.eval().bfloat16()
    state = {f"vision_model.{k.replace('head.self_attn.', 'head.attention.')}": v for k, v in dense.state_dict().items()}
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({
        "size": {"height": 48, "width": 48}, "image_processor_type": "SiglipImageProcessor",
    }))
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
                   "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    images = torch.randint(0, 256, (4, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(images=image, return_tensors="pt")) for image in images]
    rows.insert(0, {"pixel_values": torch.randn(2, 3, 40, 64), "interpolate_pos_encoding": torch.tensor([True, True])})
    working.quantize(CalibrationConfig(dataset=rows[:-1], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert sum(key.endswith(".qweight") for key in tensors.keys()) == 12
        for key, value in dense.state_dict().items():
            if not key.startswith("encoder."):
                torch.testing.assert_close(tensors.get_tensor(key), value, atol=0, rtol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), **options)
    assert packed.processor.size == working.processor.size
    with torch.inference_mode():
        inputs = rows[-1]["pixel_values"].bfloat16()
        before = working.model(pixel_values=inputs)
        after = packed.model(pixel_values=inputs)
        assert after.last_hidden_state.shape == (1, 36, 32)
        assert after.pooler_output.shape == (1, 32)
        for key in ("last_hidden_state", "pooler_output"):
            assert after[key].isfinite().all()
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("generation", [1, 2])
def test_siglip_text_reload_without_tokenizer(tmp_path, recipe, generation):
    source = tmp_path / "text"
    if generation == 1:
        dense = SiglipModel(SiglipConfig(**_config())).text_model
    else:
        dense = Siglip2TextModel(Siglip2TextConfig(**_config()["text_config"], pad_token_id=0))
    dense = dense.eval().bfloat16()
    state = dense.state_dict()
    if recipe is GPTQConfig:
        state = {f"text_model.{key}": value for key, value in state.items()}
    dense.save(source, state_dict=state)
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
               "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    assert working.tokenizer is None
    ids = torch.tensor([[4, 6, 2, 1], [7, 8, 9, 2]])
    ids[0, -1] = dense.config.pad_token_id
    mask = ids.ne(dense.config.pad_token_id).long()
    rows = [{"input_ids": x[None], "attention_mask": m[None]} for x, m in zip(ids, mask)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert sum(key.endswith(".qweight") for key in tensors.keys()) == 12
        for key, value in dense.state_dict().items():
            if not key.startswith("encoder."):
                torch.testing.assert_close(tensors.get_tensor(key), value, atol=0, rtol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        before = working.model(input_ids=ids, attention_mask=mask)
        after = packed.model(input_ids=ids, attention_mask=mask)
        assert after.last_hidden_state.shape == (2, 4, 32)
        assert after.pooler_output.shape == (2, 32)
        torch.testing.assert_close(after.pooler_output, dense.head(after.last_hidden_state[:, -1]))
        for key in ("last_hidden_state", "pooler_output"):
            assert after[key].isfinite().all()
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
