# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.beit import BeitFeaturesQModel, BeitQModel, BeitSegmentationQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.beit.checkpoint import checkpoint_key
from gptqmodel.models.ports.beit.configuration import BeitConfig
from gptqmodel.models.ports.beit.masked import BeitForMaskedImageModeling
from gptqmodel.models.ports.beit.modeling import BeitForImageClassification, BeitModel
from gptqmodel.models.ports.beit.segmentation import BeitForSemanticSegmentation
from gptqmodel.models.ports.native.auto import NativeForSemanticSegmentation
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "beit_ade"
_TINY = {
    "architectures": ["BeitForSemanticSegmentation"],
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 5,
    "intermediate_size": 64,
    "image_size": 64,
    "patch_size": 16,
    "segmentation_indices": [1, 2, 3, 4],
    "auxiliary_channels": 16,
    "num_labels": 5,
    "use_relative_position_bias": True,
}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_beit_segmentation_inventory():
    config = BeitConfig.load(_RELEASE)
    assert select_model_definition("beit", config) is BeitSegmentationQModel
    assert select_model_definition("beit", BeitConfig()) is BeitQModel
    assert local_model_loader_for_config(config.to_dict()) is BeitSegmentationQModel.loader
    assert local_model_loader_for_config({"model_type": "beit"}) is BeitQModel.loader
    with torch.device("meta"):
        model = BeitForSemanticSegmentation(config)
    layout = sorted((name, list(value.shape)) for name, value in model.state_dict().items())
    assert len(layout) == 324
    # Mapped names and shapes from Microsoft's ADE20K release.
    assert (
        hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
        == "0ececd5d38a17e6e20d428fe9079d1dae5aace8fba6cc4664abbe2d040f28cc0"
    )
    plan = ModulePlan.from_tree(BeitSegmentationQModel.module_tree)
    assert len(model.beit.encoder.layers) == 12
    for layer in model.beit.encoder.layers:
        targets = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert targets == _TARGETS
        assert all(plan.find(name).quantize for name in targets)
        assert BeitSegmentationQModel.awq_fold_declarations(None, layer) == []
    with pytest.raises(ValueError, match="ordered"):
        BeitConfig(architectures=["BeitForSemanticSegmentation"], segmentation_indices=[1, 1, 2, 4])


@torch.inference_mode()
def test_beit_segmentation_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        oracle = reference.BeitForSemanticSegmentation(
            reference.BeitConfig(**_TINY, attn_implementation="eager")
        ).eval()
        model = BeitForSemanticSegmentation(BeitConfig(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 64, 64)
    state = {checkpoint_key(key): value for key, value in oracle.state_dict().items()}
    state.update({k: v for k, v in model.state_dict().items() if k.endswith(".relative_position_index")})
    model.load_state_dict(state, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.logits, expected.logits)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_beit_native_and_packed_masks(tmp_path, method):
    folder = "vision/segments"
    source = tmp_path / folder
    source.mkdir(parents=True)
    processor = json.loads((_RELEASE / "preprocessor_config.json").read_text())
    processor["size"] = 64
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = BeitForSemanticSegmentation(BeitConfig(**_TINY)).eval()
    state = model.state_dict()
    for original, owner in (
        ("beit.encoder.layer.2.attention.attention.query.weight", "beit.encoder.layers.2.self_attn.q.weight"),
        ("decode_head.psp_modules.0.1.bn.running_mean", "decode_head.psp_modules.0.1.batch_norm.running_mean"),
    ):
        state[original] = state.pop(owner)
    model.save(source, state_dict=state)
    native = NativeForSemanticSegmentation.load(tmp_path, subfolder=folder, local_files_only=True)
    torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn()}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
    rows = [wrapped.processor(Image.new("RGB", (84, 52), color)) for color in ("red", "gray", "cyan")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"beit.encoder.layers.{index}.{leaf}.qweight" for index in range(5) for leaf in _TARGETS
        }
        for name in (
            "fpn1.0.weight",
            "decode_head.classifier.weight",
            "auxiliary_head.classifier.weight",
        ):
            torch.testing.assert_close(
                checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0
            )
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = loaded(**batch)
        torch.testing.assert_close(output.logits, wrapped(**batch).logits, atol=0, rtol=0)
    masks = loaded.processor.post_process_semantic_segmentation(output, [(45, 74)])
    assert masks[0].shape == (45, 74)


_MASKED = {
    "architectures": ["BeitForMaskedImageModeling"],
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "image_size": 32,
    "patch_size": 8,
    "vocab_size": 128,
    "use_mask_token": True,
    "use_relative_position_bias": False,
    "use_shared_relative_position_bias": True,
}


@torch.no_grad()
def test_masked_beit_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(77)
        oracle = reference.BeitForMaskedImageModeling(
            reference.BeitConfig(**_MASKED, attn_implementation="eager")
        ).eval()
        model = BeitForMaskedImageModeling(BeitConfig(**_MASKED, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 32, 32)
    state = {checkpoint_key(key): value for key, value in oracle.state_dict().items()}
    state.setdefault("beit.position_bias.relative_position_index", model.beit.position_bias.position_index())
    model.load_state_dict(state, strict=True)
    mask = torch.arange(32).reshape(2, 16) % 3 == 0
    for selected in (None, mask):
        expected = oracle(pixels, bool_masked_pos=selected)
        actual = model(pixels, bool_masked_pos=selected)
        torch.testing.assert_close(actual.logits, expected.logits)
    with pytest.raises(ValueError, match="one boolean"):
        model(pixels, bool_masked_pos=mask[:1])
    with pytest.raises(ValueError, match="one boolean"):
        model(pixels, bool_masked_pos=mask.long())


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_masked_beit_reload(tmp_path, method):
    model = BeitForMaskedImageModeling(BeitConfig(**_MASKED)).eval()
    state = model.state_dict()
    state["beit.embeddings.mask_token"] = state.pop("beit.embedder.mask_token")
    state["beit.encoder.relative_position_bias.relative_position_bias_table"] = state.pop(
        "beit.position_bias.relative_position_bias"
    )
    model.save(tmp_path, state_dict=state)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"size": 32}))
    options = {
        "backend": BACKEND.TORCH,
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "hub": HubConfig(offline=True),
    }
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [
        {"pixel_values": torch.randn(1, 3, 32, 32), "bool_masked_pos": torch.arange(16)[None] % 3 == i}
        for i in range(3)
    ]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapped.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"beit.encoder.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
        for name in ("beit.embedder.mask_token", "beit.position_bias.relative_position_bias", "lm_head.weight"):
            torch.testing.assert_close(checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0)
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(**rows[0]).logits, wrapped(**rows[0]).logits, atol=0, rtol=0)


_FEATURES = {
    **_TINY,
    "architectures": ["BeitModel"],
    "num_hidden_layers": 2,
    "image_size": 32,
    "segmentation_indices": [1, 2],
}


@torch.inference_mode()
def test_beit_features_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    oracle = reference.BeitModel(reference.BeitConfig(**_FEATURES, attn_implementation="eager")).eval()
    config = BeitConfig(**_FEATURES, attn_implementation="eager")
    assert select_model_definition("beit", config) is BeitFeaturesQModel
    assert local_model_loader_for_config(config.to_dict()) is BeitFeaturesQModel.loader
    model = BeitModel(config).eval()
    state = {checkpoint_key(key): value for key, value in oracle.state_dict().items()}
    state.update({k: v for k, v in model.state_dict().items() if k.endswith(".relative_position_index")})
    model.load_state_dict(state, strict=True)
    pixels = torch.randn(2, 3, 32, 32)
    expected = oracle(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_beit_features_from_classifier(tmp_path, method):
    model = BeitForImageClassification(BeitConfig(**{**_FEATURES, "architectures": ["BeitForImageClassification"]}))
    model.save(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "architectures": ["BeitModel"]}))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"size": 32}))
    options = {
        "backend": BACKEND.TORCH,
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "hub": HubConfig(offline=True),
    }
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [{"pixel_values": torch.randn(1, 3, 32, 32)} for _ in range(3)]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapped.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as checkpoint:
        assert not any(name.startswith("classifier.") for name in checkpoint.keys())
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"beit.encoder.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        expected = wrapped(**rows[0])
        actual = loaded(**rows[0])
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
