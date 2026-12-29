# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.beit import BeitQModel, BeitSegmentationQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.beit.checkpoint import checkpoint_key
from gptqmodel.models.ports.beit.configuration import BeitConfig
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
    quant = method(bits=4, group_size=32, device="cpu", offload_to_disk=method is GPTQConfig, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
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
    loaded = GPTQModel.load(packed, device="cpu", hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = loaded(**batch)
        torch.testing.assert_close(output.logits, wrapped(**batch).logits, atol=0, rtol=0)
    masks = loaded.processor.post_process_semantic_segmentation(output, [(45, 74)])
    assert masks[0].shape == (45, 74)
