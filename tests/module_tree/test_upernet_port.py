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
from gptqmodel.models.definitions.upernet import UperNetQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForSemanticSegmentation
from gptqmodel.models.ports.upernet.checkpoint import checkpoint_key
from gptqmodel.models.ports.upernet.configuration import UperNetConfig
from gptqmodel.models.ports.upernet.modeling import UperNetForSemanticSegmentation
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "upernet"
_TINY = {
    "backbone_config": {
        "model_type": "convnext",
        "hidden_sizes": [32, 32, 64, 64],
        "out_features": ["stage1", "stage2", "stage3", "stage4"],
    },
    "hidden_size": 16,
    "auxiliary_channels": 8,
    "auxiliary_in_channels": 64,
    "num_labels": 5,
}
_TARGETS = {"mlp.up", "mlp.down"}


def test_upernet_inventory():
    config = UperNetConfig.load(_RELEASE)
    with torch.device("meta"):
        model = UperNetForSemanticSegmentation(config)
    layout = sorted((name, list(value.shape)) for name, value in model.state_dict().items())
    assert len(layout) == 268
    # Mapped name and shape digest of the ConvNeXt Tiny ADE20K release.
    digest = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
    assert digest == "f1230b196d11217300feb157815d571553344cdcef7a55465278a93ed48ab859"
    plan = ModulePlan.from_tree(UperNetQModel.module_tree)
    assert len(model.backbone.encoder.layers) == 18
    for layer in model.backbone.encoder.layers:
        targets = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert targets == _TARGETS
        assert all(plan.find(name).quantize for name in targets)
        assert UperNetQModel.awq_fold_declarations(None, layer) == []
    with pytest.raises(ValueError, match="ConvNeXt Tiny"):
        UperNetConfig(backbone_config={"model_type": "swin"})
    with pytest.raises(ValueError, match="all four"):
        UperNetConfig(backbone_config={"model_type": "convnext", "out_features": ["stage4"]})


@torch.inference_mode()
def test_rectangular_segmentation_and_feature_maps():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle = reference.UperNetForSemanticSegmentation(
            reference.UperNetConfig(**_TINY, attn_implementation="eager"),
        ).eval()
        model = UperNetForSemanticSegmentation(UperNetConfig(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 61, 95)
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    torch.testing.assert_close(result.logits, expected.logits)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_upernet_native_and_packed_masks(tmp_path, method):
    folder = "vision/segments"
    source = tmp_path / folder
    source.mkdir(parents=True)
    processor = json.loads((_RELEASE / "preprocessor_config.json").read_text())
    processor["size"] = 64
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = UperNetForSemanticSegmentation(UperNetConfig(**_TINY)).eval()
    state = model.state_dict()
    for original, owner in (
        ("backbone.encoder.stages.2.layers.1.pwconv1.weight", "backbone.encoder.layers.7.mlp.up.weight"),
        (
            "backbone.encoder.stages.3.downsampling_layer.1.bias",
            "backbone.encoder.layers.15.downsampling_layer.1.bias",
        ),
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
            f"backbone.encoder.layers.{index}.{leaf}.qweight" for index in range(18) for leaf in _TARGETS
        }
        for name in (
            "backbone.encoder.layers.6.dwconv.weight",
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
