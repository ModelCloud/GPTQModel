# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.pp_ocrv5_server_rec import PPOCRV5ServerRecQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForTextRecognition, NativeProcessor
from gptqmodel.models.ports.pp_ocrv5_server_rec.checkpoint import checkpoint_key
from gptqmodel.models.ports.pp_ocrv5_server_rec.configuration import PPOCRV5ServerRecConfig
from gptqmodel.models.ports.pp_ocrv5_server_rec.modeling import PPOCRV5ServerRecForTextRecognition


_RELEASED_CONFIG = Path(__file__).resolve().parent.parent / "fixtures/ports/pp_ocrv5_server_rec/config.json"
_CHARACTERS = ["blank", "一", "字", " ", "\u3000", "ø"]
_PROJECTIONS = ("self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down")
_TINY_CONFIG = {
    "hidden_size": 24, "num_attention_heads": 4, "depth": 1, "head_out_channels": len(_CHARACTERS),
    "backbone_config": {
        "model_type": "hgnet_v2",
        "stem_channels": [3, 8, 8],
        "stem_strides": [2, 1, 1, 1, 1],
        "stage_in_channels": [8, 16, 24, 32],
        "stage_mid_channels": [8, 8, 12, 16],
        "stage_out_channels": [16, 24, 32, 48],
        "stage_num_blocks": [1, 1, 2, 1],
        "stage_numb_of_layers": [2, 1, 2, 1],
        "use_learnable_affine_block": True,
        "out_features": ["stage1", "stage2", "stage3", "stage4"],
        "stage_downsample": [True, True, True, True],
        "stage_downsample_strides": [[2, 1], [1, 2], [2, 1], [2, 1]],
    },
}


def test_released_inventory_and_svtr_plan():
    config = PPOCRV5ServerRecConfig.from_dict(json.loads(_RELEASED_CONFIG.read_text()))
    with torch.device("meta"):
        model = PPOCRV5ServerRecForTextRecognition(config)
    inventory = {key: list(tensor.shape) for key, tensor in model.state_dict().items()
                 if not key.endswith(".num_batches_tracked")}
    # Compare against the released safetensors header after adapting checkpoint keys.
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(inventory) == 458
    assert digest == "2d377e7a678ec0ccc12089d604349546b66334694ffbb06f36864217d66f4b62"
    assert inventory["feature_extractor.stem.layers.2.conv.weight"] == [32, 16, 2, 2]
    assert inventory["ctc_head.weight"] == [18385, 120]

    plan = ModulePlan.from_tree(PPOCRV5ServerRecQModel.module_tree)
    wrapper = object.__new__(PPOCRV5ServerRecQModel)
    for layer in model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert all(plan.find(owner) is not None for owner in owners)
        assert {owner for owner in owners if plan.find(owner).quantize} == set(_PROJECTIONS)
        assert wrapper.awq_fold_declarations(layer) == []
    assert plan.find("ctc_head") is None


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.inference_mode()
def test_hgnet_stem_stages_and_svtr_match_reference(implementation):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    reference = transformers.PPOCRV5ServerRecForTextRecognition(
        transformers.PPOCRV5ServerRecConfig(
            **_TINY_CONFIG, **({"attn_implementation": "eager"} if implementation == "eager" else {})
        )
    ).eval()
    native = PPOCRV5ServerRecForTextRecognition(
        PPOCRV5ServerRecConfig(attn_implementation=implementation, **_TINY_CONFIG)
    ).eval()
    native.load_state_dict(
        {checkpoint_key(key): tensor for key, tensor in reference.state_dict().items()}, strict=True
    )
    pixels = torch.randn(2, 3, 48, 129, generator=torch.Generator().manual_seed(0))
    expected = reference(pixel_values=pixels, output_hidden_states=True)
    actual = native(pixel_values=pixels, output_hidden_states=True)
    assert actual.last_hidden_state.shape == (2, 16, len(_CHARACTERS))
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=1e-6, rtol=1e-6)
    for actual_states, expected_states in (
        (actual.hidden_states, expected.hidden_states),
        (actual.head_hidden_states, expected.head_hidden_states),
    ):
        for observed, target in zip(actual_states, expected_states, strict=True):
            torch.testing.assert_close(observed, target, atol=1e-6, rtol=1e-6)


def _fixture(destination, characters):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        model = PPOCRV5ServerRecForTextRecognition(PPOCRV5ServerRecConfig(**_TINY_CONFIG)).eval()
    state = model.state_dict()
    legacy = {
        "model.backbone.embedder.stem1.convolution.weight": "feature_extractor.stem.layers.0.conv.weight",
        "model.backbone.embedder.stem2a.lab.scale": "feature_extractor.stem.layers.1.affine.scale",
        "model.backbone.encoder.stages.2.blocks.1.layers.0.conv2.normalization.running_var":
            "feature_extractor.stages.2.blocks.1.layers.0.depthwise.norm.running_var",
        "head.encoder.svtr_block.0.self_attn.qkv.weight": "encoder.layers.0.self_attn.fused_qkv.weight",
        "head.head.bias": "ctc_head.bias",
    }
    for released, owner in legacy.items():
        assert checkpoint_key(released) == owner
        state[released] = state.pop(owner)
    model.save(destination, state_dict=state)
    (destination / "preprocessor_config.json").write_text(json.dumps({
        "character_list": characters, "max_image_width": 512,
    }))
    return model


@torch.inference_mode()
def test_nested_key_owners_and_processor_dispatch(tmp_path):
    _fixture(tmp_path, ["blank", "A", "B", "C", "D", "E"])
    folder = "variants/server"
    source = _fixture(tmp_path / folder, _CHARACTERS)
    selected = {"subfolder": folder, "local_files_only": True}
    processor = NativeProcessor.load(tmp_path, **selected)
    assert processor.image_processor.character_list == _CHARACTERS
    assert NativeProcessor.load(tmp_path, local_files_only=True).image_processor.character_list[1] == "A"
    direct = NativeForTextRecognition.load(tmp_path, dtype=torch.float32, **selected)
    wrapper = GPTQModel.load(
        tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), hub=HubConfig(subfolder=folder, offline=True), attn=SDPAttn(),
    )
    assert type(wrapper) is PPOCRV5ServerRecQModel
    assert type(direct) is PPOCRV5ServerRecForTextRecognition
    assert wrapper.processor.image_processor.character_list == _CHARACTERS
    assert wrapper.tokenizer is None
    batch = processor(Image.new("RGB", (31, 18), "white"), return_tensors="pt")
    expected = source(**batch).last_hidden_state
    torch.testing.assert_close(direct(**batch).last_hidden_state, expected, atol=0, rtol=0)
    torch.testing.assert_close(wrapper(**batch).last_hidden_state, expected, atol=0, rtol=0)


@pytest.mark.parametrize("quant_config", [GPTQConfig, AWQConfig])
def test_calibration_packs_svtr_and_preserves_dense_server_and_ctc_weights(tmp_path, quant_config):
    source = tmp_path / "source"
    dense = _fixture(source, _CHARACTERS)
    quant = quant_config(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'hub': HubConfig(offline=True), 'attn': SDPAttn()}
    working = GPTQModel.load(source, quantization=quant, **options)
    geometry = {"height": 48, "width": 96}
    rows = []
    # Each crop contributes 12 SVTR positions. Give the 48-channel MLP a
    # larger calibration set with different characters, widths and contrast.
    lines = ("Ship 14", "Street", "A B 19", "Gate 27", "Invoice 48", "Row W", "Coffee", "40% off")
    for index, text in enumerate(lines):
        background, foreground = ("white", "black") if index % 2 == 0 else ("black", "white")
        image = Image.new("RGB", (47 + 3 * index, 17 + index % 3), background)
        ImageDraw.Draw(image).text((1 + index % 4, 2), text, fill=foreground)
        rows.append(working.processor(image, size=geometry, pad_size=geometry))
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    destination = tmp_path / "packed"
    working.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as checkpoint:
        assert {key for key in checkpoint.keys() if key.endswith(".qweight")} == {
            f"encoder.layers.0.{name}.qweight" for name in _PROJECTIONS
        }
        for key in (
            "feature_extractor.stem.layers.0.conv.weight", "encoder.conv_block.0.conv.weight",
            "feature_extractor.stages.2.blocks.1.layers.0.depthwise.conv.weight", "ctc_head.weight",
        ):
            saved = checkpoint.get_tensor(key)
            torch.testing.assert_close(saved, dense.state_dict()[key].to(saved), atol=0, rtol=0)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **options)
    assert packed.processor.image_processor.character_list == _CHARACTERS
    assert packed.tokenizer is None
    with torch.inference_mode():
        before = working(**rows[0]).last_hidden_state
        after = packed(**rows[0]).last_hidden_state
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    assert torch.isfinite(after).all()
