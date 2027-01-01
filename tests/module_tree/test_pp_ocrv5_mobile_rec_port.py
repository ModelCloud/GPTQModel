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
)
from gptqmodel.capabilities import FEATURE
from gptqmodel.models.definitions.pp_ocrv5_mobile_rec import PPOCRV5MobileRecQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForTextRecognition, NativeProcessor
from gptqmodel.models.ports.pp_ocrv5_mobile_rec.checkpoint import checkpoint_key
from gptqmodel.models.ports.pp_ocrv5_mobile_rec.configuration import PPOCRV5MobileRecConfig
from gptqmodel.models.ports.pp_ocrv5_mobile_rec.modeling import (
    PPOCRV5MobileRecForTextRecognition,
    PPOCRV5MobileRecOutput,
    SVTRAttn,
)
from gptqmodel.models.ports.pp_ocrv5_mobile_rec.processing import PPOCRV5MobileRecImageProcessor


_CHARACTERS = ["blank", "一", "字", " ", "\u3000", "ø"]
_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def _released_backbone_config():
    return {
        "scale": 0.125,
        "divisor": 8,
        "conv_symmetric_num": 1,
        "block_configs": [
            [[3, 16, 32, 1, False]],
            [[3, 32, 64, 1, False], [3, 64, 64, 1, False]],
            [[3, 64, 128, [2, 1], False], [3, 128, 128, 1, False]],
            [[3, 128, 256, [1, 2], False], [5, 256, 256, 1, False], [5, 256, 256, 1, False],
             [5, 256, 256, 1, False], [5, 256, 256, 1, False]],
            [[5, 256, 512, [2, 1], True], [5, 512, 512, 1, True],
             [5, 512, 512, [2, 1], False], [5, 512, 512, 1, False]],
        ],
    }


def test_released_inventory_and_plain_awq_plan():
    with torch.device("meta"):
        model = PPOCRV5MobileRecForTextRecognition(PPOCRV5MobileRecConfig())
    inventory = {key: list(tensor.shape) for key, tensor in model.state_dict().items()
                 if not key.endswith(".num_batches_tracked")}
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(model.state_dict()) == 1035
    assert len(inventory) == 884
    assert digest == "0fd6e1825359903a69a591c00a906f984697218fa32631da52edc7dcb9b00218"
    assert inventory["ctc_head.weight"] == [18385, 120]
    assert inventory["encoder.layers.0.self_attn.fused_qkv.weight"] == [360, 120]

    plan = ModulePlan.from_tree(PPOCRV5MobileRecQModel.module_tree)
    wrapper = object.__new__(PPOCRV5MobileRecQModel)
    for layer in model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert all(plan.find(owner) is not None for owner in owners)
        assert {owner for owner in owners if plan.find(owner).quantize} == _PROJECTIONS
        assert all("!" in plan.find(owner).flags for owner in owners - _PROJECTIONS)
        assert wrapper.awq_fold_declarations(layer) == []
    assert plan.find("encoder.layers.0.self_attn.out.extra") is None
    assert plan.find("ctc_head") is None


def test_svtr_attention_dispatches_sdpa_without_dense_weights():
    options = {"hidden_size": 24, "num_attention_heads": 4, "depth": 1, "head_out_channels": 6}
    default = PPOCRV5MobileRecForTextRecognition(
        PPOCRV5MobileRecConfig(**options, backbone_config=_released_backbone_config())
    )
    assert FEATURE.ATTN_SDPA in default.attn_features
    assert default.config.resolved_attn == "sdpa"

    eager_config = PPOCRV5MobileRecConfig(attn_implementation="eager", **options)
    sdpa_config = PPOCRV5MobileRecConfig(attn_implementation="sdpa", **options)
    eager = SVTRAttn(eager_config).eval()
    sdpa = SVTRAttn(sdpa_config).eval()
    sdpa.load_state_dict(eager.state_dict(), strict=True)
    state = torch.randn(2, 17, 24, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        eager_output, eager_weights = eager(state)
        sdpa_output, sdpa_weights = sdpa(state)
    assert eager.is_causal is False
    assert sdpa.is_causal is False
    assert eager_weights.shape == (2, 4, 17, 17)
    assert sdpa_weights is None
    torch.testing.assert_close(sdpa_output, eager_output, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_attention_backend_matches_reference(implementation, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    options = {"hidden_size": 24, "num_attention_heads": 4, "depth": 1, "head_out_channels": 6}
    backbone_config = _released_backbone_config()
    reference_config = transformers.PPOCRV5MobileRecConfig(
        **options,
        backbone_config={"model_type": "pp_lcnet_v3", **backbone_config},
        **({"attn_implementation": "eager"} if implementation == "eager" else {}),
    )
    reference = transformers.PPOCRV5MobileRecForTextRecognition(reference_config).eval().to(dtype)
    native = PPOCRV5MobileRecForTextRecognition(
        PPOCRV5MobileRecConfig(
            attn_implementation=implementation, **options, backbone_config=_released_backbone_config()
        )
    ).eval().to(dtype)
    native.load_state_dict(
        {checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}, strict=True
    )
    assert reference_config._attn_implementation == implementation
    assert native.config.resolved_attn == implementation
    pixels = torch.randn(2, 3, 48, 64, generator=torch.Generator().manual_seed(1)).to(dtype)
    with torch.inference_mode():
        expected = reference(pixel_values=pixels, output_hidden_states=True)
        actual = native(pixel_values=pixels, output_hidden_states=True)
    tolerance = {torch.float32: 1e-6, torch.float16: 1e-4, torch.bfloat16: 2e-4}[dtype]
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=tolerance, rtol=tolerance)
    for actual_states, expected_states in (
        (actual.hidden_states, expected.hidden_states),
        (actual.head_hidden_states, expected.head_hidden_states),
    ):
        assert len(actual_states) == len(expected_states)
        for actual_state, expected_state in zip(actual_states, expected_states, strict=True):
            torch.testing.assert_close(actual_state, expected_state, atol=tolerance, rtol=tolerance)


def _predictions():
    ids = torch.tensor([[3, 1, 1, 0, 1, 4, 0, 4, 3], [0] * 9])
    probabilities = torch.zeros(2, 9, len(_CHARACTERS))
    scores = torch.arange(9, dtype=torch.float32) / 18 + 0.5
    probabilities.scatter_(2, ids.unsqueeze(-1), scores.expand(2, -1).unsqueeze(-1))
    return PPOCRV5MobileRecOutput(last_hidden_state=probabilities)


def test_ctc_spacing_and_confidence_after_processor_round_trip(tmp_path):
    processor = PPOCRV5MobileRecImageProcessor(character_list=_CHARACTERS)
    prediction = _predictions()
    processor.save(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["preprocessor_config.json"]
    assert json.loads((tmp_path / "preprocessor_config.json").read_text())["character_list"] == _CHARACTERS
    restored = PPOCRV5MobileRecImageProcessor.load(tmp_path, local_files_only=True)
    for provider in (processor, restored):
        text, blank = provider.post_process_text_recognition(prediction)
        assert text["text"] == " 一一\u3000\u3000 "
        assert text["score"] == pytest.approx(0.5 + (0 + 1 + 4 + 5 + 7 + 8) / (6 * 18))
        assert blank["text"] == ""
        assert torch.isnan(torch.tensor(blank["score"]))


def test_paddle_resize_normalized_padding_and_width_limit():
    processor = PPOCRV5MobileRecImageProcessor(max_image_width=410)
    portrait = Image.new("L", (5, 25), color=255)
    wider = Image.new("RGB", (38, 12), color=(0, 127, 255))
    result = processor([portrait, wider], return_tensors="pt").pixel_values
    assert result.shape == (2, 3, 48, 320)
    torch.testing.assert_close(result[0, :, :, :152], torch.ones((3, 48, 152)))
    assert not result[:, :, :, 152:].count_nonzero()
    # A wider absolute source sets the batch shape even when another image has a larger aspect ratio.
    panoramic = Image.new("RGB", (41, 3), "black")
    absolute_widest = Image.new("RGB", (46, 23), "white")
    compact = processor([panoramic, absolute_widest], return_tensors="pt").pixel_values
    assert compact.shape[-1] == 320
    assert not compact[..., 96:].count_nonzero()
    assert processor(panoramic, return_tensors="pt").pixel_values.shape[-1] == 410


def _fixture(dst: Path, characters):
    config = PPOCRV5MobileRecConfig(
        hidden_size=24, num_attention_heads=4, depth=1, head_out_channels=len(characters),
        backbone_config={"scale": 0.125, "divisor": 8, "conv_symmetric_num": 1},
    )
    model = PPOCRV5MobileRecForTextRecognition(config).eval()
    state = model.state_dict()
    legacy = {
        "model.backbone.encoder.convolution.convolution.weight": "feature_extractor.stem.conv.weight",
        "model.backbone.encoder.blocks.0.layers.0.depthwise_convolution.lab.scale":
            "feature_extractor.stages.0.0.depthwise.affine.scale",
        "model.backbone.encoder.blocks.4.layers.0.squeeze_excitation_module.convolutions.2.bias":
            "feature_extractor.stages.4.0.squeeze.expand.bias",
        "head.encoder.svtr_block.0.self_attn.qkv.weight": "encoder.layers.0.self_attn.fused_qkv.weight",
        "head.encoder.conv_block.0.normalization.running_var": "encoder.conv_block.0.norm.running_var",
        "head.head.bias": "ctc_head.bias",
    }
    for source, target in legacy.items():
        assert checkpoint_key(source) == target
        state[source] = state.pop(target)
    model.save(dst, state_dict=state)
    (dst / "processor_config.json").write_text(json.dumps({
        "image_processor": {"character_list": characters, "max_image_width": 512},
    }))
    return model


@torch.inference_mode()
def test_nested_checkpoint_uses_its_own_character_assets(tmp_path):
    _fixture(tmp_path, ["blank", "A", "B", "C", "D", "E"])
    subfolder = "variants/mobile"
    selected = tmp_path / subfolder
    source = _fixture(selected, _CHARACTERS)
    options = {"subfolder": subfolder, "local_files_only": True}
    processor = NativeProcessor.load(tmp_path, **options)
    assert processor.image_processor.character_list == _CHARACTERS
    assert NativeProcessor.load(tmp_path, local_files_only=True).image_processor.character_list[1] == "A"
    dense = NativeForTextRecognition.load(tmp_path, dtype=torch.float32, **options).eval()
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), hub=HubConfig(subfolder=subfolder, offline=True))
    assert wrapper.processor.image_processor.character_list == _CHARACTERS
    assert wrapper.tokenizer is None
    pixels = processor(Image.new("RGB", (30, 18), "white"), return_tensors="pt").pixel_values
    expected = source(pixel_values=pixels, output_hidden_states=True)
    actual = dense(pixel_values=pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
    assert len(actual.hidden_states) == 6
    assert len(actual.head_hidden_states) == 2
    torch.testing.assert_close(wrapper(pixel_values=pixels).last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)


@pytest.mark.parametrize("quant_config", [GPTQConfig, AWQConfig])
def test_pixel_calibration_packs_only_svtr_and_saves_character_assets(tmp_path, quant_config):
    source = tmp_path / "source"
    dense = _fixture(source, _CHARACTERS)
    quant = quant_config(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'hub': HubConfig(offline=True)}
    working = GPTQModel.load(source, quantization=quant, **options)
    geometry = {"height": 48, "width": 96}
    rows = []
    for text in ("Ship 14", "Street", "A B 19"):
        image = Image.new("RGB", (41, 17), "white")
        ImageDraw.Draw(image).text((1, 2), text, fill="black")
        rows.append(working.processor(image, size=geometry, pad_size=geometry))
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    destination = tmp_path / "packed"
    working.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as checkpoint:
        assert {key for key in checkpoint.keys() if key.endswith(".qweight")} == {
            f"encoder.layers.0.{name}.qweight" for name in _PROJECTIONS
        }
        for key in (
            "feature_extractor.stem.conv.weight", "encoder.conv_block.0.conv.weight",
            "encoder.layers.0.input_layernorm.weight", "encoder.layers.0.pre_mlp_layernorm.bias", "ctc_head.weight",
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
