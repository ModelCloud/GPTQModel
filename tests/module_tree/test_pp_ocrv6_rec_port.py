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
from gptqmodel.models.definitions.pp_ocrv6_rec import PPOCRV6SmallRecQModel, PPOCRV6TinyRecQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForTextRecognition, NativeProcessor
from gptqmodel.models.ports.pp_ocrv6_rec.checkpoint import checkpoint_key
from gptqmodel.models.ports.pp_ocrv6_rec.modeling import (
    PPOCRV6SmallRecForTextRecognition,
    PPOCRV6TinyRecForTextRecognition,
)
from gptqmodel.models.ports.pp_ocrv6_rec.processing import PPOCRV6SmallRecImageProcessor


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ports"
_SMALL = {
    "model": PPOCRV6SmallRecForTextRecognition,
    "wrapper": PPOCRV6SmallRecQModel,
    "count": 250,
    "digest": "0e20ddcc5912879f7b3bdcedc6436230b02f5224fc4130073de9f5669be7590e",
    "projections": {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"},
    "classifier_shape": [18710, 120],
    "released_keys": {
        "model.backbone.encoder.convolution.stem2a.convolution.weight": "feature_extractor.stem.branch_reduce.conv.weight",
        "head.encoder.conv_block.2.normalization.running_mean": "encoder.conv_block.2.norm.running_mean",
        "head.encoder.svtr_block.0.self_attn.qkv.weight": "encoder.layers.0.self_attn.fused_qkv.weight",
        "head.head.weight": "ctc_head.weight",
    },
}
_TINY = {
    "model": PPOCRV6TinyRecForTextRecognition,
    "wrapper": PPOCRV6TinyRecQModel,
    "count": 150,
    "digest": "82a8b2b8c5e55e43a1e9f3aa6e348e58f8dba64ae1a0930e4264db8720ab1e12",
    "projections": {"projection"},
    "classifier_shape": [6906, 80],
    "released_keys": {
        "model.backbone.encoder.convolution.conv2.normalization.running_var": "feature_extractor.stem.second.norm.running_var",
        "head.conv1.weight": "encoder.conv_block.0.conv.weight",
        "head.norm2.running_mean": "encoder.conv_block.1.norm.running_mean",
        "head.fc1.weight": "encoder.layers.0.projection.weight",
        "head.fc2.weight": "ctc_head.weight",
    },
}
_CASES = pytest.mark.parametrize("case", [_SMALL, _TINY], ids=["small", "tiny"])
_CHARS = ["blank", "字", "ø", " ", "\u3000", "A"]


@_CASES
def test_released_checkpoint_geometry_and_awq_plan(case):
    model_class = case["model"]
    config_class = model_class.config_class
    config = config_class.from_dict(json.loads((_FIXTURES / config_class.model_type / "config.json").read_text()))
    with torch.device("meta"):
        model = model_class(config)
    inventory = {key: list(tensor.shape) for key, tensor in model.state_dict().items()
                 if not key.endswith(".num_batches_tracked")}
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(inventory) == case["count"]
    assert digest == case["digest"]
    assert inventory["ctc_head.weight"] == case["classifier_shape"]

    wrapper = object.__new__(case["wrapper"])
    plan = ModulePlan.from_tree(wrapper.module_tree)
    for layer in model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert all(plan.find(owner) is not None for owner in owners)
        assert {owner for owner in owners if plan.find(owner).quantize} == case["projections"]
        assert all("!" in plan.find(owner).flags for owner in owners - case["projections"])
        assert wrapper.awq_fold_declarations(layer) == []
    assert plan.find("ctc_head") is None


def test_rgb_to_bgr_and_ctc_repeats_and_spacing():
    image = Image.new("RGB", (16, 8), color=(0, 127, 255))
    processor = PPOCRV6SmallRecImageProcessor(character_list=_CHARS)
    pixels = processor(image, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 48, 320)
    torch.testing.assert_close(pixels[0, :, 12, 0], torch.tensor([1.0, -1.0 / 255.0, -1.0]))
    assert not pixels[..., 96:].count_nonzero()

    ids = torch.tensor([[3, 1, 1, 0, 1, 4, 4, 2], [0] * 8])
    probabilities = torch.zeros(2, 8, len(_CHARS))
    frame_scores = torch.arange(8, dtype=torch.float32) / 16 + 0.5
    probabilities.scatter_(2, ids.unsqueeze(-1), frame_scores.expand(2, -1).unsqueeze(-1))
    dense_output = type("Output", (), {"last_hidden_state": probabilities})()
    text, blank = processor.post_process_text_recognition(dense_output)
    assert text["text"] == " 字字\u3000ø"
    assert text["score"] == pytest.approx(0.5 + (0 + 1 + 4 + 5 + 7) / 80)
    assert blank["text"] == ""
    assert torch.isnan(torch.tensor(blank["score"]))


def _fixture(path, case, characters):
    small = case is _SMALL
    width = 16
    blocks = [
        [[3, width, width, 1, True]],
        [[3, width, width, 1, False]],
        [[3, width, width, [2, 1], False]],
        [[3, width, width, [2, 1], False]],
    ]
    options = {"num_attention_heads": 4, "depth": 1} if small else {}
    config = case["model"].config_class(
        hidden_size=16, head_out_channels=len(characters), **options,
        backbone_config={
            "stem_type": "large" if small else "small",
            "stem_channels": [3, 8, width],
            "block_configs": blocks,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(84)
        model = case["model"](config).eval()
    state = model.state_dict()
    legacy = {
        **case["released_keys"],
        "model.backbone.encoder.blocks.0.blocks.0.token_squeeze_excitation.convolutions.2.bias":
            "feature_extractor.stages.0.0.squeeze.expand.bias",
        "model.backbone.encoder.blocks.1.blocks.0.token_conv.weight": "feature_extractor.stages.1.0.depthwise.weight",
        "model.backbone.encoder.blocks.2.blocks.0.token_conv.convolution.weight":
            "feature_extractor.stages.2.0.depthwise.conv.weight",
    }
    for release_name, native_name in legacy.items():
        assert checkpoint_key(release_name) == native_name
        state[release_name] = state.pop(native_name)
    model.save(path, state_dict=state)
    (path / "preprocessor_config.json").write_text(json.dumps({"character_list": characters}))
    return model


@_CASES
@torch.inference_mode()
def test_dense_auto_load_uses_nested_checkpoint_and_character_assets(tmp_path, case):
    _fixture(tmp_path, case, ["blank", "B", "C", "D", "E", "F"])
    subfolder = "recognition/native"
    source = _fixture(tmp_path / subfolder, case, _CHARS)
    options = {"local_files_only": True, "subfolder": subfolder}
    processor = NativeProcessor.load(tmp_path, **options)
    native = NativeForTextRecognition.load(tmp_path, dtype=torch.float32, **options).eval()
    assert type(native) is case["model"]
    assert processor.image_processor.character_list == _CHARS
    assert NativeProcessor.load(tmp_path, local_files_only=True).image_processor.character_list[1] == "B"
    attn = {"attn": SDPAttn()} if case is _SMALL else {}
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
                            hub=HubConfig(offline=True, subfolder=subfolder), **attn)
    assert wrapper.tokenizer is None
    assert wrapper.processor.image_processor.character_list == _CHARS

    pixels = processor(Image.new("RGB", (32, 16), "cornsilk")).pixel_values
    expected = source(pixel_values=pixels, output_hidden_states=True)
    actual = native(pixel_values=pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
    assert len(actual.hidden_states) == 5
    assert actual.last_hidden_state.shape == (1, 40, len(_CHARS))
    assert len(getattr(actual, "head_hidden_states", ())) == (2 if case is _SMALL else 0)
    torch.testing.assert_close(wrapper(pixel_values=pixels).last_hidden_state, expected.last_hidden_state)


@_CASES
@pytest.mark.parametrize("quant_config", [GPTQConfig, AWQConfig])
def test_quantization_packs_recognition_projections_and_reloads(tmp_path, case, quant_config):
    source = tmp_path / "source"
    dense = _fixture(source, case, _CHARS)
    quant = quant_config(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'hub': HubConfig(offline=True)}
    if case is _SMALL:
        options["attn"] = SDPAttn()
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
    packed_owners = {f"encoder.layers.0.{name}.qweight" for name in case["projections"]}
    with safe_open(destination / "model.safetensors", framework="pt") as checkpoint:
        assert {key for key in checkpoint.keys() if key.endswith(".qweight")} == packed_owners
        for key in ("feature_extractor.stages.1.0.depthwise.weight", "encoder.conv_block.0.conv.weight", "ctc_head.weight"):
            saved = checkpoint.get_tensor(key)
            torch.testing.assert_close(saved, dense.state_dict()[key].to(saved), atol=0, rtol=0)

    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **options)
    assert packed.processor.image_processor.character_list == _CHARS
    assert packed.tokenizer is None
    with torch.inference_mode():
        before = working(**rows[0]).last_hidden_state
        after = packed(**rows[0]).last_hidden_state
    torch.testing.assert_close(after, before, rtol=0, atol=0)
