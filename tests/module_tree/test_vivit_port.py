# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.vivit import VivitQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vivit.checkpoint import checkpoint_key
from gptqmodel.models.ports.vivit.configuration import VivitConfig
from gptqmodel.models.ports.vivit.modeling import VivitForVideoClassification, VivitModel
from gptqmodel.models.ports.vivit.processing import VivitImageProcessor
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "num_frames": 4,
    "tubelet_size": [2, 4, 4],
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_labels": 5,
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_vivit_released_projection_plan():
    config = VivitConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vivit")
    with torch.device("meta"):
        model = VivitForVideoClassification(config)
    assert len(model.state_dict()) == 200
    assert model.classifier.weight.shape == (400, 768)
    plan = ModulePlan.from_tree(VivitQModel.module_tree)
    for layer in model.vivit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}


@pytest.mark.parametrize("features", [False, True])
@torch.inference_mode()
def test_vivit_matches_reference(features):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        if features:
            reference = oracle.VivitModel(oracle.VivitConfig(**opts), add_pooling_layer=False).eval()
        else:
            reference = oracle.VivitForVideoClassification(oracle.VivitConfig(**opts)).eval()
    native = (VivitModel if features else VivitForVideoClassification)(VivitConfig(**opts)).eval()
    weights = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("last_hidden_state" if features else "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="frame count"):
        native(pixels[:, :-1])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("features", [False, True])
def test_vivit_nested_checkpoint_and_packed_reload(tmp_path, recipe, features):
    source = tmp_path / "variants/base"
    dense = VivitForVideoClassification(VivitConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    state["vivit.encoder.layer.0.attention.attention.query.weight"] = state.pop(
        "vivit.encoder.layers.0.self_attn.q.weight"
    )
    dense.save(source, state_dict=state, save_original_format=False)
    direct = VivitForVideoClassification.load(source, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(direct.state_dict(), dense.state_dict(), rtol=0, atol=0)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    if features:
        config = source / "config.json"
        data = json.loads(config.read_text())
        data["architectures"] = ["VivitModel"]
        config.write_text(json.dumps(data))
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    clips = torch.randint(0, 256, (5, 4, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in clips[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vivit.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if features and key.startswith("classifier."):
                assert key not in tensors.keys()
                continue
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(clips[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 4, 3, 16, 16)
    with torch.inference_mode():
        field = "last_hidden_state" if features else "logits"
        output = packed(**inputs)
        if features:
            assert output.last_hidden_state.shape == (1, 33, 32)
            assert set(output.keys()) == {"last_hidden_state"}
        torch.testing.assert_close(output[field], working(**inputs)[field], atol=0, rtol=0)


def test_vivit_offset_precedes_normalization():
    processor = VivitImageProcessor(do_resize=False, do_center_crop=False)
    clip = torch.tensor([0, 255], dtype=torch.uint8).view(2, 1, 1, 1).expand(2, 3, 6, 6)
    output = processor(clip).pixel_values
    torch.testing.assert_close(output[0, :, 0, 0, 0], torch.tensor([-3.0, 1.0]))


def test_vivit_requires_whole_tubelets():
    with pytest.raises(ValueError, match="complete spatiotemporal"):
        VivitConfig(num_frames=5, tubelet_size=[2, 16, 16])


def test_vivit_offset_override_is_local(tmp_path):
    processor = VivitImageProcessor(do_resize=False, do_center_crop=False, offset=False)
    processor.save(tmp_path)
    loaded = VivitImageProcessor.load(tmp_path)
    clip = torch.tensor([0, 255], dtype=torch.uint8).view(2, 1, 1, 1).expand(2, 3, 6, 6)
    for options, expected in [({}, [-1., 3.]), ({"offset": True}, [-3., 1.]), ({}, [-1., 3.])]:
        output = loaded(clip, **options).pixel_values
        torch.testing.assert_close(output[0, :, 0, 0, 0], torch.tensor(expected))
