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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.glpn import GLPNQModel, glpn_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.glpn.checkpoint import checkpoint_key
from gptqmodel.models.ports.glpn.configuration import GLPNConfig
from gptqmodel.models.ports.glpn.modeling import GLPNForDepthEstimation, GLPNModel
from gptqmodel.models.ports.native.auto import NativeForDepthEstimation, NativeModel, NativeProcessor
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "glpn"
_TINY = {"hidden_sizes": [8, 16, 32, 64], "num_attention_heads": [1, 2, 4, 4], "depths": [1, 1, 1, 2],
         "decoder_hidden_size": 8, "max_depth": 17}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_glpn_architecture_selection():
    assert glpn_definition(None) is GLPNQModel
    with pytest.raises(ValueError, match="Unsupported GLPN architecture"):
        glpn_definition(["GLPNModel", "GLPNForDepthEstimation"])


def test_glpn_kitti_inventory():
    config = GLPNConfig.load(_RELEASE)
    with torch.device("meta"):
        model = GLPNForDepthEstimation(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == 972
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest()
    assert digest == "ac92fb57d08210d80b1d42b17cd0febb4b267d6862cebe81320e96369f0d83b2"
    plan = ModulePlan.from_tree(GLPNQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in paths)
        assert GLPNQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
@pytest.mark.parametrize("features", [False, True])
def test_rectangular_depth_and_feature_maps(features):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle_class = reference.GLPNModel if features else reference.GLPNForDepthEstimation
        model_class = GLPNModel if features else GLPNForDepthEstimation
        oracle = oracle_class(
            reference.GLPNConfig(**_TINY, attn_implementation="eager"),
        ).eval()
        model = model_class(GLPNConfig(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 64, 96)
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    if features:
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
        model.config.output_hidden_states = True
        torch.testing.assert_close(model(pixels).hidden_states, expected.hidden_states)
        assert model(pixels, output_hidden_states=False).hidden_states is None
    else:
        torch.testing.assert_close(result.predicted_depth, expected.predicted_depth)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("features", [False, True])
def test_glpn_native_and_packed(tmp_path, method, features):
    folder = "vision/depth"
    source = tmp_path / folder
    source.mkdir(parents=True)
    processor = json.loads((_RELEASE / "preprocessor_config.json").read_text())
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = GLPNForDepthEstimation(GLPNConfig(**_TINY)).eval()
    state = model.state_dict()
    for original, owner in (
        ("glpn.encoder.block.3.0.attention.self.query.weight", "encoder.stages.3.layers.0.self_attn.q.weight"),
        ("glpn.encoder.block.0.0.attention.self.sr.weight", "encoder.stages.0.layers.0.self_attn.reduction.weight"),
        ("decoder.stages.1.fusion.convolutional_layer1.0.weight", "decoder.stages.1.fusion.0.0.weight"),
        ("head.head.0.weight", "depth_head.0.weight"),
    ):
        state[original] = state.pop(owner)
    model.save(source, state_dict=state)
    if features:
        path = source / "config.json"
        config = json.loads(path.read_text())
        config["architectures"] = ["GLPNModel"]
        path.write_text(json.dumps(config))
    native_class = NativeModel if features else NativeForDepthEstimation
    native = native_class.load(tmp_path, subfolder=folder, local_files_only=True)
    expected = {k: v for k, v in model.state_dict().items() if not features or k.startswith("encoder.")}
    torch.testing.assert_close(native.state_dict(), expected, atol=0, rtol=0)
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": SDPAttn()}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
    rows = [wrapped.processor(Image.new("RGB", (84, 52), color)) for color in ("red", "gray", "cyan")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"encoder.stages.3.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
        if features:
            assert all(key.startswith("encoder.") for key in checkpoint.keys())
        retained = "encoder.stages.3.norm.weight" if features else "depth_head.0.weight"
        for name in ("encoder.stages.3.layers.0.mlp.depthwise.weight", retained):
            torch.testing.assert_close(checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0)
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        if features:
            assert isinstance(loaded.model, GLPNModel)
            output = loaded(**batch, output_hidden_states=True)
            assert output.last_hidden_state.shape == (1, 64, 1, 2)
            torch.testing.assert_close(output.last_hidden_state, output.hidden_states[-1])
            expected = wrapped(**batch, output_hidden_states=True)
            torch.testing.assert_close(output.hidden_states, expected.hidden_states, atol=0, rtol=0)
            return
        output = loaded(**batch)
        torch.testing.assert_close(output.predicted_depth, wrapped(**batch).predicted_depth, atol=0, rtol=0)
    assert output.predicted_depth.shape == (1, 32, 64)
    resized = loaded.processor.post_process_depth_estimation(output, [(45, 74)])
    assert resized[0]["predicted_depth"].shape == (45, 74)


def test_glpn_resize_and_restore():
    processor = NativeProcessor.load(_RELEASE, local_files_only=True)
    image = Image.new("RGB", (121, 77), (153, 91, 33))
    pixels = processor(image).pixel_values
    assert pixels.shape == (1, 3, 64, 96)
    torch.testing.assert_close(pixels[0, :, 0, 0], torch.tensor([153, 91, 33]) / 255)
    with pytest.raises(ValueError, match="size_divisor"):
        processor(Image.new("RGB", (31, 80)))
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    oracle = reference.GLPNImageProcessor.from_pretrained(_RELEASE, local_files_only=True)
    torch.testing.assert_close(pixels, oracle(image, return_tensors="pt").pixel_values, rtol=0, atol=0)
