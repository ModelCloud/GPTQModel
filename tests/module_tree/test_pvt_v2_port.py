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
from gptqmodel.capabilities import FEATURE
from gptqmodel.models.definitions.pvt_v2 import PvtV2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.pvt_v2.checkpoint import checkpoint_key
from gptqmodel.models.ports.pvt_v2.configuration import PvtV2Config
from gptqmodel.models.ports.pvt_v2.modeling import PvtV2Backbone, PvtV2ForImageClassification, PvtV2Model
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "pvt_v2"
_TINY = {"hidden_sizes": [8, 16, 32, 64], "num_attention_heads": [1, 2, 4, 4], "depths": [1, 1, 1, 2],
             "num_labels": 5}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_pvt_v2_b0_inventory():
    config = PvtV2Config.load(_RELEASE)
    with torch.device("meta"):
        model = PvtV2ForImageClassification(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == 194
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest()
    assert digest == "071ec6d06c241d33bc0f50aa9ce58805fee3aeb6692c41ac7eece9ed9e5a83e8"
    plan = ModulePlan.from_tree(PvtV2QModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in paths)
        assert PvtV2QModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_rectangular_classification_and_feature_maps():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle = reference.PvtV2ForImageClassification(
            reference.PvtV2Config(**_TINY, attn_implementation="eager"),
        ).eval()
        model = PvtV2ForImageClassification(PvtV2Config(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 61, 95)
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    torch.testing.assert_close(result.logits, expected.logits)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])


@torch.inference_mode()
def test_pvt_v2_encoder_keys_and_features():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    oracle = reference.PvtV2Model(reference.PvtV2Config(**_TINY, attn_implementation="eager")).eval()
    model = PvtV2Model(PvtV2Config(**_TINY)).eval()
    model.load_state_dict({checkpoint_key(key): value for key, value in oracle.state_dict().items()}, strict=True)
    pixels = torch.randn(2, 3, 61, 95)
    expected = oracle(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)


@torch.inference_mode()
def test_pvt_v2_backbone_stage_selection():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(_TINY, out_features=["stage1", "stage3"])
    oracle = reference.PvtV2Backbone(reference.PvtV2Config(**options, attn_implementation="eager")).eval()
    model = PvtV2Backbone(PvtV2Config(**options)).eval()
    model.load_state_dict({checkpoint_key(key): value for key, value in oracle.state_dict().items()})
    pixels = torch.randn(2, 3, 61, 95)
    expected = oracle(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.feature_maps, expected.feature_maps)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    assert model(pixels).hidden_states is None


@pytest.mark.parametrize("model_cls", [PvtV2ForImageClassification, PvtV2Model, PvtV2Backbone])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_pvt_v2_native_and_packed_outputs(tmp_path, method, model_cls):
    features = model_cls is not PvtV2ForImageClassification
    folder = "vision/classification"
    source = tmp_path / folder
    source.mkdir(parents=True)
    processor = json.loads((_RELEASE / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 64, "width": 64}
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = PvtV2ForImageClassification(PvtV2Config(**_TINY)).eval()
    state = model.state_dict()
    for original, owner in (
        ("pvt_v2.encoder.layers.3.blocks.0.attention.query.weight", "encoder.stages.3.layers.0.self_attn.q.weight"),
        ("pvt_v2.encoder.layers.0.blocks.0.attention.spatial_reduction.weight", "encoder.stages.0.layers.0.self_attn.reduction.weight"),
        ("pvt_v2.encoder.layers.1.patch_embedding.proj.weight", "encoder.stages.1.patch_embedding.weight"),
    ):
        state[original] = state.pop(owner)
    model.save(source, state_dict=state)
    native = PvtV2ForImageClassification.load(tmp_path, subfolder=folder, local_files_only=True)
    torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    if features:
        config_path = source / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = [model_cls.__name__]
        if model_cls is PvtV2Backbone:
            config["out_indices"] = [0, -1]
        config_path.write_text(json.dumps(config))
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn()}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
    if features:
        assert type(wrapped.model) is model_cls
        assert not hasattr(wrapped.model, "classifier")
    rows = [wrapped.processor(Image.new("RGB", (84, 52), color)) for color in ("red", "gray", "cyan")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"encoder.stages.3.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
        if features:
            assert "classifier.weight" not in checkpoint.keys()
        head = "encoder.stages.3.norm.weight" if features else "classifier.weight"
        for name in ("encoder.stages.3.layers.0.mlp.depthwise.weight", head):
            torch.testing.assert_close(checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0)
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = loaded(**batch)
        if model_cls is PvtV2Backbone:
            assert type(loaded.model) is model_cls
            assert [grid.shape[-2:] for grid in output.feature_maps] == [(16, 16), (2, 2)]
            torch.testing.assert_close(output.feature_maps, wrapped(**batch).feature_maps, atol=0, rtol=0)
            return
        key = "last_hidden_state" if features else "logits"
        torch.testing.assert_close(output[key], wrapped(**batch)[key], atol=0, rtol=0)
    assert output[key].shape == ((1, _TINY["hidden_sizes"][-1], 2, 2) if features else (1, 5))


@pytest.mark.parametrize("kwargs", [{"linear_attention": True}, {"qkv_bias": False}])
def test_pvt_v2_unsupported_attention(kwargs):
    with pytest.raises(ValueError, match="spatial reduction"):
        PvtV2Config(**kwargs)


def test_pvt_v2_defaults_to_eager_and_rejects_sdpa():
    with torch.device("meta"):
        model = PvtV2ForImageClassification(PvtV2Config(**_TINY))
    assert FEATURE.ATTN_SDPA not in model.attn_features
    assert model.config.resolved_attn == "eager"
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        PvtV2ForImageClassification(
            PvtV2Config(**_TINY, attn_implementation="sdpa")
        )
