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
from gptqmodel.models.definitions.pvt import PvtQModel, pvt_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.pvt.checkpoint import checkpoint_key
from gptqmodel.models.ports.pvt.configuration import PvtConfig
from gptqmodel.models.ports.pvt.modeling import PvtForImageClassification, PvtModel
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "pvt"
_TINY = {"hidden_sizes": [8, 16, 32, 64], "num_attention_heads": [1, 2, 4, 4], "depths": [1, 1, 1, 2],
         "num_labels": 5, "image_size": 64}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_pvt_tiny_inventory():
    config = PvtConfig.load(_RELEASE)
    with torch.device("meta"):
        model = PvtForImageClassification(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == 177
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest()
    assert digest == "6b5c1e1d72bcc6b0a2fbdc1c460172316f103e95f25da65905d4d73479173d75"
    with torch.device("meta"):
        features = PvtModel(config)
    feature_shapes = {name: list(value.shape) for name, value in features.state_dict().items()}
    assert hashlib.sha256(json.dumps(feature_shapes, sort_keys=True).encode()).hexdigest() == (
        "86972b593a7c1e1250be38c5b1772d628e041e865bd1f790cd05abc7d3613715"
    )
    assert pvt_definition(None) is PvtQModel
    with pytest.raises(ValueError, match="Unsupported PVT"):
        pvt_definition(["PvtModel", "PvtForImageClassification"])
    plan = ModulePlan.from_tree(PvtQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in paths)
        assert PvtQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
@pytest.mark.parametrize("model_class", [PvtForImageClassification, PvtModel])
def test_classification_and_token_states(model_class):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle = getattr(reference, model_class.__name__)(
            reference.PvtConfig(**_TINY, attn_implementation="eager"),
        ).eval()
        model = model_class(PvtConfig(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 64, 64)
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    if model_class is PvtModel:
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
        assert result.hidden_states[-1] is result.last_hidden_state
        assert result.last_hidden_state.shape == (2, 5, 64)
        torch.testing.assert_close(model(pixels, return_dict=False), (expected.last_hidden_state,))
    else:
        torch.testing.assert_close(result.logits, expected.logits)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])
    with pytest.raises(ValueError, match="configured image size"):
        model(pixels[:, :, :-1])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("features", [False, True])
def test_pvt_native_and_packed_outputs(tmp_path, method, features):
    folder = "vision/classification"
    source = tmp_path / folder
    source.mkdir(parents=True)
    processor = json.loads((_RELEASE / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 64, "width": 64}
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = PvtForImageClassification(PvtConfig(**_TINY)).eval()
    state = model.state_dict()
    for original, owner in (
        ("pvt.encoder.block.3.0.attention.self.query.weight", "encoder.stages.3.layers.0.self_attn.q.weight"),
        ("pvt.encoder.block.0.0.attention.self.sequence_reduction.weight", "encoder.stages.0.layers.0.self_attn.reduction.weight"),
        ("pvt.encoder.patch_embeddings.1.projection.weight", "encoder.stages.1.embedder.patch_embedding.weight"),
        ("pvt.encoder.patch_embeddings.3.cls_token", "encoder.stages.3.embedder.class_embedding"),
        ("pvt.encoder.patch_embeddings.3.position_embeddings", "encoder.stages.3.embedder.position_embedding"),
    ):
        state[original] = state.pop(owner)
    model.save(source, state_dict=state)
    native = PvtForImageClassification.load(tmp_path, subfolder=folder, local_files_only=True)
    torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    if features:
        config_path = source / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = ["PvtModel"]
        config_path.write_text(json.dumps(config))
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": SDPAttn()}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
    if features:
        assert isinstance(wrapped.model, PvtModel)
        assert not hasattr(wrapped.model, "classifier")
    rows = [wrapped.processor(Image.new("RGB", (84, 52), color)) for color in ("red", "gray", "cyan")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"encoder.stages.3.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
        dense = ["encoder.stages.3.embedder.class_embedding", "encoder.final_layernorm.weight"]
        if features:
            assert not any(name.startswith("classifier.") for name in checkpoint.keys())
        else:
            dense.append("classifier.weight")
        for name in dense:
            torch.testing.assert_close(checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0)
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = loaded(**batch)
        field = "last_hidden_state" if features else "logits"
        torch.testing.assert_close(output[field], wrapped(**batch)[field], atol=0, rtol=0)
    assert output[field].shape == ((1, 5, 64) if features else (1, 5))
    assert output[field].isfinite().all()


@pytest.mark.parametrize("kwargs", [{"image_size": 60}, {"patch_sizes": [7, 3, 3, 3]}])
def test_pvt_unsupported_geometry(kwargs):
    with pytest.raises(ValueError, match="PVT"):
        PvtConfig(**kwargs)
