# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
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
from gptqmodel.models.definitions.flava import FlavaMultimodalQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.flava.checkpoint import multimodal_checkpoint_key
from gptqmodel.models.ports.flava.configuration import FlavaConfig, FlavaMultimodalConfig
from gptqmodel.models.ports.flava.modeling import FlavaMultimodalModel
from gptqmodel.models.ports.native.auto import NativeConfig
from gptqmodel.weight_loader import safe_open

from .test_flava_port import _PROJECTIONS, _options


def test_flava_multimodal_released_plan():
    config = FlavaConfig.load(Path(__file__).parents[1] / "fixtures/ports/flava").multimodal_config
    with torch.device("meta"):
        model = FlavaMultimodalModel(config)
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    # Translated facebook/flava-full multimodal header.
    assert len(shapes) == 101
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "084e713b349b36dcb8af4dc01f88ebd8759404a01f4c7ffb334f342abe8525af"
    plan = ModulePlan.from_tree(FlavaMultimodalQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert FlavaMultimodalQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None


def test_flava_multimodal_attention_contract():
    options = _options()["multimodal_config"]
    model = FlavaMultimodalModel(FlavaMultimodalConfig(**options))
    assert model.config.resolved_attn == "eager"
    with pytest.raises(ValueError, match="does not support"):
        FlavaMultimodalModel(FlavaMultimodalConfig(**options, attn_implementation="sdpa"))
    with pytest.raises(ValueError, match="one mask value per encoded position"):
        model(hidden_states=torch.ones(1, 3, 32), attention_mask=torch.ones(1, 3))


@pytest.mark.parametrize("use_cls_token", [True, False])
@torch.no_grad()
def test_flava_multimodal_pooled_reference(use_cls_token):
    oracle = pytest.importorskip("transformers")
    options = _options()["multimodal_config"]
    options["use_cls_token"] = use_cls_token
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        reference = oracle.FlavaMultimodalModel(oracle.FlavaMultimodalConfig(**options, attn_implementation="eager")).eval()
        native = FlavaMultimodalModel(FlavaMultimodalConfig(**options)).eval()
    native.load_state_dict({multimodal_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    features = torch.randn(2, 4, 32, generator=torch.Generator().manual_seed(7))
    mask = torch.ones(2, 4 + int(use_cls_token), dtype=torch.long)
    mask[0, -1] = 0
    inputs = {"hidden_states": features, "attention_mask": mask}
    expected = reference(**inputs)
    result = native(**inputs)
    torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(result.pooler_output, expected.pooler_output)
    features[:, -1].neg_()
    changed = native(**inputs, return_dict=False)
    torch.testing.assert_close(result.pooler_output[0], changed[1][0], atol=0, rtol=0)
    assert not torch.allclose(result.pooler_output[1], changed[1][1])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_flava_multimodal_packed_reload(tmp_path, recipe):
    source = tmp_path / "nested/fusion"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dense = FlavaMultimodalModel(FlavaMultimodalConfig(**_options()["multimodal_config"])).eval().bfloat16()
    state = dense.state_dict()
    state["encoder.layer.0.attention.attention.query.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    state["cls_token"] = state.pop("embedder.class_embedding")
    dense.save(source, state_dict=state)
    assert isinstance(NativeConfig.load(tmp_path, subfolder="nested/fusion", local_files_only=True), FlavaMultimodalConfig)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(
        tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/fusion", offline=True), **options
    )
    features = torch.randn(5, 16, 32, generator=torch.Generator().manual_seed(45), dtype=torch.bfloat16)
    rows = [{"hidden_states": row[None], "attention_mask": torch.ones(1, 17, dtype=torch.long)} for row in features[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    paths = {f"encoder.layers.{i}.{name}" for i in range(2) for name in _PROJECTIONS}
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.rpartition(".")[0] not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    with torch.inference_mode():
        actual = packed.model(hidden_states=features[-1:])
        expected = working.model.eval()(hidden_states=features[-1:])
        assert actual.last_hidden_state.isfinite().all() and actual.pooler_output.isfinite().all()
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
