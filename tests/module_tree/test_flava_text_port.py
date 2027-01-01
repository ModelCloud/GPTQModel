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
from gptqmodel.models.definitions.flava import FlavaTextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.flava.checkpoint import text_checkpoint_key
from gptqmodel.models.ports.flava.configuration import FlavaConfig, FlavaTextConfig
from gptqmodel.models.ports.flava.modeling import FlavaTextModel
from gptqmodel.models.ports.native.auto import NativeConfig
from gptqmodel.weight_loader import safe_open

from .test_flava_port import _PROJECTIONS, _options


def test_flava_text_released_plan():
    config = FlavaConfig.load(Path(__file__).parents[1] / "fixtures/ports/flava").text_config
    with torch.device("meta"):
        model = FlavaTextModel(config)
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    # Translated facebook/flava-full text header without the derived position IDs.
    assert len(shapes) == 201
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "5b55d927ae24ee1f00469ac8ad6425c3eb28e36ced217e719d0420cd62dc5f1d"
    plan = ModulePlan.from_tree(FlavaTextQModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert FlavaTextQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None


def test_flava_text_attention_contract():
    options = _options()["text_config"]
    model = FlavaTextModel(FlavaTextConfig(**options))
    assert model.config.resolved_attn == "eager"
    with pytest.raises(ValueError, match="does not support"):
        FlavaTextModel(FlavaTextConfig(**options, attn_implementation="sdpa"))
    with pytest.raises(ValueError, match="one mask value per text token"):
        model(input_ids=torch.tensor([[2, 3]]), attention_mask=torch.ones(1, 3))


@torch.no_grad()
def test_flava_text_pooled_reference():
    oracle = pytest.importorskip("transformers")
    options = _options()["text_config"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        reference = oracle.FlavaTextModel(oracle.FlavaTextConfig(**options, attn_implementation="eager")).eval()
        native = FlavaTextModel(FlavaTextConfig(**options)).eval()
    native.load_state_dict({text_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 5, 3, 0], [2, 4, 5, 3]])
    inputs = {
        "input_ids": ids, "attention_mask": ids.ne(0).long(), "token_type_ids": ids.eq(5).long(),
        "position_ids": torch.tensor([[1, 2, 3, 4]]),
    }
    expected = reference(**inputs)
    result = native(**inputs)
    torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(result.pooler_output, expected.pooler_output)
    ids[:, -1] = 7
    changed = native(**inputs, return_dict=False)
    torch.testing.assert_close(result.pooler_output[0], changed[1][0], atol=0, rtol=0)
    assert not torch.allclose(result.pooler_output[1], changed[1][1])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_flava_text_packed_reload(tmp_path, recipe):
    source = tmp_path / "nested/text"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dense = FlavaTextModel(FlavaTextConfig(**_options()["text_config"])).eval().bfloat16()
    state = dense.state_dict()
    state["encoder.layer.0.attention.attention.query.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    state["embeddings.word_embeddings.weight"] = state.pop("embeddings.token_embedding.weight")
    state["embeddings.position_ids"] = torch.arange(16).unsqueeze(0)
    dense.save(source, state_dict=state)
    assert isinstance(NativeConfig.load(tmp_path, subfolder="nested/text", local_files_only=True), FlavaTextConfig)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(
        tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/text", offline=True), **options
    )
    ids = torch.randint(1, 8, (5, 16), generator=torch.Generator().manual_seed(45))
    rows = [{"input_ids": row[None], "attention_mask": torch.ones_like(row[None])} for row in ids[:4]]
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
        actual = packed.model(input_ids=ids[-1:])
        expected = working.model.eval()(input_ids=ids[-1:])
        assert actual.last_hidden_state.isfinite().all() and actual.pooler_output.isfinite().all()
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
