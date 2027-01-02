# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise layout and checkpoint selection independently of class names."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
from torch import nn

from gptqmodel.models import auto
from gptqmodel.models.base import _module_input_width
from gptqmodel.models.definition_routes import any_head
from gptqmodel.quantization.config import MixLLMConfig
from gptqmodel.quantization.mixllm import MixLLM
from gptqmodel_torch.conv1d import Conv1D, ProjectionLayout


def test_projection_axes_survive_subclass_and_unrelated_component():
    class Renamed(Conv1D):
        pass

    class Other(nn.Module):
        projection_layout = ProjectionLayout.INPUT_OUTPUT

    other = Other()
    other.weight = nn.Linear(256, 128).weight
    for module in (Conv1D(256, 128), Renamed(256, 128), other):
        assert _module_input_width(module) == 128
        with pytest.raises(ValueError, match="Conv1D"):
            MixLLM(module, MixLLMConfig())

    other.projection_layout = ProjectionLayout.OUTPUT_INPUT
    assert _module_input_width(other) == MixLLM(other, MixLLMConfig()).in_features == 256
    other.projection_layout = "in_out"
    with pytest.raises(TypeError, match="ProjectionLayout"):
        _module_input_width(other)


def test_definition_routes_preserve_head_precedence_and_strictness():
    def select(key, *heads):
        return auto.select_model_definition(key, SimpleNamespace(architectures=list(heads)))

    assert select("T5", "T5EncoderModel") is auto.T5EncoderQModel
    assert select("T5", "T5EncoderModel", "other") is auto.MODEL_MAP_CASEFOLD["t5"]
    assert select("blip", "BlipForQuestionAnswering", "BlipModel") is auto.BlipFeaturesQModel
    with pytest.raises(ValueError, match="Unsupported LED"):
        select("led", "unknown")
    assert select("unregistered") is auto.BaseQModel


def test_new_family_can_register_without_editing_selector(monkeypatch):
    monkeypatch.setitem(auto.MODEL_MAP_CASEFOLD, "mixed", auto.T5EncoderQModel)
    monkeypatch.setitem(auto.DEFINITION_ROUTES, "mixed", any_head({"Pair": auto.ViltPairQModel}))
    assert auto.select_model_definition("Mixed", SimpleNamespace()) is auto.T5EncoderQModel
    assert auto.select_model_definition("Mixed", SimpleNamespace(architectures=["Pair"])) is auto.ViltPairQModel


def test_runtime_does_not_dispatch_by_name():
    for function in (auto.select_model_definition, _module_input_width, MixLLM.__init__):
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "__name__"
            if function is auto.select_model_definition and isinstance(node, ast.Compare):
                assert all(not isinstance(item, ast.Constant) or not isinstance(item.value, str)
                           for item in ast.walk(node))


def test_drafting_does_not_write_shared_model_configuration():
    from gptqmodel.models.ports.runtime.generation_candidate import EarlyExitCandidateGenerator

    tree = ast.parse(textwrap.dedent(inspect.getsource(EarlyExitCandidateGenerator)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            assert node.attr not in {"layers_hidden", "num_hidden_layers"}
