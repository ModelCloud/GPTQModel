# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
import torch.nn as nn
from model_test import ModelTest

from gptqmodel import BACKEND


class _DummyCompatCase(ModelTest):
    __test__ = False
    MODEL_COMPAT_FAST_LAYER_COUNT = 2

    def runTest(self):
        return None


class _DatasetCompatCase(ModelTest):
    __test__ = False
    DATASET_SIZE = 512
    DATASET_SIZE_FAST = 128
    DATASET_CONCAT_SIZE = 2048
    DATASET_CONCAT_SIZE_FAST = 1024
    OFFLOAD_TO_DISK = True
    OFFLOAD_TO_DISK_FAST = False

    def runTest(self):
        return None


class _FakeQuantModel:
    def __init__(self, layer_count: int):
        self.model = SimpleNamespace(layers=nn.ModuleList([nn.Linear(1, 1) for _ in range(layer_count)]))
        self.quantize_config = SimpleNamespace(dynamic=None)

    @staticmethod
    def extract_layers_node() -> str:
        return "layers"


class _VariantLayersCompatModel:
    """Only the second declared module-tree variant exists on the model."""

    def __init__(self):
        self.model = SimpleNamespace(
            thinker=SimpleNamespace(
                model=SimpleNamespace(
                    language_model=SimpleNamespace(
                        layers=nn.ModuleList([nn.Linear(1, 1)])
                    )
                )
            )
        )
        self.quantize_config = SimpleNamespace(dynamic=None)

    @staticmethod
    def extract_layers_node():
        return ["thinker.model.layers", "thinker.model.language_model.layers"]


def test_model_test_fast_mode_resolves_the_present_module_tree_variant():
    case = _DummyCompatCase(methodName="runTest")
    model = _VariantLayersCompatModel()

    node, layers = case._resolve_layers_for_fast_model_compat(model)

    assert node == "thinker.model.language_model.layers"
    assert len(layers) == 1


def test_model_test_fast_mode_defaults_to_last_layers(monkeypatch):
    monkeypatch.delenv("GPTQMODEL_FAST_LAYER_POSITION", raising=False)
    case = _DummyCompatCase(methodName="runTest")
    model = _FakeQuantModel(layer_count=6)

    with case.model_compat_test_context():
        dynamic = case._build_fast_model_compat_dynamic(model)

    assert sorted(dynamic) == [
        "-:^layers\\.0\\.",
        "-:^layers\\.1\\.",
        "-:^layers\\.2\\.",
        "-:^layers\\.3\\.",
    ]


def test_model_test_fast_mode_first_layers_remain_configurable(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_FAST_LAYER_POSITION", "first")
    case = _DummyCompatCase(methodName="runTest")
    model = _FakeQuantModel(layer_count=6)

    with case.model_compat_test_context():
        dynamic = case._build_fast_model_compat_dynamic(model)

    assert sorted(dynamic) == [
        "-:^layers\\.2\\.",
        "-:^layers\\.3\\.",
        "-:^layers\\.4\\.",
        "-:^layers\\.5\\.",
    ]


def test_model_test_fast_mode_uses_fast_dataset_overrides(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_MODEL_TEST_MODE", "fast")
    case = _DatasetCompatCase(methodName="runTest")

    assert case._mode_specific_test_setting("DATASET_SIZE") == 128
    assert case._mode_specific_test_setting("DATASET_CONCAT_SIZE") == 1024
    assert case._mode_specific_test_setting("OFFLOAD_TO_DISK") is False


def test_model_test_slow_mode_uses_default_dataset_settings(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_MODEL_TEST_MODE", "slow")
    case = _DatasetCompatCase(methodName="runTest")

    assert case._mode_specific_test_setting("DATASET_SIZE") == 512
    assert case._mode_specific_test_setting("DATASET_CONCAT_SIZE") == 2048
    assert case._mode_specific_test_setting("OFFLOAD_TO_DISK") is True


def test_model_test_cpu_host_replaces_cuda_only_marlin_load_backend(monkeypatch):
    case = _DummyCompatCase(methodName="runTest")
    case.LOAD_BACKEND = BACKEND.MARLIN
    case._effective_load_backend = None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert case._current_load_backend() == BACKEND.TORCH

    # A CUDA host keeps the configured Marlin kernel.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert case._current_load_backend() == BACKEND.MARLIN

    # An explicit post-quant fallback (e.g. unsupported group size) still wins.
    case._effective_load_backend = BACKEND.GPTQ_TRITON
    assert case._current_load_backend() == BACKEND.GPTQ_TRITON


def test_model_test_rocm_host_replaces_cuda_only_marlin_load_backend(monkeypatch, capsys):
    """`torch.cuda.is_available()` is also True on ROCm, but Marlin refuses HIP.

    The gate has to ask `requires_nvidia_cuda()`, not `torch.cuda`, otherwise
    the reload picks a kernel that raises
    `NotImplementedError("Marlin kernel is not supported on ROCm.")`.
    """

    case = _DummyCompatCase(methodName="runTest")
    case.LOAD_BACKEND = BACKEND.MARLIN
    case._effective_load_backend = None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)

    assert case._current_load_backend() == BACKEND.TORCH
    # The substitution must be visible: a silent swap makes the run look like
    # it measured Marlin when it measured the portable torch kernel.
    output = capsys.readouterr().out
    assert "MARLIN" in output
    assert "reloading with `TORCH`" in output
