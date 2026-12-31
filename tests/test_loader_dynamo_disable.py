# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Loading and quantization entry points must run eagerly under ``torch.compile``.

``torch._dynamo.disable()`` returns a ``DisableContext``. Calling it without
decorating a function or entering the context did nothing, so a ``torch.compile``
wrapper could trace model construction and quantization. These tests pin the
decorator contract on the real entry points.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models import base as base_module
from gptqmodel.models import loader
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization import CalibrationConfig, QuantizeConfig


def _require_dynamo():
    return pytest.importorskip("torch._dynamo")


class _StopLoad(Exception):
    """Abort a load once the compiling-state probe has been recorded."""


class _FakeCheckpointModel(nn.Module):
    """Minimal shell the stubbed loader builds; owns no tensors."""


class _FakeConfig:
    def __init__(self):
        self._experts_implementation = None
        self.model_type = "fake_dynamo_loader"
        self.sub_configs = {}
        self.dtype = None

    def to_dict(self):
        return {"max_position_embeddings": 128}


def _install_loader_stubs(monkeypatch, *, source_dir, seen):
    def _fake_build_shell_model(_loader, config, **_kwargs):
        model = _FakeCheckpointModel()
        model.config = config
        return model

    def _record_early_guard(*_args, **_kwargs):
        seen.append(torch.compiler.is_compiling())

    monkeypatch.setattr(loader, "_reject_accelerate_placement_kwargs", _record_early_guard)
    monkeypatch.setattr(loader, "check_versions", lambda *_a, **_k: None)
    monkeypatch.setattr(loader, "get_model_local_path", lambda *_a, **_k: str(source_dir))
    monkeypatch.setattr(loader, "auto_select_device", lambda *_a, **_k: "cpu")
    monkeypatch.setattr(loader, "auto_dtype", lambda *_a, **_k: "float16")
    monkeypatch.setattr(loader, "print_module_tree", lambda *_a, **_k: None)
    monkeypatch.setattr(loader, "load_model_config", lambda *_a, **_k: _FakeConfig())
    monkeypatch.setattr(loader, "load_tokenizer", lambda *_a, **_k: object())
    monkeypatch.setattr("gptqmodel.utils.loading.build_shell_model", _fake_build_shell_model)
    monkeypatch.setattr(
        loader.defuser,
        "convert_model",
        lambda model, cleanup_original=False: model,
    )


def _dummy_qmodel():
    class _FakeInnerLoader:
        @staticmethod
        def load(_path, config=None, **_kwargs):
            model = _FakeCheckpointModel()
            model.config = config
            return model

    class _DummyQModel:
        loader = _FakeInnerLoader
        loader_requires_dtype = False
        require_fast_init = False
        require_trust_remote_code = False
        require_pkgs = []
        supports_desc_act = [True, False]
        config_class = None
        require_load_tokenizer = False

        @staticmethod
        def before_model_load(*_args, **_kwargs):
            return None

        @staticmethod
        def resolve_checkpoint_map(*_args, **_kwargs):
            return None

        def __init__(self, model, **kwargs):
            self.model = model
            self.config = model.config

    return loader.ModelLoader(_DummyQModel)


def _write_source(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    save_file(
        {"weight": torch.zeros(1)},
        str(source_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    return source_dir


def test_load_source_runs_eagerly_inside_torch_compile(monkeypatch, tmp_path):
    _require_dynamo()
    source_dir = _write_source(tmp_path)
    seen = []
    _install_loader_stubs(monkeypatch, source_dir=source_dir, seen=seen)
    definition = _dummy_qmodel()

    # Control: the compiled wrapper is actually tracing, so a missing guard
    # would be observable in ``seen``.
    control = torch.compile(lambda: torch.compiler.is_compiling(), backend="eager")
    assert control() is True

    config = QuantizeConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False))

    @torch.compile(backend="eager")
    def load():
        return definition._load_source(
            str(source_dir),
            quantize_config=config,
            trust_remote_code=False,
        )

    instance = None
    error = None
    try:
        instance = load()
    except BaseException as exc:  # noqa: BLE001 - asserted below
        error = exc

    assert error is None, f"source load failed while eager: {error!r}"
    assert seen and all(flag is False for flag in seen), (
        "_load_source was traced by an outer torch.compile instead of running eagerly"
    )
    assert instance is not None


def test_quantize_runs_eagerly_inside_torch_compile(monkeypatch):
    _require_dynamo()
    seen = []

    def _probe(*_args, **_kwargs):
        compiling = torch.compiler.is_compiling()
        seen.append(compiling)
        if not compiling:
            raise _StopLoad()

    monkeypatch.setattr(base_module, "ensure_nofile_limit", _probe)
    probe = type("_QuantizeProbe", (), {"quantize_config": None, "model": None})()
    calibration = CalibrationConfig(dataset=[])

    @torch.compile(backend="eager")
    def run():
        return BaseQModel.quantize(probe, calibration)

    try:
        run()
    except BaseException:  # noqa: BLE001 - asserted below
        pass

    assert seen == [False], (
        "quantize() was traced by an outer torch.compile instead of running eagerly"
    )


def test_requantize_runs_eagerly_inside_torch_compile(monkeypatch):
    _require_dynamo()
    seen = []

    def _probe(*_args, **_kwargs):
        compiling = torch.compiler.is_compiling()
        seen.append(compiling)
        if not compiling:
            raise _StopLoad()

    monkeypatch.setattr(base_module, "_materialized_calibration_config", _probe)
    probe = type(
        "_RequantizeProbe",
        (),
        {"quantized": True, "quantize_config": None},
    )()
    calibration = CalibrationConfig(dataset=[])

    @torch.compile(backend="eager")
    def run():
        return BaseQModel.requantize(probe, calibration, norm=object())

    try:
        run()
    except BaseException:  # noqa: BLE001 - asserted below
        pass

    assert seen == [False], (
        "requantize() was traced by an outer torch.compile instead of running eagerly"
    )
