# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned load-report behavior for ``runtime.checkpoint_io``."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.models.ports.runtime import PreTrainedConfig, PreTrainedModel
from gptqmodel.models.ports.runtime.checkpoint_io import (
    _log_loading_report,
    _move_missing_keys_from_meta_to_device,
)


class _Model:
    pass


def _info(**kwargs):
    info = SimpleNamespace(
        missing_keys=set(),
        unexpected_keys=set(),
        mismatched_keys=set(),
        error_msgs=[],
        conversion_errors={},
    )
    for key, value in kwargs.items():
        setattr(info, key, value)
    return info


def test_clean_load_logs_nothing(caplog):
    with caplog.at_level("WARNING"):
        _log_loading_report(_Model(), "source", False, _info())
    assert not caplog.records


def test_missing_and_unexpected_keys_are_reported(caplog):
    info = _info(missing_keys={"a.weight"}, unexpected_keys={"b.weight"})
    with caplog.at_level("WARNING"):
        _log_loading_report(_Model(), "source", False, info)
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "LOAD REPORT" in message
    assert "MISSING" in message and "a.weight" in message
    assert "UNEXPECTED" in message and "b.weight" in message


def test_mismatched_shapes_require_ignore_flag():
    info = _info(mismatched_keys={("a.weight", (2, 3), (4, 3))})
    with pytest.raises(RuntimeError, match="ignore_mismatched_sizes"):
        _log_loading_report(_Model(), "source", False, info)
    _log_loading_report(_Model(), "source", True, info)


def test_load_errors_raise_before_mismatch_check():
    info = _info(error_msgs=["size mismatch for a.weight"])
    with pytest.raises(RuntimeError, match="ignore_mismatched_sizes"):
        _log_loading_report(_Model(), "source", True, info)


class _BufferConfig(PreTrainedConfig):
    model_type = "runtime_checkpoint_io_buffer_probe"

    def __init__(self, hidden_size=8, num_positions=64, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_positions = num_positions


class _InitOwnedBuffers(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.register_buffer(
            "position_ids",
            torch.arange(config.num_positions)[None],
            persistent=False,
        )
        self.register_buffer(
            "scaled_positions",
            torch.arange(config.num_positions, dtype=torch.float32) * 0.5 - 1.0,
            persistent=False,
        )


class _NonPersistentBufferModel(PreTrainedModel):
    config_class = _BufferConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _InitOwnedBuffers(config)
        self.loaded = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.missing = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.register_buffer(
            "persistent_missing",
            torch.zeros(config.hidden_size),
            persistent=True,
        )
        self.register_buffer("init_filled", torch.zeros(4), persistent=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _NonPersistentBufferModel):
            module.persistent_missing.fill_(7.0)
            module.init_filled.copy_(torch.arange(4, dtype=torch.float32) + 100.0)


def test_from_pretrained_restores_init_owned_non_persistent_buffers(tmp_path):
    config = _BufferConfig()
    config.save_pretrained(tmp_path)
    loaded_weight = torch.full((config.hidden_size, config.hidden_size), 0.5)
    save_file({"loaded.weight": loaded_weight}, tmp_path / "model.safetensors")

    model = _NonPersistentBufferModel.from_pretrained(tmp_path)

    expected_ids = torch.arange(config.num_positions)[None]
    assert torch.equal(model.holder.position_ids, expected_ids)
    assert model.holder.position_ids.device.type == "cpu"
    assert "holder.position_ids" not in model.state_dict()

    expected_scaled = torch.arange(config.num_positions, dtype=torch.float32) * 0.5 - 1.0
    assert torch.equal(model.holder.scaled_positions, expected_scaled)
    assert torch.equal(model.init_filled, torch.arange(4, dtype=torch.float32) + 100.0)

    assert torch.equal(model.loaded.weight, loaded_weight)
    assert model.missing.weight.device.type == "cpu"
    assert torch.isfinite(model.missing.weight).all()
    assert torch.equal(model.missing.bias, torch.zeros_like(model.missing.bias))
    assert torch.equal(model.persistent_missing, torch.full_like(model.persistent_missing, 7.0))


def test_materialization_keeps_already_computed_non_persistent_buffers():
    model = _NonPersistentBufferModel(_BufferConfig(hidden_size=4, num_positions=6))
    with torch.no_grad():
        model.holder.position_ids.add_(20)
    expected = model.holder.position_ids.clone()

    _move_missing_keys_from_meta_to_device(model, set())

    assert torch.equal(model.holder.position_ids, expected)
