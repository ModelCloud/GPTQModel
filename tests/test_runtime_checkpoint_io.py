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


def test_checkpoint_hook_maps_weights_and_returns_loading_report():
    class RenamedProjection(_NonPersistentBufferModel):
        def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
            state_dict["loaded.weight"] = state_dict.pop("projection")
            return super()._load_checkpoint_weights(state_dict, checkpoint_files, load_config)

    config = _BufferConfig()
    weight = torch.full((config.hidden_size, config.hidden_size), 0.25)
    model, report = RenamedProjection.load(
        None, config=config, state_dict={"projection": weight}, output_loading_info=True
    )
    torch.testing.assert_close(model.loaded.weight, weight)
    assert "missing.weight" in report["missing_keys"]
    assert not report["unexpected_keys"]


def test_load_restores_init_owned_non_persistent_buffers(tmp_path):
    config = _BufferConfig()
    config.save(tmp_path)
    loaded_weight = torch.full((config.hidden_size, config.hidden_size), 0.5)
    save_file({"loaded.weight": loaded_weight}, tmp_path / "model.safetensors")

    model = _NonPersistentBufferModel.load(tmp_path)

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


class _AliasedBuffers(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        values = torch.arange(config.num_positions, dtype=torch.float32)
        self.register_buffer("persistent_source", values, persistent=True)
        self.register_buffer("position_ids", values, persistent=False)
        self.register_buffer("position_ids_alias", values, persistent=False)


class _AliasedBufferModel(PreTrainedModel):
    config_class = _BufferConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _AliasedBuffers(config)
        self.post_init()


def test_load_preserves_shared_non_persistent_aliases(tmp_path):
    config = _BufferConfig(num_positions=8)
    config.save(tmp_path)
    loaded = torch.full((config.num_positions,), 9.0)
    save_file({"holder.persistent_source": loaded}, tmp_path / "model.safetensors")

    model = _AliasedBufferModel.load(tmp_path)

    expected = torch.arange(config.num_positions, dtype=torch.float32)
    assert torch.equal(model.holder.position_ids, expected)
    assert torch.equal(model.holder.position_ids_alias, expected)
    assert model.holder.position_ids.data_ptr() == model.holder.position_ids_alias.data_ptr()
    assert torch.equal(model.holder.persistent_source, loaded)


def test_missing_persistent_init_preserves_rng_and_skips_nonpersistent_keys():
    config = _BufferConfig(hidden_size=4, num_positions=6)
    with torch.device("meta"):
        model = _NonPersistentBufferModel(config)

    torch.manual_seed(1234)
    before = torch.random.get_rng_state().clone()
    _move_missing_keys_from_meta_to_device(
        model,
        {"missing.weight", "missing.bias", "holder.position_ids"},
    )

    assert torch.equal(torch.random.get_rng_state(), before)
    assert model.missing.weight.device.type == "cpu"
    assert model.missing.bias.device.type == "cpu"
    assert torch.equal(model.holder.position_ids, torch.arange(config.num_positions)[None])
    assert model.holder.position_ids.device.type == "cpu"


def test_materialization_casts_template_buffer_to_model_dtype():
    config = _BufferConfig(hidden_size=4, num_positions=6)
    with torch.device("meta"):
        model = _NonPersistentBufferModel(config)
    model.holder._buffers["scaled_positions"] = model.holder.scaled_positions.to(torch.float64)

    _move_missing_keys_from_meta_to_device(model, set())

    expected = torch.arange(config.num_positions, dtype=torch.float32) * 0.5 - 1.0
    assert model.holder.scaled_positions.dtype == torch.float64
    assert torch.equal(model.holder.scaled_positions, expected.to(torch.float64))


def test_materialization_rejects_template_shape_mismatch():
    config = _BufferConfig(hidden_size=4, num_positions=6)
    with torch.device("meta"):
        model = _NonPersistentBufferModel(config)
    config.num_positions = 10

    with pytest.raises(RuntimeError, match=r"holder\.position_ids"):
        _move_missing_keys_from_meta_to_device(model, set())

    assert model.holder.position_ids.is_meta
    assert model.holder.scaled_positions.is_meta


class _ContainerOnlyModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.initialized = False


class _ContainerInitModel(PreTrainedModel):
    config_class = _BufferConfig

    def __init__(self, config):
        super().__init__(config)
        self.container = _ContainerOnlyModule(config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _ContainerOnlyModule):
            module.initialized = True


def test_container_initializer_runs_for_modules_without_direct_parameters():
    model = _ContainerInitModel(_BufferConfig(hidden_size=4))
    assert model.container.initialized
    assert torch.isfinite(model.container.proj.weight).all()


class _NoTemplateBuffers(nn.Module):
    def __init__(self, config, extra):
        super().__init__()
        self.register_buffer("probe", torch.arange(4), persistent=False)


class _NoTemplateModel(PreTrainedModel):
    config_class = _BufferConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _NoTemplateBuffers(config, 3)
        self.post_init()


def test_materialization_rejects_unbuildable_template():
    config = _BufferConfig(hidden_size=4, num_positions=6)
    with torch.device("meta"):
        model = _NoTemplateModel(config)

    with pytest.raises(RuntimeError, match=r"holder\.probe"):
        _move_missing_keys_from_meta_to_device(model, set())

    assert model.holder.probe.is_meta
