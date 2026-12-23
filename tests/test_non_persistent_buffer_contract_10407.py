# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""One non-persistent-buffer contract for eager and both lazy loaders (#10407)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.models.ports.runtime import PreTrainedConfig, PreTrainedModel
from gptqmodel.models.ports.runtime.checkpoint_io import _move_missing_keys_from_meta_to_device
from gptqmodel.utils.structure import (
    NonPersistentBufferRequest,
    resolve_non_persistent_buffers,
)
from gptqmodel.weight_loader.source import (
    CheckpointSource,
    materialize_submodule_from_source,
)


class _ContractConfig(PreTrainedConfig):
    model_type = "nonpersistent_buffer_contract_probe"

    def __init__(self, width=4, num_positions=6, **kwargs):
        super().__init__(**kwargs)
        self.width = width
        self.num_positions = num_positions


class _ContractBuffers(nn.Module):
    """Constructor-owned, aliased, initializer-owned and scratch buffers in one owner."""

    NON_PERSISTENT_BUFFER_OWNERS = {
        "init_owned": "_initialize_init_owned",
        "scratch": "scratch",
    }

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.width = config.width
        self.num_positions = config.num_positions
        values = torch.arange(config.num_positions, dtype=torch.float32)
        self.weight = nn.Parameter(torch.ones(config.width))
        # The persistent sibling shares storage with the derived buffers while
        # the shell is on meta. Checkpoint loading must keep its own value.
        self.register_buffer("persistent_sibling", values, persistent=True)
        self.register_buffer("position_ids", values, persistent=False)
        self.register_buffer("position_ids_alias", values, persistent=False)
        self.register_buffer("probe", torch.arange(4), persistent=False)
        self.register_buffer("scaled_positions", values * 0.5 - 1.0, persistent=False)
        self.register_buffer("sentinel", torch.tensor([-5.0, -6.0]), persistent=False)
        self.register_buffer("init_owned", torch.tensor([-1.0, -1.0]), persistent=False)
        self.register_buffer("scratch", torch.tensor([-2.0, -2.0]), persistent=False)

    def _initialize_init_owned(self, buffer):
        buffer.copy_(torch.tensor([10.0, 11.0]))

    def forward(self, x):
        self.scratch.fill_(1.0)
        width = x.shape[-1]
        return (
            x * self.weight
            + self.probe[:width].to(x.dtype)
            + self.position_ids[:width].to(x.dtype)
            + self.scratch.sum().to(x.dtype)
        )


class _ContractModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _ContractBuffers(config)
        self.loaded = nn.Linear(config.width, config.width, bias=False)
        self.missing = nn.Linear(config.width, config.width, bias=True)
        self.register_buffer("persistent_missing", torch.zeros(config.width), persistent=True)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _ContractBuffers):
            module.init_owned.copy_(torch.tensor([10.0, 11.0]))
        elif isinstance(module, _ContractModel):
            module.persistent_missing.fill_(7.0)
            if module.missing.bias is not None:
                module.missing.bias.fill_(3.0)


class _NoTemplateBuffers(nn.Module):
    def __init__(self, config, extra):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1), persistent=True)
        self.register_buffer("probe", torch.arange(4), persistent=False)
        self.register_buffer("probe_alias", self.probe, persistent=False)

    def forward(self, x):
        return x + self.probe[: x.shape[-1]].to(x.dtype)


class _RebuiltNoTemplateBuffers(_NoTemplateBuffers):
    def rebuild_non_persistent_buffers(self):
        probe = torch.arange(4)
        return {"probe": probe, "probe_alias": probe}


class _NoTemplateModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _NoTemplateBuffers(config, 3)
        self.post_init()


class _RebuiltNoTemplateModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _RebuiltNoTemplateBuffers(config, 3)
        self.post_init()


class _ShapeMismatchBuffers(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_positions = config.num_positions
        self.register_buffer("anchor", torch.zeros(1), persistent=True)
        values = torch.arange(config.num_positions, dtype=torch.float32)
        self.register_buffer("position_ids", values, persistent=False)
        self.register_buffer("position_ids_alias", values, persistent=False)

    def forward(self, x):
        return x + self.position_ids[: x.shape[-1]].to(x.dtype)


class _RebuiltShapeMismatchBuffers(_ShapeMismatchBuffers):
    def rebuild_non_persistent_buffers(self):
        values = torch.arange(self.num_positions, dtype=torch.float32)
        return {"position_ids": values, "position_ids_alias": values}


class _WrongShapeRebuiltBuffers(_ShapeMismatchBuffers):
    def rebuild_non_persistent_buffers(self):
        values = torch.arange(self.config.num_positions, dtype=torch.float32)
        return {"position_ids": values, "position_ids_alias": values}


class _ShapeMismatchModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _ShapeMismatchBuffers(config)
        self.post_init()


class _RebuiltShapeMismatchModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _RebuiltShapeMismatchBuffers(config)
        self.post_init()


class _WrongShapeRebuiltModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _WrongShapeRebuiltBuffers(config)
        self.post_init()


class _OwnedBuffersBase(nn.Module):
    def __init__(self, config, extra):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1), persistent=True)
        self.register_buffer("init_owned", torch.tensor([-1.0, -1.0]), persistent=False)
        self.register_buffer("scratch", torch.tensor([-2.0, -2.0]), persistent=False)

    def forward(self, x):
        return x + self.init_owned.sum().to(x.dtype)


class _OwnedBuffers(_OwnedBuffersBase):
    NON_PERSISTENT_BUFFER_OWNERS = {
        "init_owned": "_initialize_init_owned",
        "scratch": "scratch",
    }

    def _initialize_init_owned(self, buffer):
        buffer.copy_(torch.tensor([10.0, 11.0]))


class _OwnedModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _OwnedBuffers(config, 3)
        self.post_init()


class _OwnedAliasedBuffers(nn.Module):
    NON_PERSISTENT_BUFFER_OWNERS = {"value": "_initialize_value"}

    def __init__(self, config, extra):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1), persistent=True)
        values = torch.zeros(4)
        self.register_buffer("value", values, persistent=False)
        self.register_buffer("value_alias", values, persistent=False)

    def _initialize_value(self, buffer):
        buffer.copy_(torch.arange(4, dtype=torch.float32))


class _OwnedAliasedModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _OwnedAliasedBuffers(config, 3)
        self.post_init()


class _AliasOwnerSecondBuffers(nn.Module):
    NON_PERSISTENT_BUFFER_OWNERS = {"value_alias": "_initialize_value"}

    def __init__(self, config, extra):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1), persistent=True)
        values = torch.zeros(4)
        self.register_buffer("value", values, persistent=False)
        self.register_buffer("value_alias", values, persistent=False)

    def _initialize_value(self, buffer):
        buffer.copy_(torch.arange(4, dtype=torch.float32))


class _AliasOwnerSecondModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _AliasOwnerSecondBuffers(config, 3)
        self.post_init()


class _UndeclaredOwnedModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _OwnedBuffersBase(config, 3)
        self.post_init()


def _write_checkpoint(directory: Path, config: _ContractConfig, tensors: dict[str, torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(directory)
    save_file(tensors, directory / "model.safetensors")
    weight_map = dict.fromkeys(tensors, "model.safetensors")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


def _open_source(directory: Path) -> CheckpointSource:
    source = CheckpointSource.from_checkpoint(
        model_local_path=str(directory),
        config=SimpleNamespace(_experts_implementation=None),
        model_init_kwargs={},
    )
    assert source is not None
    return source


def _meta_shell(model_cls, config, *, sentinel=None):
    with torch.device("meta"):
        shell = model_cls(config)
    if sentinel is not None:
        shell.holder.register_buffer("sentinel", sentinel.clone(), persistent=False)
    return shell


def _materialize_shell(path: str, directory: Path, shell, source):
    if path == "eager":
        _move_missing_keys_from_meta_to_device(shell, set())
    elif path == "recursive_lazy":
        materialize_submodule_from_source(
            target_model=shell,
            checkpoint_source=source,
            target_submodule=shell.holder,
            device=torch.device("cpu"),
        )
    else:
        source.materialize_direct_meta_tensors(
            target_model=shell,
            target_submodule=shell.holder,
            device=torch.device("cpu"),
        )
    return shell


def _prepare_shell(path: str, directory: Path, model_cls, config, tensors, *, sentinel=None, mutate_config=None):
    _write_checkpoint(directory, config, tensors)
    shell = _meta_shell(model_cls, config, sentinel=sentinel)
    if mutate_config is not None:
        mutate_config(config)
    source = None if path == "eager" else _open_source(directory)
    return shell, source


def _load_holder(path: str, directory: Path, model_cls, config, tensors, *, sentinel=None):
    _write_checkpoint(directory, config, tensors)
    if path == "eager":
        model = model_cls.from_pretrained(directory)
        return model.holder, model
    source = _open_source(directory)
    shell = _meta_shell(model_cls, config, sentinel=sentinel)
    _materialize_shell(path, directory, shell, source)
    return shell.holder, shell


def _materialize_path(path: str, directory: Path, model_cls, config, tensors, *, sentinel=None):
    shell, source = _prepare_shell(path, directory, model_cls, config, tensors, sentinel=sentinel)
    return _materialize_shell(path, directory, shell, source)


PATH_NAMES = ("eager", "recursive_lazy", "direct_lazy")


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_restore_constructor_buffers_and_aliases(tmp_path, path):
    config = _ContractConfig(width=4, num_positions=6)
    values = torch.arange(config.num_positions, dtype=torch.float32)
    checkpoint_weight = torch.full((config.width,), 2.0)
    checkpoint_sibling = values + 100.0
    tensors = {
        "holder.weight": checkpoint_weight,
        "holder.persistent_sibling": checkpoint_sibling,
        "loaded.weight": torch.full((config.width, config.width), 0.5),
    }
    sentinel = None if path == "eager" else torch.tensor([7.0, 8.0])

    holder, model = _load_holder(
        path, tmp_path / path, _ContractModel, config, tensors, sentinel=sentinel
    )

    assert torch.equal(holder.position_ids, values)
    assert torch.equal(holder.position_ids_alias, values)
    assert holder.position_ids.untyped_storage()._cdata == holder.position_ids_alias.untyped_storage()._cdata
    assert torch.equal(holder.persistent_sibling, checkpoint_sibling)
    assert holder.persistent_sibling.untyped_storage()._cdata != holder.position_ids.untyped_storage()._cdata
    assert torch.equal(holder.probe, torch.arange(4))
    assert torch.equal(holder.scaled_positions, values * 0.5 - 1.0)
    assert torch.equal(holder.init_owned, torch.tensor([10.0, 11.0]))
    assert torch.equal(holder.scratch, torch.zeros(2))
    assert torch.equal(holder.sentinel, torch.tensor([-5.0, -6.0]) if path == "eager" else sentinel)
    assert torch.equal(holder.weight, checkpoint_weight)
    assert all(not buffer.is_meta for buffer in holder.buffers())
    assert holder.position_ids.device.type == "cpu"

    if path == "eager":
        assert torch.isfinite(model.missing.weight).all()
        assert torch.equal(model.missing.bias, torch.full_like(model.missing.bias, 3.0))
        assert torch.equal(model.persistent_missing, torch.full_like(model.persistent_missing, 7.0))

    reference = _ContractModel(config)
    reference.holder.weight.data.copy_(checkpoint_weight)
    reference.holder.persistent_sibling = checkpoint_sibling.clone()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.equal(holder(x), reference.holder(x))
    assert torch.equal(holder.scratch, torch.ones(2))


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_fail_named_when_template_cannot_be_built(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    shell, source = _prepare_shell(path, tmp_path / path, _NoTemplateModel, config, tensors)
    with pytest.raises(RuntimeError, match=r"holder\.probe"):
        _materialize_shell(path, tmp_path / path, shell, source)
    assert shell.holder.probe.is_meta
    assert shell.holder.probe_alias.is_meta


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_use_explicit_rebuilder_when_template_cannot_be_built(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    model = _materialize_path(path, tmp_path / path, _RebuiltNoTemplateModel, config, tensors)
    holder = model.holder
    assert torch.equal(holder.probe, torch.arange(4))
    assert torch.equal(holder.probe_alias, torch.arange(4))
    assert holder.probe.untyped_storage()._cdata == holder.probe_alias.untyped_storage()._cdata
    x = torch.tensor([1, 2, 3, 4])
    assert torch.equal(holder(x), torch.tensor([1, 2, 3, 4]) + torch.arange(4))


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_reject_template_shape_mismatch_atomically(tmp_path, path):
    config = _ContractConfig(num_positions=6)
    tensors = {"holder.anchor": torch.ones(1)}
    shell, source = _prepare_shell(
        path,
        tmp_path / path,
        _ShapeMismatchModel,
        config,
        tensors,
        mutate_config=lambda cfg: setattr(cfg, "num_positions", 10),
    )
    with pytest.raises(RuntimeError, match=r"holder\.position_ids"):
        _materialize_shell(path, tmp_path / path, shell, source)
    assert shell.holder.position_ids.is_meta
    assert shell.holder.position_ids_alias.is_meta


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_accept_explicit_rebuilder_for_shape_mismatch(tmp_path, path):
    config = _ContractConfig(num_positions=6)
    tensors = {"holder.anchor": torch.ones(1)}
    shell, source = _prepare_shell(
        path,
        tmp_path / path,
        _RebuiltShapeMismatchModel,
        config,
        tensors,
        mutate_config=lambda cfg: setattr(cfg, "num_positions", 10),
    )
    _materialize_shell(path, tmp_path / path, shell, source)
    expected = torch.arange(6, dtype=torch.float32)
    assert torch.equal(shell.holder.position_ids, expected)
    assert torch.equal(shell.holder.position_ids_alias, expected)
    assert shell.holder.position_ids.untyped_storage()._cdata == shell.holder.position_ids_alias.untyped_storage()._cdata


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_reject_explicit_rebuilder_shape_mismatch_atomically(tmp_path, path):
    config = _ContractConfig(num_positions=6)
    tensors = {"holder.anchor": torch.ones(1)}
    shell, source = _prepare_shell(
        path,
        tmp_path / path,
        _WrongShapeRebuiltModel,
        config,
        tensors,
        mutate_config=lambda cfg: setattr(cfg, "num_positions", 10),
    )
    with pytest.raises(RuntimeError, match=r"holder\.position_ids"):
        _materialize_shell(path, tmp_path / path, shell, source)
    assert shell.holder.position_ids.is_meta
    assert shell.holder.position_ids_alias.is_meta


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_honor_named_initializer_and_scratch_owners(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    model = _materialize_path(path, tmp_path / path, _OwnedModel, config, tensors)
    assert torch.equal(model.holder.init_owned, torch.tensor([10.0, 11.0]))
    assert torch.equal(model.holder.scratch, torch.zeros(2))
    assert not model.holder.init_owned.is_meta
    assert not model.holder.scratch.is_meta
    x = torch.tensor([1.0, 2.0])
    assert torch.equal(model.holder(x), x + 21.0)


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_reject_unresolved_buffer_without_owner_declaration(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    with pytest.raises(RuntimeError, match=r"holder\.init_owned"):
        _materialize_path(path, tmp_path / path, _UndeclaredOwnedModel, config, tensors)


def test_eager_materialization_preserves_materialized_sentinel_and_rng():
    config = _ContractConfig()
    with torch.device("meta"):
        model = _ContractModel(config)
    sentinel = torch.tensor([7.0, 8.0])
    model.holder.register_buffer("sentinel", sentinel.clone(), persistent=False)

    torch.manual_seed(1234)
    before = torch.random.get_rng_state().clone()
    _move_missing_keys_from_meta_to_device(model, set())
    assert torch.equal(torch.random.get_rng_state(), before)
    assert torch.equal(model.holder.sentinel, sentinel)
    assert torch.equal(model.holder.position_ids, torch.arange(config.num_positions, dtype=torch.float32))


def test_template_rng_consumption_is_restored(tmp_path):
    class _RandomBuffers(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.register_buffer("anchor", torch.zeros(1), persistent=True)
            self.register_buffer("sample", torch.rand(4), persistent=False)

    class _RandomModel(PreTrainedModel):
        config_class = _ContractConfig

        def __init__(self, config):
            super().__init__(config)
            self.holder = _RandomBuffers(config)
            self.post_init()

    config = _ContractConfig()
    _write_checkpoint(tmp_path, config, {"holder.anchor": torch.ones(1)})
    source = _open_source(tmp_path)
    shell = _meta_shell(_RandomModel, config)

    torch.manual_seed(4321)
    before = torch.random.get_rng_state().clone()
    source.materialize_direct_meta_tensors(
        target_model=shell,
        target_submodule=shell.holder,
        device=torch.device("cpu"),
    )
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not shell.holder.sample.is_meta

def test_resolver_preserves_aliased_views_across_device_move():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    class _AliasedViews(nn.Module):
        def __init__(self):
            super().__init__()
            values = torch.arange(6, dtype=torch.float32)
            self.register_buffer("left", values[:2], persistent=False)
            self.register_buffer("right", values[2:], persistent=False)

    module = _AliasedViews()
    requests = [
        NonPersistentBufferRequest("holder", module, name, buffer)
        for name, buffer in module.named_buffers(recurse=False)
    ]
    values = resolve_non_persistent_buffers(requests, device=torch.device("cuda"))

    assert [value.device.type for value in values] == ["cuda", "cuda"]
    assert torch.equal(values[0].cpu(), torch.arange(2, dtype=torch.float32))
    assert torch.equal(values[1].cpu(), torch.arange(2, 6, dtype=torch.float32))
    assert values[0].untyped_storage()._cdata == values[1].untyped_storage()._cdata

def test_resolver_preserves_source_view_storage_across_device_move():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    class _SliceRebuilder(nn.Module):
        def __init__(self):
            super().__init__()
            values = torch.arange(6, dtype=torch.float32)
            self.register_buffer("left", values[:2], persistent=False)
            self.register_buffer("right", values[2:], persistent=False)

        def rebuild_non_persistent_buffers(self):
            values = torch.arange(6, dtype=torch.float32)
            return {"left": values[:2], "right": values[2:]}

    with torch.device("meta"):
        module = _SliceRebuilder()
    requests = [
        NonPersistentBufferRequest("holder", module, name, buffer)
        for name, buffer in module.named_buffers(recurse=False)
    ]
    values = resolve_non_persistent_buffers(requests, device=torch.device("cuda"))

    assert [value.device.type for value in values] == ["cuda", "cuda"]
    assert torch.equal(values[0].cpu(), torch.arange(2, dtype=torch.float32))
    assert torch.equal(values[1].cpu(), torch.arange(2, 6, dtype=torch.float32))
    assert values[0].untyped_storage()._cdata == values[1].untyped_storage()._cdata

@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_share_initializer_result_with_aliases(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    model = _materialize_path(path, tmp_path / path, _OwnedAliasedModel, config, tensors)

    expected = torch.arange(4, dtype=torch.float32)
    assert torch.equal(model.holder.value, expected)
    assert torch.equal(model.holder.value_alias, expected)
    assert model.holder.value.untyped_storage()._cdata == model.holder.value_alias.untyped_storage()._cdata

@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_use_owner_declared_on_alias_member(tmp_path, path):
    config = _ContractConfig()
    tensors = {"holder.anchor": torch.ones(1)}
    model = _materialize_path(path, tmp_path / path, _AliasOwnerSecondModel, config, tensors)

    expected = torch.arange(4, dtype=torch.float32)
    assert torch.equal(model.holder.value, expected)
    assert torch.equal(model.holder.value_alias, expected)
    assert model.holder.value.untyped_storage()._cdata == model.holder.value_alias.untyped_storage()._cdata


class _StridedBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        self.register_buffer("anchor", torch.zeros(1))
        self.register_buffer("transposed", values.T, persistent=False)
        self.register_buffer("row", values[1], persistent=False)

    def rebuild_non_persistent_buffers(self):
        values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        return {"transposed": values.T.contiguous(), "row": values[1].clone()}


class _StridedBufferModel(PreTrainedModel):
    config_class = _ContractConfig

    def __init__(self, config):
        super().__init__(config)
        self.holder = _StridedBuffers()
        self.post_init()


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_copy_rebuilt_values_into_original_view_layout(tmp_path, path):
    tensors = {"holder.anchor": torch.ones(1)}
    holder, _ = _load_holder(path, tmp_path, _StridedBufferModel, _ContractConfig(), tensors)

    expected = torch.tensor([[0., 3., 6.], [1., 4., 7.], [2., 5., 8.]])
    torch.testing.assert_close(holder.transposed, expected)
    torch.testing.assert_close(holder.row, torch.tensor([3., 4., 5.]))
    assert holder.transposed.stride() == (1, 3)
    assert holder.row.storage_offset() == 3
    assert holder.transposed.untyped_storage()._cdata == holder.row.untyped_storage()._cdata


class _DerivedFirstBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        values = torch.arange(4, dtype=torch.float32)
        self.register_buffer("derived", values, persistent=False)
        self.register_buffer("derived_alias", values, persistent=False)
        self.register_buffer("persistent", values)

    def rebuild_non_persistent_buffers(self):
        return {"derived_alias": torch.arange(4, dtype=torch.float32)}


class _DerivedFirstModel(PreTrainedModel):
    config_class = _ContractConfig
    holder_class = _DerivedFirstBuffers

    def __init__(self, config):
        super().__init__(config)
        self.holder = self.holder_class()
        self.post_init()


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_resolve_alias_from_later_name_and_load_persistent_sibling(tmp_path, path):
    checkpoint_value = torch.full((4,), 42.0)
    tensors = {"holder.persistent": checkpoint_value}
    holder, _ = _load_holder(path, tmp_path, _DerivedFirstModel, _ContractConfig(), tensors)

    expected = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(holder.derived, expected)
    torch.testing.assert_close(holder.derived_alias, expected)
    torch.testing.assert_close(holder.persistent, checkpoint_value)
    assert holder.derived.untyped_storage()._cdata == holder.derived_alias.untyped_storage()._cdata
    assert holder.derived.untyped_storage()._cdata != holder.persistent.untyped_storage()._cdata


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_ignore_checkpoint_keys_for_nonpersistent_buffers(tmp_path, path):
    tensors = {
        "holder.persistent": torch.full((4,), 42.0),
        "holder.derived": torch.full((4,), 99.0),
        "holder.derived_alias": torch.full((4,), 99.0),
    }
    holder, _ = _load_holder(path, tmp_path, _DerivedFirstModel, _ContractConfig(), tensors)

    expected = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(holder.derived, expected)
    torch.testing.assert_close(holder.derived_alias, expected)
    torch.testing.assert_close(holder.persistent, tensors["holder.persistent"])


def test_recursive_lazy_leaves_skipped_nonpersistent_buffers_untouched(tmp_path):
    model = _meta_shell(_NoTemplateModel, _ContractConfig())
    _write_checkpoint(tmp_path, model.config, {"holder.anchor": torch.ones(1)})
    source = _open_source(tmp_path)
    probe = model.holder.probe

    materialize_submodule_from_source(
        target_model=model,
        checkpoint_source=source,
        target_submodule=model.holder,
        device=torch.device("cpu"),
        skip_module_types=(_NoTemplateBuffers,),
    )

    assert probe.is_meta
    assert model.holder.probe is probe


def test_rebuilder_uses_cpu_default_under_meta_context():
    with torch.device("meta"):
        model = _StridedBufferModel(_ContractConfig())
        _move_missing_keys_from_meta_to_device(model, set())

    assert model.holder.transposed.device.type == "cpu"


class _PersistentViewBuffers(_DerivedFirstBuffers):
    def rebuild_non_persistent_buffers(self):
        return {"derived": self.persistent}


class _PersistentViewModel(_DerivedFirstModel):
    holder_class = _PersistentViewBuffers


@pytest.mark.parametrize("path", PATH_NAMES)
def test_all_loaders_isolate_rebuilt_buffers_from_live_checkpoint_storage(tmp_path, path):
    checkpoint_value = torch.tensor([1., 3., 5., 7.])
    tensors = {"holder.persistent": checkpoint_value}
    holder, _ = _load_holder(path, tmp_path, _PersistentViewModel, _ContractConfig(), tensors)

    torch.testing.assert_close(holder.derived, checkpoint_value)
    holder.derived.add_(10)
    torch.testing.assert_close(holder.derived_alias, checkpoint_value + 10)
    torch.testing.assert_close(holder.persistent, checkpoint_value)


def test_recursive_lazy_moves_materialized_aliases_to_selected_ordinal(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two accelerators")
    checkpoint_value = torch.ones(1)
    _write_checkpoint(tmp_path, _ContractConfig(), {"holder.anchor": checkpoint_value})
    source = _open_source(tmp_path)
    shell = _meta_shell(_StridedBufferModel, _ContractConfig())
    values = torch.arange(9, dtype=torch.float32, device="cuda:0").reshape(3, 3)
    shell.holder.transposed = values.T
    shell.holder.row = values[1]
    destination = torch.device("cuda:1")

    materialize_submodule_from_source(
        target_model=shell,
        checkpoint_source=source,
        target_submodule=shell.holder,
        device=destination,
    )

    holder = shell.holder
    expected = torch.tensor([[0., 3., 6.], [1., 4., 7.], [2., 5., 8.]])
    assert holder.anchor.device == holder.transposed.device == holder.row.device == destination
    torch.testing.assert_close(holder.transposed.cpu(), expected)
    torch.testing.assert_close(holder.row.cpu(), torch.tensor([3., 4., 5.]))
    assert holder.transposed.untyped_storage()._cdata == holder.row.untyped_storage()._cdata


def test_recursive_lazy_separates_checkpoint_value_from_materialized_aliases(tmp_path):
    checkpoint_value = torch.full((4,), 42.0)
    config = _ContractConfig()
    _write_checkpoint(tmp_path, config, {"holder.persistent": checkpoint_value})
    source = _open_source(tmp_path)
    model = _DerivedFirstModel(config)
    derived = model.holder.derived

    materialize_submodule_from_source(
        target_model=model,
        checkpoint_source=source,
        target_submodule=model.holder,
        device=torch.device("cpu"),
    )

    holder = model.holder
    assert holder.derived is holder.derived_alias is derived
    torch.testing.assert_close(holder.derived, torch.arange(4, dtype=torch.float32))
    torch.testing.assert_close(holder.persistent, checkpoint_value)
    assert holder.persistent.untyped_storage()._cdata != derived.untyped_storage()._cdata


def test_declared_initializer_owns_its_sliced_alias():
    class _DeclaredAliasedBuffers(nn.Module):
        NON_PERSISTENT_BUFFER_OWNERS = {"values": "_initialize_values"}

        def __init__(self):
            super().__init__()
            values = torch.arange(5, dtype=torch.float32)
            self.register_buffer("values", values, persistent=False)
            self.register_buffer("tail", values[2:], persistent=False)

        def _initialize_values(self, target):
            target.fill_(33.0)

    with torch.device("meta"):
        module = _DeclaredAliasedBuffers()
    _move_missing_keys_from_meta_to_device(module, set())

    torch.testing.assert_close(module.values, torch.full((5,), 33.0))
    torch.testing.assert_close(module.tail, torch.full((3,), 33.0))
    assert module.values.untyped_storage()._cdata == module.tail.untyped_storage()._cdata


@pytest.mark.parametrize("shared_owner", [False, True], ids=["nested", "shared"])
def test_resolver_uses_nearest_ancestor_config_for_nested_owner(shared_owner):
    class _SubConfig:
        num_positions = 6

        def __init__(self, start):
            self.start = start

    class _CompositeConfig:
        pass

    class _NestedBuffers(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.register_buffer(
                "position_ids",
                torch.arange(config.start, config.start + config.num_positions),
                persistent=False,
            )

    class _Decoder(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.holder = _NestedBuffers(config)

    class _CompositeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _CompositeConfig()
            decoder = _Decoder(_SubConfig(start=0))
            if shared_owner:
                self.other_decoder = _Decoder(_SubConfig(start=10))
                self.other_decoder.holder = decoder.holder
            self.decoder = decoder

    with torch.device("meta"):
        model = _CompositeModel()
    holder = model.decoder.holder
    requests = [
        NonPersistentBufferRequest(
            "decoder.holder",
            holder,
            "position_ids",
            holder.position_ids,
        )
    ]

    values = resolve_non_persistent_buffers(
        requests,
        target_model=model,
        fallback_config=model.config,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(
        values[0],
        torch.arange(6),
    )
