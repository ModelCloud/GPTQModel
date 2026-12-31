# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A sharded GPTQ save preserves the previous publication until staging succeeds."""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    QuantizeConfig,
    SaveConfig,
    ShardConfig,
)
from gptqmodel.quantization.config import META_FIELD_EXPORT_ID
from gptqmodel.utils import model as writer_utils
from tests.test_resave_preserves_checkpoint_dtypes_4379 import CALIBRATION, _tiny_source


def _quantize(source, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        _tiny_source(source)
    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False),
        ),
        backend=BACKEND.TORCH,
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)
    return model


def _files(output):
    return {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}


def _export_id(output):
    sidecar = json.loads((output / "quantize_config.json").read_text())
    return sidecar["meta"][META_FIELD_EXPORT_ID]


@pytest.mark.parametrize("split_by", [None, "layer"])
def test_interrupted_shard_write_preserves_previous_generation(tmp_path, monkeypatch, split_by):
    old = _quantize(tmp_path / "dense-old", 17)
    new = _quantize(tmp_path / "dense-new", 23)
    output = tmp_path / "quant"
    old.save(str(output), config=SaveConfig(shard=ShardConfig(layout=split_by or "flat", max_shard_size=1024)))
    previous = _files(output)
    old_id = _export_id(output)

    real_write = writer_utils._write_shard_file
    attempted = []

    def fail_second(path, *args, **kwargs):
        attempted.append(Path(path).name)
        if len(attempted) == 2:
            raise OSError("second shard write failed")
        return real_write(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(writer_utils, "_write_shard_file", fail_second)
        with pytest.raises(OSError, match="second shard write failed"):
            new.save(str(output), config=SaveConfig(shard=ShardConfig(layout=split_by or "flat", max_shard_size=1024)))

    assert len(attempted) == 2
    assert _files(output) == previous

    new.save(str(output), config=SaveConfig(shard=ShardConfig(layout=split_by or "flat", max_shard_size=1024)))
    assert _export_id(output) != old_id
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    tokens = torch.tensor([[1, 4, 6, 2]])
    with torch.inference_mode():
        assert torch.equal(reloaded.model(tokens, use_cache=False).logits, new.model(tokens, use_cache=False).logits)


@pytest.mark.parametrize("split_by, shard_size", [(None, 1024), ("layer", 1024), (None, None)])
def test_unchanged_save_authenticates_existing_shards(tmp_path, monkeypatch, split_by, shard_size):
    model = _quantize(tmp_path / "dense", 44)
    output = tmp_path / "quant"
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout=split_by or "flat", max_shard_size=shard_size)))
    old_id = _export_id(output)
    previous_shards = {name: value for name, value in _files(output).items() if name.suffix == ".safetensors"}

    writes = []
    real_write = writer_utils._write_shard_file

    def observe_write(path, *args, **kwargs):
        writes.append(Path(path).name)
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(writer_utils, "_write_shard_file", observe_write)
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout=split_by or "flat", max_shard_size=shard_size)))

    assert _export_id(output) == old_id
    assert not writes
    assert {name: value for name, value in _files(output).items() if name.suffix == ".safetensors"} == previous_shards


def test_failed_publish_restores_previously_installed_files(tmp_path, monkeypatch):
    old = _quantize(tmp_path / "dense-old", 6)
    new = _quantize(tmp_path / "dense-new", 7)
    output = tmp_path / "quant"
    old.save(str(output), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=1024)))
    previous = _files(output)
    real_replace = writer_utils.os.replace
    visible = []

    def fail_second_visible_shard(source, destination):
        source = Path(source)
        destination = Path(destination)
        if (
            destination.parent == output
            and not source.parent.name.startswith(".gptqmodel-rollback-")
            and destination.suffix == ".safetensors"
        ):
            visible.append(destination)
            if len(visible) == 2:
                raise OSError("publish interrupted")
        return real_replace(source, destination)

    monkeypatch.setattr(writer_utils.os, "replace", fail_second_visible_shard)
    with pytest.raises(OSError, match="publish interrupted"):
        new.save(str(output), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=1024)))

    assert len(visible) == 2
    assert _files(output) == previous
