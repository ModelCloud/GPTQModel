# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for #9709: never publish the live offload tree.

``save()`` must reject a destination that contains the offload root backing the
in-session file-mapped modules. Otherwise the checkpoint directory receives a
second full copy of every packed weight under ``run-<uuid>/`` and the writer's
cleanup can race the live mappings.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from test_tiny_moe_quant_smoke import _build_calibration_dataset, _build_local_tokenizer
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.weight_loader import Placement


@pytest.fixture(scope="module")
def tiny_native(tmp_path_factory):
    root = tmp_path_factory.mktemp("native")
    torch.manual_seed(1234)
    config = LlamaConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    LlamaForCausalLM(config).save_pretrained(root)
    tokenizer = _build_local_tokenizer(root)
    return root, _build_calibration_dataset(tokenizer)


def _quantize(native: Path, calibration, offload_path):
    torch.manual_seed(1234)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=True, path=None if offload_path is None else str(offload_path)),
    )
    model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    return model


def _assert_no_checkpoint_files(directory: Path) -> None:
    for name in ("model.safetensors", "config.json", "quantize_config.json"):
        assert not (directory / name).exists(), f"save wrote {name} before validating"


def test_save_rejects_offload_root_equal_to_destination(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "checkpoint"
    model = _quantize(native, calibration, destination)

    with pytest.raises(ValueError, match="offload root") as error:
        model.save(str(destination))

    message = str(error.value)
    assert str(destination) in message
    _assert_no_checkpoint_files(destination)


def test_save_rejects_offload_root_nested_in_destination(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "checkpoint"
    offload_root = destination / "offload"
    model = _quantize(native, calibration, offload_root)

    with pytest.raises(ValueError, match="offload root") as error:
        model.save(str(destination))

    message = str(error.value)
    assert str(destination) in message
    _assert_no_checkpoint_files(destination)


def test_save_rejects_symlinked_offload_root_inside_destination(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "checkpoint"
    real_offload = destination / "real-offload"
    real_offload.mkdir(parents=True)
    link = tmp_path / "offload-link"
    link.symlink_to(real_offload, target_is_directory=True)
    model = _quantize(native, calibration, link)

    with pytest.raises(ValueError, match="offload root"):
        model.save(str(destination))

    _assert_no_checkpoint_files(destination)


def test_save_allows_offload_root_outside_destination(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "checkpoint"
    model = _quantize(native, calibration, tmp_path / "offload")

    model.save(str(destination))

    assert (destination / "model.safetensors").is_file()
    assert (destination / "config.json").is_file()


def test_save_allows_auto_temp_offload_root(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "checkpoint"
    model = _quantize(native, calibration, None)

    model.save(str(destination))

    assert (destination / "model.safetensors").is_file()


def test_save_after_disk_placement_load_succeeds(tmp_path, tiny_native):
    native, calibration = tiny_native
    first = tmp_path / "first"
    _quantize(native, calibration, tmp_path / "offload-a").save(str(first))

    model = GPTQModel.load(
        str(first),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(plan=Placement({"": "disk>cpu"}, offload_dir=str(tmp_path / "offload-b"))),
    )
    destination = tmp_path / "resaved"
    model.save(str(destination))

    assert (destination / "model.safetensors").is_file()
    assert (destination / "config.json").is_file()


def test_save_rejects_file_backed_modules_inside_destination(tmp_path, tiny_native):
    native, calibration = tiny_native
    destination = tmp_path / "destination"
    torch.manual_seed(1234)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    # A caller can file-back a module itself (the same layout the quantizer
    # writes). The backing file must not end up inside the export directory.
    from gptqmodel.utils.offload import offload_to_disk

    target = dict(model.model.named_modules())["model.layers.0.self_attn.q"]
    offload_to_disk(
        target,
        model.model,
        disk_path=str(destination / "offload"),
        force=True,
    )

    with pytest.raises(ValueError, match="file-backed") as error:
        model.save(str(destination))

    assert str(destination) in str(error.value)
    _assert_no_checkpoint_files(destination)
