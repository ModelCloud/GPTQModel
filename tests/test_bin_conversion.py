# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models import loader
from gptqmodel.utils.artifact_security import UnsafeModelArtifactError, validate_tensor_files
from gptqmodel.utils.checkpoint_paths import CheckpointPathError
from gptqmodel.utils.safe import safetensors_load_file
from tests.test_llama_local_port import local_model
from tests.tiny_tokenizer import write_tiny_tokenizer


def _forbid_unpickling(*args, **kwargs):
    pytest.fail("legacy bin conversion called torch.load")


def _write_index(root, weights):
    (root / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": weights}))


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    model = local_model("llama", max_position_embeddings=64)
    model.config.save(root)
    write_tiny_tokenizer(root, vocab_size=64, texts=["legacy model test"])
    return root, model


@pytest.mark.parametrize("sharded", [False, True])
def test_load_bin_locally_or_in_cached_subfolder(checkpoint, monkeypatch, sharded):
    root, model = checkpoint
    weights = model.state_dict()
    legacy = root / "pytorch_model.bin"
    if sharded:
        names = list(weights)
        owners = {}
        cached_repo = root.parent / "models--example--model"
        cached_blobs = cached_repo / "blobs"
        cached_blobs.mkdir(parents=True)
        revision = "e" * 40
        snapshot = cached_repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        root = root.rename(snapshot / "source")
        for index, new_names in enumerate((names[::2], names[1::2])):
            shard = f"weights-{index}.bin"
            torch.save({name: weights[name] for name in new_names}, cached_blobs / shard)
            (root / shard).symlink_to(cached_blobs / shard)
            owners.update((name, shard) for name in new_names)
        _write_index(root, owners)

        def snapshot_download(repo_id, *, revision=None, local_files_only=None, **kwargs):
            assert repo_id == "example/model" and revision == "e" * 40 and local_files_only
            return str(snapshot)

        monkeypatch.setattr(loader, "snapshot_download", snapshot_download)
        # The config reader has a separate offline local-cache lookup before it
        # hands off to the snapshot resolver. Build that standard cache layout.
        source = "example/model"
        selection = {"hub": HubConfig(subfolder="source", revision=revision, cache_dir=str(cached_repo.parent), offline=True)}
        complete = root / "model.safetensors.index.json"
    else:
        torch.save(weights, legacy)
        source, selection = root, {}
        complete = root / "model.safetensors"
    monkeypatch.setattr(torch, "load", _forbid_unpickling)
    with pytest.raises(UnsafeModelArtifactError, match="convert the checkpoint to safetensors first"):
        GPTQModel.load(source, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, **selection)
    assert not complete.exists()
    loaded = GPTQModel.load(
        source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH,
        convert_bin=True, **selection,
    )
    tokens = torch.tensor([[1, 19, 7, 8]])
    with torch.no_grad():
        expected = model(tokens).logits
        torch.testing.assert_close(loaded.model(tokens).logits, expected, rtol=0, atol=0)
    assert complete.is_file()
    before = complete.stat().st_mtime_ns
    # A stale monolithic bin must not outrank a converted safetensors index.
    if sharded:
        (root / "pytorch_model.bin").write_bytes(b"stale monolithic copy")
    monkeypatch.setattr(SafeTensors, "convert_pytorch_zip", _forbid_unpickling)
    for enabled in (False, True):
        reopened = GPTQModel.load(
            source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH,
            convert_bin=enabled, **selection,
        )
        with torch.no_grad():
            torch.testing.assert_close(reopened.model(tokens).logits, expected, rtol=0, atol=0)
    assert complete.stat().st_mtime_ns == before


def test_legacy_bin_with_quantization_and_packed_reload(checkpoint, monkeypatch):
    root, model = checkpoint
    torch.save(model.state_dict(), root / "pytorch_model.bin")
    monkeypatch.setattr(torch, "load", _forbid_unpickling)
    cfg = GPTQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True))
    kwargs = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapped = GPTQModel.load(root, quantization=cfg, convert_bin=True, **kwargs)
    ids = [1, 8, 9, 10, 11, 12]
    batch = {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}
    wrapped.quantize(CalibrationConfig(dataset=[batch], min_length=1), backend=BACKEND.TORCH)
    packed = root.parent / "packed"
    wrapped.save(packed)
    normal = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), **kwargs)
    path = packed / "model.safetensors"
    torch.save(safetensors_load_file(path), packed / "pytorch_model.bin")
    path.unlink()
    legacy = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), convert_bin=True, **kwargs)
    assert legacy.quantized and path.exists()
    with torch.no_grad():
        inputs = torch.tensor([ids])
        torch.testing.assert_close(legacy.model(inputs).logits, normal.model(inputs).logits, rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["missing_key", "extra_key", "traversal", "duplicate_name", "outside_link"])
def test_bad_bin_index_never_publishes_partial_weights(tmp_path, problem):
    root = tmp_path / "model"
    root.mkdir()
    torch.save({"first": torch.ones(2)}, root / "first.bin")
    torch.save({"second": torch.zeros(2)}, root / "second.bin")
    weights = {"first": "first.bin", "second": "second.bin"}
    if problem == "missing_key":
        torch.save({"other": torch.zeros(2)}, root / "second.bin")
    elif problem == "extra_key":
        torch.save({"second": torch.zeros(2), "other": torch.ones(2)}, root / "second.bin")
    elif problem == "traversal":
        weights["second"] = "../second.bin"
    elif problem == "outside_link":
        outside = (root / "second.bin").rename(tmp_path / "second.bin")
        (root / "second.bin").symlink_to(outside)
    _write_index(root, weights)
    if problem == "duplicate_name":
        (root / "pytorch_model.bin.index.json").write_text(
            '{"weight_map":{"first":"first.bin","first":"second.bin","second":"second.bin"}}'
        )
    with pytest.raises((UnsafeModelArtifactError, CheckpointPathError)):
        validate_tensor_files(root, convert_bin=True)
    assert not list(root.glob("*.safetensors*"))
    assert not list(root.glob("gptqmodel-converted-bin-*"))


def test_concurrent_conversion_publishes_once(tmp_path, monkeypatch):
    old = tmp_path / "pytorch_model.bin"
    torch.save({"weight": torch.arange(16)}, old)
    start = Barrier(2, timeout=10)
    calls = []
    convert = SafeTensors.convert_pytorch_zip

    def record(src, dst, **kwargs):
        calls.append(src)
        return convert(src, dst, **kwargs)

    monkeypatch.setattr(SafeTensors, "convert_pytorch_zip", record)

    def validate():
        start.wait()
        validate_tensor_files(tmp_path, convert_bin=True)

    with ThreadPoolExecutor(2) as threads:
        jobs = [threads.submit(validate) for _ in range(2)]
        for job in jobs:
            job.result(timeout=15)
    assert calls == [old]
    assert old.is_file()
    torch.testing.assert_close(safetensors_load_file(tmp_path / "model.safetensors")["weight"], torch.arange(16))


def test_legacy_conversion_flag_is_boolean():
    with pytest.raises(TypeError, match="convert_bin must be bool"):
        GPTQModel.load("checkpoint", convert_bin="false")
