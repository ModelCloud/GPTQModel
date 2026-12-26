# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import types

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.looper.checkpoint_store import CheckpointError
from gptqmodel.looper.gptq_checkpoint import _source_identity
from gptqmodel.models.writer import (
    _copy_declared_checkpoint_auxiliary_files,
    _save_module_replacement_safetensors,
)
from gptqmodel.utils.checkpoint_paths import (
    CheckpointPathError,
    assert_auxiliary_copy_allowed,
    assert_source_read_allowed,
    resolve_checkpoint_path,
    validate_relative_checkpoint_path,
)
from gptqmodel.utils.model import copy_py_files
from gptqmodel.weight_loader.session import CheckpointSession


@pytest.mark.parametrize(
    "name",
    [
        "",
        "/absolute/model.safetensors",
        "../outside.safetensors",
        "model.layers.0/../../outside.safetensors",
        "model.layers.0/./layer.safetensors",
        "model.layers.0//layer.safetensors",
        "model\\layers\\0\\layer.safetensors",
        "model.layers.0/\x00layer.safetensors",
    ],
)
def test_validate_relative_checkpoint_path_rejects_unsafe_names(name):
    with pytest.raises(CheckpointPathError):
        validate_relative_checkpoint_path(name)


def test_validate_relative_checkpoint_path_accepts_nested_shard():
    assert validate_relative_checkpoint_path("model.layers.0/layer.safetensors") == (
        "model.layers.0/layer.safetensors"
    )


def test_resolve_checkpoint_path_rejects_escape(tmp_path):
    with pytest.raises(CheckpointPathError):
        resolve_checkpoint_path(tmp_path, "../outside.safetensors")


def _write_index(root, weight_map):
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}), encoding="utf-8"
    )


def _write_safetensors_shard(path):
    save_file({"model.layers.0.weight": torch.zeros(1)}, str(path))
    return path.read_bytes()


@pytest.mark.parametrize(
    "shard_name",
    ["../outside.safetensors", "/tmp/gptqmodel-victim/outside.safetensors"],
)
def test_quantized_checkpoint_source_rejects_unsafe_weight_map(tmp_path, shard_name):
    source = tmp_path / "source"
    _write_index(source, {"model.layers.0.weight": shard_name})

    with pytest.raises(CheckpointPathError):
        CheckpointSession(str(source))


@pytest.mark.parametrize(
    "shard_name",
    ["../outside.safetensors", "/tmp/gptqmodel-victim/outside.safetensors"],
)
def test_lazy_turtle_weight_map_rejects_unsafe_shard(tmp_path, shard_name):
    source = tmp_path / "source"
    _write_index(source, {"model.layers.0.weight": shard_name})

    with pytest.raises(CheckpointPathError):
        CheckpointSession(str(source))


@pytest.mark.parametrize(
    "shard_name",
    ["../outside.safetensors", "/tmp/gptqmodel-victim/outside.safetensors"],
)
def test_module_replacement_rejects_unsafe_weight_map(tmp_path, shard_name):
    source = tmp_path / "source"
    source.mkdir()
    save_file(
        {"model.layers.0.weight": torch.ones(2, 2)},
        str(source / "model-00001-of-00001.safetensors"),
    )

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
    model.config = types.SimpleNamespace(tie_word_embeddings=False)
    checkpoint_source = types.SimpleNamespace(
        weight_map={"model.layers.0.weight": shard_name},
        root=str(source),
        index_filename="model.safetensors.index.json",
    )
    save_dir = tmp_path / "out"
    save_dir.mkdir()

    with pytest.raises(CheckpointPathError):
        _save_module_replacement_safetensors(
            model,
            checkpoint_source,
            ["model.layers.0"],
            save_dir=str(save_dir),
            metadata={"format": "pt"},
        )

    assert list(save_dir.iterdir()) == []
    assert not (tmp_path / "outside.safetensors").exists()


def test_auxiliary_symlink_escape_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    secret = tmp_path / "id_rsa"
    secret.write_text("private key", encoding="utf-8")
    os.symlink(secret, source / "README.md")

    with pytest.raises(CheckpointPathError):
        assert_auxiliary_copy_allowed(str(source), str(source / "README.md"))


def test_declared_auxiliary_file_copy_rejects_symlink_escape(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    secret = tmp_path / "id_rsa"
    secret.write_text("private key", encoding="utf-8")
    os.symlink(secret, source / "spk_dict.pt")
    owner = types.SimpleNamespace(
        model_local_path=str(source),
        checkpoint_auxiliary_files=("spk_dict.pt",),
    )
    save_dir = tmp_path / "out"

    with pytest.raises(CheckpointPathError):
        _copy_declared_checkpoint_auxiliary_files(owner, str(save_dir))

    assert not (save_dir / "spk_dict.pt").exists()


# Independent literals: the files the removed Gemma `copy_checkpoint_auxiliary_files_for_save`
# hooks copied (silently skipping absent ones) and the Qwen2.5-Omni declaration (warns).
_DECLARED_AUXILIARY_FILES = {
    "gemma3": (("preprocessor_config.json", "processor_config.json", "tokenizer_config.json"), False),
    "gemma4": (("preprocessor_config.json", "processor_config.json"), False),
    "gemma4_unified": (("preprocessor_config.json", "processor_config.json"), False),
    "qwen2_5_omni": (("spk_dict.pt",), True),
}


@pytest.mark.parametrize("model_type", sorted(_DECLARED_AUXILIARY_FILES))
def test_declared_auxiliary_files_copy_exactly_the_declared_set(tmp_path, monkeypatch, model_type):
    import gptqmodel.models.writer as writer_module
    from gptqmodel.models.auto import MODEL_MAP

    expected, warns = _DECLARED_AUXILIARY_FILES[model_type]
    definition = MODEL_MAP[model_type]
    full_source, empty_source, full, empty = (tmp_path / name for name in ("src", "empty_src", "full", "empty"))
    for directory in (full_source, empty_source, full, empty):
        directory.mkdir()
    for name in {name for names, _ in _DECLARED_AUXILIARY_FILES.values() for name in names} | {"tokenizer.model"}:
        (full_source / name).write_text(name, encoding="utf-8")
    owner = types.SimpleNamespace(
        model_local_path=str(full_source),
        checkpoint_auxiliary_files=definition.checkpoint_auxiliary_files,
        warn_missing_checkpoint_auxiliary_files=definition.warn_missing_checkpoint_auxiliary_files,
    )

    assert _copy_declared_checkpoint_auxiliary_files(owner, str(full)) == list(expected)
    assert {path.name: path.read_text(encoding="utf-8") for path in full.iterdir()} == {n: n for n in expected}

    # An absent file is skipped; only a definition whose runtime needs it warns.
    warnings = []
    monkeypatch.setattr(writer_module.log, "warn", lambda message, *a, **k: warnings.append(message))
    owner.model_local_path = str(empty_source)
    assert _copy_declared_checkpoint_auxiliary_files(owner, str(empty)) == []
    assert not list(empty.iterdir())
    assert len(warnings) == (len(expected) if warns else 0)


def test_no_definition_keeps_a_custom_auxiliary_copy_hook():
    """The writer copies only declared files, so a per-definition copy hook would be dead code."""

    from gptqmodel.models.auto import MODEL_MAP

    assert [n for n, d in MODEL_MAP.items() if hasattr(d, "copy_checkpoint_auxiliary_files_for_save")] == []


def test_auxiliary_hf_blob_symlink_allowed(tmp_path):
    hub = tmp_path / "hub"
    blob = hub / "blobs" / "abc"
    snapshot = hub / "snapshots" / "rev"
    blob.parent.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob.write_text("readme", encoding="utf-8")
    os.symlink(os.path.join("..", "..", "blobs", "abc"), snapshot / "README.md")

    assert_auxiliary_copy_allowed(str(snapshot), str(snapshot / "README.md"))


def test_source_identity_accepts_hf_snapshot_symlinks(tmp_path):
    hub = tmp_path / "hub"
    blobs = hub / "blobs"
    snapshot = hub / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)

    contents = {"config.json": b"{}"}
    (blobs / "config.json").write_bytes(contents["config.json"])
    contents["model-00001-of-00001.safetensors"] = _write_safetensors_shard(
        blobs / "model-00001-of-00001.safetensors"
    )
    for name in contents:
        os.symlink(os.path.join("..", "..", "blobs", name), snapshot / name)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    identity = _source_identity(types.SimpleNamespace(model_local_path=str(snapshot)))

    assert identity == {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in contents.items()
    }


def _shared_blob_snapshot(tmp_path, *, escape=False):
    """Build the two-hop HF cache layout from #6150.

    ``snapshots/<rev>/tokenizer.json -> repo/blobs/<etag>`` and
    ``repo/blobs/<etag> -> <cache>/blobs/<2-hex>/<hash>``.
    """

    cache = tmp_path / "hub"
    repo = cache / "models--Qwen--Qwen3-0.6B"
    snapshot = repo / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir(parents=True)

    if escape:
        blob = tmp_path / "outside" / "secret"
        blob.parent.mkdir(parents=True)
        blob.write_text("weights", encoding="utf-8")
        second_hop = str(blob)
    else:
        blob = cache / "blobs" / "bb" / ("b" * 64)
        blob.parent.mkdir(parents=True)
        blob.write_text("weights", encoding="utf-8")
        second_hop = os.path.join("..", "..", "blobs", "bb", "b" * 64)

    os.symlink(second_hop, repo / "blobs" / "etag")
    os.symlink(os.path.join("..", "..", "blobs", "etag"), snapshot / "tokenizer.json")
    return snapshot, snapshot / "tokenizer.json"


def test_hf_shared_blob_two_hop_chain_allowed(tmp_path):
    """A cache-wide shared blob link is accepted through its two-hop chain."""

    snapshot, path = _shared_blob_snapshot(tmp_path)

    assert_source_read_allowed(str(snapshot), str(path))
    assert_auxiliary_copy_allowed(str(snapshot), str(path))


def test_hf_shared_blob_chain_escape_rejected(tmp_path):
    """The second hop may not leave the shared blob store."""

    snapshot, path = _shared_blob_snapshot(tmp_path, escape=True)

    with pytest.raises(CheckpointPathError):
        assert_source_read_allowed(str(snapshot), str(path))
    with pytest.raises(CheckpointPathError):
        assert_auxiliary_copy_allowed(str(snapshot), str(path))


def test_hf_shared_blob_direct_link_rejected(tmp_path):
    """Skipping the per-repo blob hop is not a Hugging Face cache layout."""

    cache = tmp_path / "hub"
    snapshot = cache / "models--Qwen--Qwen3-0.6B" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    blob = cache / "blobs" / "bb" / ("b" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_text("weights", encoding="utf-8")
    os.symlink(
        os.path.join("..", "..", "..", "blobs", "bb", "b" * 64),
        snapshot / "tokenizer.json",
    )

    with pytest.raises(CheckpointPathError):
        assert_source_read_allowed(str(snapshot), str(snapshot / "tokenizer.json"))


def test_source_identity_accepts_hf_shared_blob_symlinks(tmp_path):
    """The checkpointed-quantization hashing path accepts the shared store."""

    cache = tmp_path / "hub"
    repo = cache / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snapshot = repo / "snapshots" / "rev"
    (repo / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    shared = cache / "blobs" / "bb"
    shared.mkdir(parents=True)

    contents = {"config.json": b"{}"}
    (shared / "config.json-hash").write_bytes(contents["config.json"])
    contents["model-00001-of-00001.safetensors"] = _write_safetensors_shard(
        shared / "model-00001-of-00001.safetensors-hash"
    )
    for name in contents:
        os.symlink(os.path.join("..", "..", "blobs", "bb", name + "-hash"), repo / "blobs" / name)
        os.symlink(os.path.join("..", "..", "blobs", name), snapshot / name)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    identity = _source_identity(types.SimpleNamespace(model_local_path=str(snapshot)))

    assert identity == {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in contents.items()
    }


@pytest.mark.parametrize(
    "shard_name",
    ["../outside.safetensors", "/tmp/gptqmodel-victim/outside.safetensors"],
)
def test_source_identity_rejects_unsafe_shard_names(tmp_path, shard_name):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    _write_index(source, {"model.layers.0.weight": shard_name})

    with pytest.raises(CheckpointPathError, match="Unsafe checkpoint weight_map shard"):
        _source_identity(types.SimpleNamespace(model_local_path=str(source)))


def test_source_identity_rejects_symlink_outside_source_tree(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    secret = tmp_path / "secret"
    _write_safetensors_shard(secret)
    os.symlink(secret, source / "model.safetensors")

    with pytest.raises(CheckpointError, match="resolves outside the checkpoint tree"):
        _source_identity(types.SimpleNamespace(model_local_path=str(source)))


def test_source_identity_rejects_symlinked_directory_outside_source_tree(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_safetensors_shard(outside / "shard.safetensors")
    os.symlink(outside, source / "nested")
    _write_index(source, {"model.layers.0.weight": "nested/shard.safetensors"})

    with pytest.raises(CheckpointPathError, match="resolves outside the checkpoint tree"):
        _source_identity(types.SimpleNamespace(model_local_path=str(source)))


def test_copy_py_files_rejects_symlink_escape(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    secret = tmp_path / "secret.py"
    secret.write_text("TOKEN = 'secret'\n", encoding="utf-8")
    os.symlink(secret, source / "custom.py")
    save_dir = tmp_path / "out"

    with pytest.raises(CheckpointPathError):
        copy_py_files(str(save_dir), model_id_or_path=str(source))

    assert not (save_dir / "custom.py").exists()


def test_shared_blob_store_requires_contained_physical_target(tmp_path):
    snapshot, path = _shared_blob_snapshot(tmp_path)
    prefix = tmp_path / "hub" / "blobs" / "bb"
    outside = tmp_path / "other-store"
    prefix.rename(outside)
    prefix.symlink_to(outside, target_is_directory=True)
    with pytest.raises(CheckpointPathError):
        assert_source_read_allowed(str(snapshot), str(path))
