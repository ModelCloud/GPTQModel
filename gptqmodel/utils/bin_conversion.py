# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Publish a reusable safetensors checkpoint from an opted-in legacy source."""

import json
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

from datashoal import SafeTensors

from .._file_lock import FileLock
from .artifact_security import UnsafeModelArtifactError, _read_json
from .checkpoint_paths import assert_source_read_allowed, validate_relative_checkpoint_path


_BIN = "pytorch_model.bin"
_BIN_INDEX = _BIN + ".index.json"
_SAFE = "model.safetensors"
_SAFE_INDEX = _SAFE + ".index.json"


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate legacy checkpoint index key")
    return result


def _legacy_shards(root, index):
    metadata = _read_json(index, root, object_pairs_hook=_unique_object)
    weights = metadata.get("weight_map") if isinstance(metadata, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise UnsafeModelArtifactError(f"Legacy checkpoint index {str(index)!r} has no tensor map")
    shards = {}
    for name, shard in weights.items():
        validate_relative_checkpoint_path(shard, kind="legacy checkpoint shard")
        if Path(shard).suffix != ".bin":
            raise UnsafeModelArtifactError("Legacy checkpoint index must name only .bin shards")
        source = root / shard
        assert_source_read_allowed(str(root), str(source), kind="legacy checkpoint shard")
        shards.setdefault(source, set()).add(name)
    return shards


def _convert_shard(root, source, target, expected_keys=None):
    assert_source_read_allowed(str(root), str(source), kind="legacy checkpoint shard")
    try:
        return SafeTensors.convert_pytorch_zip(source, target, expected_keys=expected_keys, durable=True)
    except (OSError, ValueError) as exc:
        raise UnsafeModelArtifactError(f"Could not convert legacy checkpoint {str(source)!r}: {exc}") from exc


def _publish(root, single, index):
    # Stage in the destination filesystem. The single file or the index is the
    # commit point, and a hard link publishes it without clobbering a winner.
    staging = Path(mkdtemp(prefix="gptqmodel-converted-bin-", dir=root))
    retain_shards = False
    try:
        if not index.is_file():
            _convert_shard(root, single, staging / _SAFE)
            os.link(staging / _SAFE, root / _SAFE)
            return
        groups = _legacy_shards(root, index)
        weight_map = {}
        total_size = 0
        for number, (source, names) in enumerate(sorted(groups.items()), start=1):
            shard = f"model-{number:05d}-of-{len(groups):05d}.safetensors"
            sizes = _convert_shard(root, source, staging / shard, expected_keys=names)
            weight_map.update((name, f"{staging.name}/{shard}") for name in sizes)
            total_size += sum(sizes.values())
        with (staging / "index.json").open("x", encoding="utf-8") as file:
            json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, file)
            file.flush()
            os.fsync(file.fileno())
        # If interrupted during publication, keep any shards the index may
        # already reference. An OS error guarantees the link was not created.
        retain_shards = True
        try:
            os.link(staging / "index.json", root / _SAFE_INDEX)
        except OSError:
            retain_shards = False
            raise
    except FileExistsError:
        # A concurrent writer published the entry point. The caller validates it.
        pass
    finally:
        if not retain_shards:
            shutil.rmtree(staging)


def convert_legacy_bin(root):
    """Make a canonical safetensors source beside the selected local checkpoint."""
    single, index = root / _BIN, root / _BIN_INDEX
    if not (single.is_file() or index.is_file()):
        return False
    lock = root / ".gptqmodel-bin-conversion.lock"
    if lock.is_symlink() or (lock.exists() and not lock.is_file()):
        raise UnsafeModelArtifactError("Legacy checkpoint conversion lock must be a regular local file")
    with FileLock(lock, timeout=3600):
        if not ((root / _SAFE).is_file() or (root / _SAFE_INDEX).is_file()):
            _publish(root, single, index)
    return True
