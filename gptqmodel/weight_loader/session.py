# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``CheckpointSession``: one selected checkpoint, opened once.

A session is built once per selected checkpoint directory (or explicit
``*.safetensors`` / ``*.safetensors.index.json`` file). It owns the
``tensor name -> shard`` map, validates every shard name against the checkpoint
root (no absolute or ``..`` entry, no read outside the source), and reads
tensors through :mod:`.reader`'s targeted mmaps. Shard headers are parsed once
per file version (:func:`.safety.parse_safetensors` caches them) and every read
maps only the requested tensor's bytes.

It replaces the private ``_weight_map`` / ``model_local_path`` /
``_index_filename`` attributes that LazyTurtle and the module-replacement saver
exposed.
"""

from __future__ import annotations

import json
import os
from bisect import bisect_left
from typing import Dict, Iterable, List, Optional

import torch

from .reader import CheckpointIndex, TensorRef
from .safety import UnsafeCheckpointError, parse_safetensors


__all__ = ["CheckpointSession"]

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


class CheckpointSession:
    """Shard map and targeted reads for one safetensors checkpoint."""

    def __init__(self, src: str | os.PathLike[str], *, index_from_shard_headers: bool = False):
        from ..utils.checkpoint_paths import assert_source_read_allowed, validate_relative_checkpoint_path

        path = os.fspath(src)
        checkpoint_file = os.path.abspath(self._discover(path) if os.path.isdir(path) else path)
        # The selected file's directory is the root every shard name is joined to.
        self.root: str = os.path.dirname(checkpoint_file)
        self.index_filename: Optional[str] = None
        if checkpoint_file.endswith(".safetensors.index.json"):
            with open(checkpoint_file, encoding="utf-8") as handle:
                index = json.load(handle)
            weight_map = index.get("weight_map", {}) if isinstance(index, dict) else {}
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid safetensors index: {checkpoint_file}")
            # Shard names are later joined to an output directory. Reject an
            # absolute or `..` entry here so every consumer sees a contained
            # relative name; HF blob symlinks are resolved by the reader.
            shards = tuple(dict.fromkeys(weight_map.values()))
            for filename in shards:
                validate_relative_checkpoint_path(filename, kind="checkpoint weight_map shard")
                assert_source_read_allowed(self.root, os.path.join(self.root, filename), kind="checkpoint shard")
            self.weight_map: Dict[str, str] = {str(name): str(filename) for name, filename in weight_map.items()}
            self.index_filename = os.path.basename(checkpoint_file)
            # Validate every shard header up front (no tensor bytes are read).
            headers = {filename: parse_safetensors(self.shard_path(filename)) for filename in shards}
            if index_from_shard_headers:
                self._index_validated_shard_owners(headers)
        elif checkpoint_file.endswith(".safetensors"):
            keys = list(parse_safetensors(checkpoint_file).wire.tensors)
            if not keys:
                raise ValueError(f"No tensors found in safetensors file: {checkpoint_file}")
            self.weight_map = dict.fromkeys(keys, os.path.basename(checkpoint_file))
        else:
            raise UnsafeCheckpointError(f"{checkpoint_file}: not a safetensors checkpoint.")
        self._tensor_names = tuple(sorted(self.weight_map))
        self._tensor_name_order = {name: index for index, name in enumerate(self.weight_map)}
        self._indexes: Dict[str, CheckpointIndex] = {}

    def _index_validated_shard_owners(self, headers):
        owners = {}
        for shard, header in headers.items():
            for name in header.wire.tensors:
                if name in owners:
                    raise ValueError(f"Tensor {name!r} occurs in both {owners[name]!r} and {shard!r}")
                owners[name] = shard
        if owners.keys() != self.weight_map.keys():
            raise ValueError("The shard headers and checkpoint index declare different tensor names")
        self.weight_map = {name: owners[name] for name in self.weight_map}

    @staticmethod
    def _discover(root: str):
        from .loader import _checkpoint_directory_candidate

        resolved = _checkpoint_directory_candidate(root)
        if resolved is None:
            raise UnsafeCheckpointError(
                f"{root}: no safetensors weights. GPT-QModel does not load pickle "
                "checkpoints (.bin/.pt/.pth/.ckpt); convert the checkpoint to safetensors first."
            )
        return resolved

    # ------------------------------------------------------------------ lookup
    def has(self, name: str) -> bool:
        return name in self.weight_map

    def has_prefix(self, prefix: str) -> bool:
        """Whether a checkpoint tensor name starts with the literal prefix."""

        index = bisect_left(self._tensor_names, prefix)
        return index < len(self._tensor_names) and self._tensor_names[index].startswith(prefix)

    def names_with_prefix(self, prefix: str) -> List[str]:
        """Matching names in the original checkpoint inventory order."""

        names = []
        for index in range(bisect_left(self._tensor_names, prefix), len(self._tensor_names)):
            name = self._tensor_names[index]
            if not name.startswith(prefix):
                break
            names.append(name)
        return sorted(names, key=self._tensor_name_order.__getitem__)

    def shard_of(self, name: str) -> Optional[str]:
        return self.weight_map.get(name)

    def shard_path(self, shard: str) -> str:
        return os.path.join(self.root, shard)

    def _index(self, shard: str) -> CheckpointIndex:
        index = self._indexes.get(shard)
        if index is None:
            index = CheckpointIndex([self.shard_path(shard)])
            self._indexes[shard] = index
        return index

    def ref(self, name: str) -> TensorRef:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(name)
        return self._index(shard)[name]

    def metadata(self, shard: Optional[str] = None) -> Optional[Dict[str, str]]:
        if shard is None:
            shard = next(iter(self.weight_map.values()))
        metadata = parse_safetensors(self.shard_path(shard)).wire.metadata
        return None if metadata is None else dict(metadata)

    # -------------------------------------------------------------------- read
    def read_one(self, name: str, *, device="cpu") -> torch.Tensor:
        """One tensor through its own targeted window (zero-copy CPU view when >= 1 MiB)."""

        return self.ref(name).load(device=torch.device(device))

    def read(
        self,
        names: Iterable[str],
        *,
        device="cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        names = list(names)
        by_shard: Dict[str, List[str]] = {}
        for name in names:
            shard = self.weight_map.get(name)
            if shard is None:
                raise KeyError(name)
            by_shard.setdefault(shard, []).append(name)
        loaded: Dict[str, torch.Tensor] = {}
        for shard, group in by_shard.items():
            loaded.update(
                (ref.name, tensor)
                for ref, tensor in self._index(shard).load(group, device=torch.device(device), dtype=dtype)
            )
        return {name: loaded[name] for name in names}
