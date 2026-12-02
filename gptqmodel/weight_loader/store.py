# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Offload store: tensors kept on disk (or CPU) until a hook onloads them.

On-disk layout (kept byte-compatible with existing GPT-QModel offload
directories): ``<dir>/index.json`` maps a tensor name to
``{"dtype": ..., "shape": [...]}`` and ``<dir>/<name>.dat`` holds the raw
C-contiguous bytes. ``bfloat16`` is stored as ``int16`` words and ``float8_*``
as ``int8`` words; ``dtype`` keeps the logical name. An index entry may instead
reference a tensor inside an existing safetensors file
(``{"safetensors_file": path, "weight_name": key, "dtype": ...}``), which
avoids copying source checkpoint bytes at all.

No NumPy: raw files are read and written with :func:`torch.from_file`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Dict, Iterator, Optional

import torch

from ..utils.host import to_cpu


__all__ = [
    "OffloadedWeightsLoader",
    "PrefixedDataset",
    "load_offloaded_weight",
    "offload_state_dict",
    "offload_weight",
    "save_offload_index",
]

INDEX_FILE = "index.json"

# Logical dtype name -> (torch storage dtype of the .dat words, logical torch dtype)
_WORD_DTYPES = {
    "bfloat16": torch.int16,
}


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".", 1)[1]


def _storage_dtype(name: str) -> torch.dtype:
    if name in _WORD_DTYPES:
        return _WORD_DTYPES[name]
    if name.startswith("float8_"):
        return torch.int8
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported offloaded tensor dtype `{name}`.")
    return dtype


def offload_weight(weight: torch.Tensor, weight_name: str, offload_folder: str, index: Optional[dict] = None):
    """Write ``weight`` to ``<offload_folder>/<weight_name>.dat``; record it in ``index``."""

    offload_folder = os.fspath(offload_folder)
    name = _dtype_name(weight.dtype)
    words = to_cpu(weight.detach()).contiguous()
    storage_dtype = _storage_dtype(name)
    if storage_dtype != words.dtype:
        words = words.view(storage_dtype)
    shape = list(words.shape)
    flat = words.reshape(-1) if words.dim() > 0 else words.reshape(1)
    path = os.path.join(offload_folder, f"{weight_name}.dat")
    if os.path.exists(path):
        os.remove(path)
    if flat.numel() == 0:
        open(path, "wb").close()
    else:
        target = torch.from_file(path, shared=True, size=flat.numel(), dtype=flat.dtype)
        target.copy_(flat)
        del target
    if index is not None:
        index[weight_name] = {"dtype": name, "shape": shape}
    return index


def load_offloaded_weight(weight_file: str, weight_info: Mapping) -> torch.Tensor:
    """Read one ``.dat`` tensor written by :func:`offload_weight`."""

    weight_file = os.fspath(weight_file)
    shape = tuple(weight_info["shape"])
    name = weight_info["dtype"]
    storage_dtype = _storage_dtype(name)
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        words = torch.empty(shape, dtype=storage_dtype)
    else:
        words = torch.from_file(weight_file, shared=False, size=max(numel, 1), dtype=storage_dtype)
        words = words.reshape(shape) if shape else words.reshape(())
    logical = getattr(torch, name)
    if logical != storage_dtype:
        words = words.view(logical)
    return words


def save_offload_index(index: Optional[dict], offload_folder: Optional[str]) -> None:
    """Merge ``index`` into ``<offload_folder>/index.json``."""

    if not index:
        return
    path = os.path.join(os.fspath(offload_folder), INDEX_FILE)
    current = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            current = json.load(handle)
    current.update(index)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(current, handle, indent=2)


def offload_state_dict(save_dir: str, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Write a whole state dict as an offload directory."""

    os.makedirs(save_dir, exist_ok=True)
    index: Dict[str, dict] = {}
    for name, tensor in state_dict.items():
        offload_weight(tensor, name, save_dir, index=index)
    save_offload_index(index, save_dir)


class PrefixedDataset(Mapping):
    """View of ``dataset`` whose keys are relative to ``prefix``."""

    def __init__(self, dataset: Mapping, prefix: str):
        self.dataset = dataset
        self.prefix = prefix

    def __getitem__(self, key):
        return self.dataset[f"{self.prefix}{key}"]

    def __contains__(self, key):
        return f"{self.prefix}{key}" in self.dataset

    def __iter__(self) -> Iterator[str]:
        return iter([key for key in self.dataset if key.startswith(self.prefix)])

    def __len__(self) -> int:
        return len(self.dataset)


class OffloadedWeightsLoader(Mapping):
    """Lazy name -> tensor map over in-memory tensors and an offload directory."""

    def __init__(
        self,
        state_dict: Optional[Mapping[str, torch.Tensor]] = None,
        save_folder: Optional[str] = None,
        index: Optional[Mapping] = None,
        device=None,
        tied_groups=(),
    ):
        if state_dict is None and save_folder is None and index is None:
            raise ValueError("Need either a `state_dict`, a `save_folder` or an `index` containing offloaded weights.")
        self.state_dict = {} if state_dict is None else state_dict
        self.save_folder = save_folder
        if index is None and save_folder is not None:
            with open(os.path.join(save_folder, INDEX_FILE), encoding="utf-8") as handle:
                index = json.load(handle)
        self.index = {} if index is None else index
        self.all_keys = list(self.state_dict.keys())
        self.all_keys.extend(key for key in self.index if key not in self.state_dict)
        self.device = device
        # A tied group is stored once, under one member's name. The other
        # members' offload hooks ask for their own name, so map each missing
        # member to a stored one (``lm_head.weight`` -> ``model.embed_tokens.weight``).
        self.aliases: Dict[str, str] = {}
        for group in tied_groups:
            stored = next((name for name in group if name in self.state_dict or name in self.index), None)
            if stored is None:
                continue
            for name in group:
                if name != stored and name not in self.state_dict and name not in self.index:
                    self.aliases[name] = stored

    def __getitem__(self, key: str) -> torch.Tensor:
        key = self.aliases.get(key, key)
        if key in self.state_dict:
            return self.state_dict[key]
        info = self.index[key]
        source = info.get("safetensors_file")
        if source is not None:
            # Targeted read: maps only this tensor's bytes, never the whole source shard.
            from .reader import CheckpointIndex, read_tensors

            ref = CheckpointIndex([source])[info.get("weight_name", key)]
            device = torch.device("cpu" if self.device is None else self.device)
            dtype = getattr(torch, info["dtype"]) if "dtype" in info else None
            for _ref, tensor in read_tensors([ref], device=device, dtype=dtype, granularity="tensor"):
                return tensor
        return load_offloaded_weight(os.path.join(self.save_folder, f"{key}.dat"), info)

    def __contains__(self, key) -> bool:
        key = self.aliases.get(key, key)
        return key in self.state_dict or key in self.index

    def __iter__(self) -> Iterator[str]:
        return iter(self.all_keys)

    def __len__(self) -> int:
        return len(self.all_keys)
