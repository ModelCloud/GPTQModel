# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""File-backed modules: move a module's tensors into a file without meta tensors or hooks.

``file_back_module(module, path)`` writes every tensor of ``module`` to a
safetensors file and rebinds each one as a zero-copy CPU view of a targeted
mmap of that file (:mod:`.reader`). The module stays an ordinary module:

* no ``meta`` placeholders, no offload hooks, no restore step -- forward,
  ``state_dict()``, saving and ``.to(device)`` work unchanged;
* its memory is clean, file-backed page cache that the kernel evicts under
  pressure and re-reads on access (``evict=True`` drops it immediately);
* moving it to an accelerator, replacing it or deleting it releases the
  mappings (they live exactly as long as the tensors viewing them);
* in-place writes are copy-on-write private pages; the file never changes.

The file is a strictly valid safetensors file (it passes :mod:`.safety`):
tensors are ordered by element size, largest first, so every tensor is
naturally aligned with no padding between tensors, which keeps every view
zero-copy.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from .reader import CheckpointIndex, read_tensors


__all__ = ["FILE_BACKED_ATTR", "file_back_module", "is_file_backed", "write_safetensors"]

# Set on a module after ``file_back_module``: path of the file backing it.
FILE_BACKED_ATTR = "_gptqmodel_file_backed"

# torch dtype -> (safetensors dtype, logical elements per stored element)
_SAFETENSORS_NAMES: Dict[torch.dtype, Tuple[str, int]] = {
    torch.bool: ("BOOL", 1),
    torch.uint8: ("U8", 1),
    torch.int8: ("I8", 1),
    torch.int16: ("I16", 1),
    torch.uint16: ("U16", 1),
    torch.float16: ("F16", 1),
    torch.bfloat16: ("BF16", 1),
    torch.int32: ("I32", 1),
    torch.uint32: ("U32", 1),
    torch.float32: ("F32", 1),
    torch.int64: ("I64", 1),
    torch.uint64: ("U64", 1),
    torch.float64: ("F64", 1),
    torch.complex64: ("C64", 1),
}
for _attr, _name, _per in (
    ("float8_e5m2", "F8_E5M2", 1),
    ("float8_e4m3fn", "F8_E4M3", 1),
    ("float8_e8m0fnu", "F8_E8M0", 1),
    ("float4_e2m1fn_x2", "F4", 2),
):
    if hasattr(torch, _attr):
        _SAFETENSORS_NAMES[getattr(torch, _attr)] = (_name, _per)


def _host_bytes(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    return flat.view(torch.uint8) if flat.numel() else torch.empty(0, dtype=torch.uint8)


def write_safetensors(path: str, tensors: Dict[str, torch.Tensor], *, metadata: Optional[Dict[str, str]] = None) -> None:
    """Write an exact-tiling, naturally aligned safetensors file atomically (no NumPy)."""

    entries = []
    for name, tensor in tensors.items():
        spec = _SAFETENSORS_NAMES.get(tensor.dtype)
        if spec is None:
            raise TypeError(f"Cannot store tensor {name!r} of dtype {tensor.dtype} in safetensors.")
        st_dtype, per_element = spec
        shape = list(tensor.shape)
        if per_element != 1 and shape:
            shape[-1] *= per_element
        entries.append((tensor.element_size(), name, st_dtype, shape, tensor))
    # Largest element size first: every offset stays a multiple of its itemsize.
    entries.sort(key=lambda entry: (-entry[0], entry[1]))

    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for itemsize, name, st_dtype, shape, tensor in entries:
        nbytes = tensor.numel() * itemsize
        header[name] = {"dtype": st_dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Data starts on an 8-byte boundary (header padded with spaces, per spec).
    blob += b" " * (-(8 + len(blob)) % 8)
    total = 8 + len(blob) + offset

    tmp = f"{path}.tmp-{os.getpid()}"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, total)
        if total:
            window = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
            try:
                window[:8] = struct.pack("<Q", len(blob))
                window[8 : 8 + len(blob)] = blob
                target = torch.frombuffer(window, dtype=torch.uint8)
                cursor = 8 + len(blob)
                for itemsize, _name, _dtype, _shape, tensor in entries:
                    nbytes = tensor.numel() * itemsize
                    if nbytes:
                        target[cursor : cursor + nbytes].copy_(_host_bytes(tensor))
                    cursor += nbytes
                del target
                window.flush()
            finally:
                window.close()
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _evict(path: str) -> None:
    advise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or flag is None:
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        advise(fd, 0, 0, flag)
    finally:
        os.close(fd)


def _owner(module: nn.Module, name: str) -> Tuple[nn.Module, str]:
    owner_name, _, leaf = name.rpartition(".")
    return (module.get_submodule(owner_name) if owner_name else module), leaf


def file_back_module(
    module: nn.Module,
    path: str,
    *,
    evict: bool = False,
    granularity="module",
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Write ``module``'s tensors to ``path`` and rebind them as file-backed views.

    Returns the number of bytes written. Tied tensors are stored once and stay
    tied. Meta tensors are skipped (there is nothing to store). With
    ``evict=True`` the written pages are dropped from the page cache, so the
    module costs neither RSS nor page cache until a tensor is touched.
    """

    # Unique tensors by identity, remembering every alias name.
    aliases: Dict[int, List[Tuple[str, bool]]] = {}
    values: Dict[int, torch.Tensor] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        if param.device.type == "meta":
            continue
        aliases.setdefault(id(param), []).append((name, True))
        values[id(param)] = param
    for name, buffer in module.named_buffers(remove_duplicate=False):
        if buffer is None or buffer.device.type == "meta":
            continue
        aliases.setdefault(id(buffer), []).append((name, False))
        values[id(buffer)] = buffer
    if not values:
        return 0

    stored = {aliases[key][0][0]: value for key, value in values.items()}
    write_safetensors(path, stored, metadata=metadata)
    written = os.path.getsize(path)
    if evict:
        _evict(path)

    index = CheckpointIndex([path])
    views = dict((ref.name, view) for ref, view in read_tensors(list(index.refs.values()), granularity=granularity))
    for key, names in aliases.items():
        original = values[key]
        view = views[names[0][0]]
        if names[0][1]:
            replacement = type(original)(view, requires_grad=original.requires_grad) if isinstance(
                original, nn.Parameter
            ) else nn.Parameter(view, requires_grad=original.requires_grad)
            for attr, attr_value in getattr(original, "__dict__", {}).items():
                setattr(replacement, attr, attr_value)
        else:
            replacement = view
        for name, is_param in names:
            owner, leaf = _owner(module, name)
            if is_param:
                owner._parameters[leaf] = replacement
            else:
                owner._buffers[leaf] = replacement
    setattr(module, FILE_BACKED_ATTR, path)
    return written


def is_file_backed(module: nn.Module) -> bool:
    return getattr(module, FILE_BACKED_ATTR, None) is not None
