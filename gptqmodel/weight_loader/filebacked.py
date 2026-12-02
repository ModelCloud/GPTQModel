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

from ..utils.fd_limit import map_file_window
from ..utils.host import to_cpu
from .reader import CheckpointIndex, read_tensors


__all__ = ["FILE_BACKED_ATTR", "back_module_with_source", "file_back_module", "is_file_backed", "write_safetensors"]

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


# Metadata key prefix recording the real dtype of tensors stored as raw U8 words
# because safetensors has no name for them (e.g. the FNUZ float8 variants).
RAW_DTYPE_META = "gptqmodel.raw_dtype."


def _viewable(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` (detached) in a form that accepts view operations.

    A tensor created under ``inference_mode`` and later rebound with
    ``param.data = ...`` reports ``is_inference() == False`` but has no version
    counter, so ``reshape``/``view`` raise "Inference tensors do not track
    version counter" (#4572). Weight-only finalize hands such tensors to the
    writer; copy them once instead of failing.
    """

    tensor = tensor.detach()
    try:
        tensor._version  # noqa: SLF001 - the counter itself is what views need
    except RuntimeError:
        with torch.inference_mode(False):
            tensor = tensor.clone()
    return tensor


def _host_bytes(tensor: torch.Tensor) -> torch.Tensor:
    flat = _viewable(to_cpu(tensor.detach()).contiguous()).reshape(-1)
    return flat.view(torch.uint8) if flat.numel() else torch.empty(0, dtype=torch.uint8)


def write_safetensors(
    path: str,
    tensors: Dict[str, torch.Tensor],
    *,
    metadata: Optional[Dict[str, str]] = None,
    durable: bool = False,
) -> None:
    """Write an exact-tiling, naturally aligned safetensors file atomically (no NumPy).

    The rename makes a partial file invisible. ``durable=True`` also flushes
    the mapping and fsyncs before the rename (for files that must survive a
    crash); in-session backing files need neither, and a sync per module
    costs seconds per layer on a busy disk.
    """

    entries = []
    raw_dtypes: Dict[str, str] = {}
    for name, tensor in tensors.items():
        spec = _SAFETENSORS_NAMES.get(tensor.dtype)
        if spec is None:
            # No safetensors name: store the words as U8 and record the dtype.
            if tensor.dtype.is_complex or tensor.element_size() < 1:
                raise TypeError(f"Cannot store tensor {name!r} of dtype {tensor.dtype} in safetensors.")
            raw_dtypes[RAW_DTYPE_META + name] = str(tensor.dtype).split(".", 1)[1]
            words = _viewable(tensor.contiguous())
            words = words.reshape(-1).view(torch.uint8).reshape(*tensor.shape, tensor.element_size()) if words.numel() else torch.empty(
                (*tensor.shape, tensor.element_size()), dtype=torch.uint8
            )
            entries.append((tensor.element_size(), name, "U8", list(words.shape), words))
            continue
        st_dtype, per_element = spec
        shape = list(tensor.shape)
        if per_element != 1 and shape:
            shape[-1] *= per_element
        entries.append((tensor.element_size(), name, st_dtype, shape, tensor))
    if raw_dtypes:
        metadata = {**(metadata or {}), **raw_dtypes}
    # Largest element size first: every offset stays a multiple of its itemsize.
    entries.sort(key=lambda entry: (-entry[0], entry[1]))

    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for itemsize, name, st_dtype, shape, tensor in entries:
        nbytes = tensor.numel() * tensor.element_size()
        header[name] = {"dtype": st_dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Data starts on an 8-byte boundary (header padded with spaces, per spec).
    blob += b" " * (-(8 + len(blob)) % 8)
    total = 8 + len(blob) + offset

    tmp = f"{path}.tmp-{os.getpid()}"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if total:
            # Reserve the blocks before writing through a mapping: a full disk
            # must raise OSError here, not SIGBUS on a mapped page later.
            fallocate = getattr(os, "posix_fallocate", None)
            if fallocate is not None:
                try:
                    fallocate(fd, 0, total)
                except OSError as exc:
                    if exc.errno not in (95, 22):  # EOPNOTSUPP / EINVAL: fs cannot preallocate
                        raise
                    os.ftruncate(fd, total)
            else:
                os.ftruncate(fd, total)
            window = map_file_window(
                fd, total, access=mmap.ACCESS_WRITE
            )
            try:
                window[:8] = struct.pack("<Q", len(blob))
                window[8 : 8 + len(blob)] = blob
                target = torch.frombuffer(window, dtype=torch.uint8)
                cursor = 8 + len(blob)
                for _itemsize, _name, _dtype, _shape, tensor in entries:
                    nbytes = tensor.numel() * tensor.element_size()
                    if nbytes:
                        target[cursor : cursor + nbytes].copy_(_host_bytes(tensor))
                    cursor += nbytes
                del target
                # The page cache is the source of truth for every reader of
                # this file (Linux's cache is unified, so a later mmap or read
                # sees these bytes without a sync), and the kernel writes the
                # dirty pages back on its own. An msync here blocked the
                # caller on the disk once per offloaded module, which made
                # disk offload several times slower than the quantization it
                # serves. Only a durable write needs the data on disk now.
                if durable:
                    window.flush()
            finally:
                window.close()
        if durable:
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


def _collect_aliases(module: nn.Module, root: Optional[nn.Module]):
    """Unique non-meta tensors of ``module`` by identity, with every alias name.

    Alias names outside ``module`` (found through ``root``) are prefixed with
    ``"\\0"`` and resolved against ``root``.
    """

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
    if root is not None and root is not module and values:
        modules, params, buffers = _snapshot_tree(root)
        prefix = next((name for name, sub in modules if sub is module), None)

        def inside(name: str) -> bool:
            return prefix is not None and (prefix == "" or name.startswith(f"{prefix}."))

        for name, param in params:
            if id(param) in values and not inside(name):
                aliases[id(param)].append((f"\0{name}", True))
        for name, buffer in buffers:
            if buffer is not None and id(buffer) in values and not inside(name):
                aliases[id(buffer)].append((f"\0{name}", False))
    return aliases, values


def _snapshot_tree(root: nn.Module):
    """Pre-order ``(name, module)``, parameter and buffer lists of ``root``.

    ``root`` is the whole model, shared by every finalizer thread. Sibling
    finalizers resize their own modules' ``_parameters`` / ``_buffers`` /
    ``_modules`` while this walk runs (packing registers buffers, drops the
    dense weight, swaps submodules), so the walk copies each dict with one
    ``list(...)`` call before reading it instead of iterating it lazily like
    ``named_parameters()`` does. Names follow ``named_modules()`` (first
    occurrence) and ``named_parameters(remove_duplicate=False)``.
    """

    modules: List[Tuple[str, nn.Module]] = []
    params: List[Tuple[str, torch.Tensor]] = []
    buffers: List[Tuple[str, torch.Tensor]] = []
    stack: List[Tuple[str, nn.Module]] = [("", root)]
    while stack:
        prefix, current = stack.pop()
        modules.append((prefix, current))
        dot = f"{prefix}." if prefix else ""
        params.extend((dot + leaf, value) for leaf, value in list(current._parameters.items()) if value is not None)
        buffers.extend((dot + leaf, value) for leaf, value in list(current._buffers.items()))
        children = [(dot + leaf, child) for leaf, child in list(current._modules.items()) if child is not None]
        stack.extend(reversed(children))
    return modules, params, buffers


def _rebind(module: nn.Module, root: Optional[nn.Module], aliases, values, views: Dict[int, torch.Tensor]) -> None:
    """Replace every alias of each tensor in ``views`` (keyed by ``id(original)``)."""

    with torch.inference_mode(False):
        for key, view in views.items():
            original = values[key]
            names = aliases[key]
            if names[0][1]:
                try:
                    replacement = (
                        type(original)(view, requires_grad=original.requires_grad)
                        if isinstance(original, nn.Parameter)
                        else nn.Parameter(view, requires_grad=original.requires_grad)
                    )
                except TypeError:
                    replacement = nn.Parameter(view, requires_grad=original.requires_grad)
            else:
                replacement = view
            for attr, attr_value in getattr(original, "__dict__", {}).items():
                try:
                    setattr(replacement, attr, attr_value)
                except (AttributeError, TypeError):
                    pass
            for name, is_param in names:
                if name.startswith("\0"):
                    owner, leaf = _owner(root, name[1:])
                else:
                    owner, leaf = _owner(module, name)
                if is_param:
                    owner._parameters[leaf] = replacement
                else:
                    owner._buffers[leaf] = replacement


def file_back_module(
    module: nn.Module,
    path: str,
    *,
    evict: bool = False,
    granularity="file",
    metadata: Optional[Dict[str, str]] = None,
    root: Optional[nn.Module] = None,
) -> int:
    """Write ``module``'s tensors to ``path`` and rebind them as file-backed views.

    Returns the number of bytes written. Tied tensors are stored once and stay
    tied. Meta tensors are skipped (there is nothing to store). With
    ``evict=True`` the written pages are dropped from the page cache, so the
    module costs neither RSS nor page cache until a tensor is touched.

    ``root`` (usually the whole model) rebinds aliases that live *outside*
    ``module`` too, e.g. a tied ``lm_head`` of a file-backed embedding;
    without it such a tie would keep the old tensor alive and break.
    ``granularity="file"`` (default) uses one mapping for the file: the file
    is one module, and one mapping keeps ``vm.max_map_count`` usage flat.

    Tensors that were views of one another become independent tensors.
    """

    aliases, values = _collect_aliases(module, root)
    if not values:
        return 0
    stored = {aliases[key][0][0]: value for key, value in values.items()}
    write_safetensors(path, stored, metadata=metadata, durable=evict)
    written = os.path.getsize(path)
    if evict:
        _evict(path)

    index = CheckpointIndex([path])
    raw = {
        key[len(RAW_DTYPE_META):]: getattr(torch, value)
        for key, value in (index_metadata(path) or {}).items()
        if key.startswith(RAW_DTYPE_META)
    }
    group = (lambda _ref: "") if granularity == "file" else granularity
    # Views must be ordinary tensors even when the caller is inside
    # ``torch.inference_mode`` (finalizer threads), or later autograd /
    # version-counter users break (#4572).
    with torch.inference_mode(False):
        by_name = {ref.name: view for ref, view in read_tensors(list(index.refs.values()), granularity=group)}
    for name, dtype in raw.items():
        words = by_name[name]
        by_name[name] = words.reshape(-1).view(dtype).reshape(words.shape[:-1])
    _rebind(module, root, aliases, values, {key: by_name[aliases[key][0][0]] for key in values})
    setattr(module, FILE_BACKED_ATTR, path)
    return written


def back_module_with_source(
    module: nn.Module,
    references: Dict[str, Tuple[str, str]],
    *,
    root: Optional[nn.Module] = None,
) -> bool:
    """Rebind ``module``'s tensors to views of an existing source checkpoint (no write).

    ``references`` maps each ``state_dict`` key of ``module`` to
    ``(safetensors file, tensor name)`` whose bytes the caller has proven equal
    to the live tensor. Applied only when *every* non-meta live tensor is such
    a ``state_dict`` entry (a module whose ``state_dict`` re-encodes its live
    tensors, e.g. a qzeros layout conversion, never qualifies). Returns whether
    the module was rebound.
    """

    from .reader import safe_open

    aliases, values = _collect_aliases(module, root)
    if not values:
        return False
    state = module.state_dict(keep_vars=True)
    by_identity: Dict[int, str] = {}
    for key, tensor in state.items():
        if id(tensor) in values:
            by_identity.setdefault(id(tensor), key)
    if set(by_identity) != set(values) or any(by_identity[key] not in references for key in values):
        return False
    views: Dict[int, torch.Tensor] = {}
    with torch.inference_mode(False):
        for key, original in values.items():
            path, tensor_name = references[by_identity[key]]
            view = safe_open(path).get_tensor(tensor_name)
            if view.dtype != original.dtype or tuple(view.shape) != tuple(original.shape):
                return False
            views[key] = view
    _rebind(module, root, aliases, values, views)
    setattr(module, FILE_BACKED_ATTR, "source")
    return True


def index_metadata(path: str) -> Optional[Dict[str, str]]:
    from .safety import parse_safetensors

    return parse_safetensors(path).metadata


def is_file_backed(module: nn.Module) -> bool:
    return getattr(module, FILE_BACKED_ATTR, None) is not None
