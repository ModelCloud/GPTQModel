# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Test-only builders for offloaded module states, on ``gptqmodel.weight_loader``.

GPT-QModel no longer depends on Accelerate. Tests that need a module tree in
the state a CPU-offload dispatch leaves behind build it here with the same
hook layout: a root ``io_same_device`` hook plus one offload
``AlignDevicesHook`` per tensor-owning module, whose ``weights_map`` is a
``PrefixedDataset`` over one shared in-memory state dict.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from typing import Dict, Optional

import torch
from torch import nn

from gptqmodel.utils.model import get_module, get_module_name
from gptqmodel.utils.offload import _safetensors_dtype
from gptqmodel.utils.tensor import tensor_buffer
from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module, attach_align_device_hook


def cpu_offload(
    model: nn.Module,
    execution_device,
    *,
    offload_buffers: bool = False,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
    preload_module_classes=None,
) -> nn.Module:
    """Keep ``model``'s tensors in a CPU state dict and onload them per forward."""

    if state_dict is None:
        state_dict = {name: tensor.to("cpu") for name, tensor in model.state_dict().items()}
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(
        model,
        execution_device=execution_device,
        offload=True,
        offload_buffers=offload_buffers,
        weights_map=state_dict,
        preload_module_classes=preload_module_classes,
    )
    return model


# ---------------------------------------------------------------------------
# Fixture builder for the writer's offload-reference resolution
# (get_state_dict_for_save / export preflight). Not a library feature: it
# writes a reference index over an existing safetensors payload and empties
# the module to meta, which is the state those writer paths consume.
# ---------------------------------------------------------------------------


def _prepare_offload_directory(target_dir: str) -> None:
    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)


def offload_to_safetensors_reference(
    module: nn.Module,
    model: nn.Module,
    source_path: str | os.PathLike[str],
    disk_path: str = ".",
    module_name: str | None = None,
) -> dict:
    """Offload a module to an already-authenticated safetensors payload.

    The caller owns the source artifact and must validate its content before
    calling this helper. We validate the exact header/geometry, publish only a
    small offload-store index, and replace the module tensors with META
    storage. The streaming model writer can then copy the original tensor ranges
    directly instead of materializing a second disk copy.

    Note: no offload hooks are attached, so ``undo_offload_to_disk``
    will not materialize the module again. This path is intended for export via
    ``get_state_dict_for_save``; the caller keeps ownership of the source file.
    """

    if module is None or model is None:
        raise ValueError("safetensors reference offload requires a module and model")
    source = os.path.abspath(os.fspath(source_path))
    if os.path.islink(source) or not os.path.isfile(source):
        raise ValueError("safetensors reference source is not a regular file")
    if module_name is None:
        full_name = get_module_name(model, module)
    elif not module_name or get_module(model, module_name, strict=True) is not module:
        raise ValueError("safetensors reference module name differs from the model")
    else:
        full_name = module_name

    module_offload_dir = os.path.join(disk_path, full_name)
    source_real = os.path.realpath(source)
    offload_real = os.path.realpath(module_offload_dir)
    try:
        source_in_offload_dir = os.path.commonpath((source_real, offload_real)) == offload_real
    except ValueError:  # Different drives on Windows cannot overlap.
        source_in_offload_dir = False
    if source_in_offload_dir:
        raise ValueError(
            "safetensors reference source is inside the target offload directory, "
            "which is cleared before the index is written"
        )

    state = module.state_dict()
    if not state:
        raise ValueError("safetensors reference module has no persistent tensors")

    # ``to_empty`` replaces tensor parameters and buffers, but only persistent
    # ones are recorded in state_dict()/the index. Optional buffers set to None
    # stay None; reject only live non-persistent tensors that would be lost.
    non_persistent_buffers = sorted(
        f"{prefix}.{buffer_name}" if prefix else buffer_name
        for prefix, submodule in module.named_modules()
        for buffer_name in submodule._non_persistent_buffers_set
        if submodule._buffers.get(buffer_name) is not None
    )
    if non_persistent_buffers:
        raise ValueError(
            "safetensors reference offload cannot preserve non-persistent buffers "
            f"(e.g. `{non_persistent_buffers[0]}`)"
        )

    source_size = os.path.getsize(source)
    with open(source, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("safetensors reference source has no complete header")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size <= 0 or header_size > source_size - 8:
            raise ValueError("safetensors reference source has an invalid header size")
        try:
            header = json.loads(handle.read(header_size).decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("safetensors reference source has invalid JSON") from error
    if not isinstance(header, dict):
        raise ValueError("safetensors reference header is not an object")
    tensor_header = {
        key: value for key, value in header.items() if key != "__metadata__"
    }
    if set(tensor_header) != set(state):
        raise ValueError("safetensors reference tensor set differs from the module")

    data_base = 8 + header_size
    index: dict[str, dict] = {}
    ranges: list[tuple[int, int]] = []
    for key, tensor in state.items():
        entry = tensor_header.get(key)
        expected_dtype = _safetensors_dtype(tensor.dtype)
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or entry.get("dtype") != expected_dtype
            or entry.get("shape") != list(tensor.shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in offsets
            )
        ):
            raise ValueError(
                f"safetensors reference metadata differs for tensor `{key}`"
            )
        start, end = offsets
        expected_bytes = tensor.numel() * tensor.element_size()
        if start < 0 or end - start != expected_bytes or data_base + end > source_size:
            raise ValueError(
                f"safetensors reference range differs for tensor `{key}`"
            )
        ranges.append((start, end))
        _owner, buffer = tensor_buffer(tensor)
        index[key] = {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "safetensors_file": source,
            "weight_name": key,
            "data_offsets": [data_base + start, data_base + end],
            "sha256": hashlib.sha256(buffer).hexdigest(),
        }
    ordered_ranges = sorted(ranges)
    if (
        not ordered_ranges
        or ordered_ranges[0][0] != 0
        or any(
            left_end != right_start
            for (_, left_end), (right_start, _) in zip(
                ordered_ranges, ordered_ranges[1:]
            )
        )
        or data_base + ordered_ranges[-1][1] != source_size
    ):
        raise ValueError("safetensors reference tensor ranges are not contiguous")

    _prepare_offload_directory(module_offload_dir)
    index_path = os.path.join(module_offload_dir, "index.json")
    temporary = f"{index_path}.{os.getpid()}.tmp"
    try:
        with open(temporary, "x", encoding="utf-8") as handle:
            json.dump(index, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, index_path)
        if os.name == "posix":
            directory = os.open(
                module_offload_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass  # already renamed into place, or never created

    module.to_empty(device=torch.device("meta"), recurse=True)
    return index
