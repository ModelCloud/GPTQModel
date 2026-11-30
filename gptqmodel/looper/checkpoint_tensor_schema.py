# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Versioned tensor descriptor for packed checkpoint resume (#6200).

The continuation used to describe a packed module through constructor fields
plus a growing list of per-kernel exceptions. That duplicated the kernel's
layout knowledge in the looper. A descriptor now records the persistent tensor
keys, shapes and storage dtypes that were actually packed, and the registered
kernel declares which layouts it can legally restore. Both checks run before
the adapter replaces a live module or writes its offload index.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from ..nn_modules.qlinear._checkpoint_layout import TensorRule, torch_dtype
from ..weight_loader import safe_open  # targeted mmaps, never a whole shard
from .checkpoint_store import CheckpointError


TENSOR_SCHEMA_VERSION = 1

_SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "BOOL": torch.bool,
    "C64": torch.complex64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def capture_tensor_schema(module) -> dict | None:
    """Return the persistent packed tensors of ``module`` as a descriptor.

    ``state_dict()`` reports meta placeholders with their real shape and dtype,
    so an offloaded module still describes the artifact that will be installed.
    """

    state_dict = getattr(module, "state_dict", None)
    if not callable(state_dict):
        return None
    state = state_dict()
    tensors = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        tensors[str(key)] = {
            "shape": list(value.shape),
            "dtype": _dtype_name(value.dtype),
        }
    if not tensors:
        return None
    return {"version": TENSOR_SCHEMA_VERSION, "tensors": tensors}


def tensor_schema_from_layout(
    layout: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
) -> dict:
    """Build a descriptor from an existing artifact's key/shape/dtype map."""

    return {
        "version": TENSOR_SCHEMA_VERSION,
        "tensors": {
            str(key): {"shape": list(shape), "dtype": _dtype_name(dtype)}
            for key, (shape, dtype) in layout.items()
        },
    }


def parse_tensor_schema(schema, *, name: str) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Validate the descriptor envelope and return ``key -> (shape, dtype)``."""

    if not isinstance(schema, Mapping):
        raise CheckpointError(f"invalid checkpoint tensor schema: {name}")
    if (
        type(schema.get("version")) is not int
        or schema["version"] != TENSOR_SCHEMA_VERSION
    ):
        raise CheckpointError(f"incompatible checkpoint tensor schema: {name}")
    tensors = schema.get("tensors")
    if not isinstance(tensors, Mapping) or not tensors:
        raise CheckpointError(f"invalid checkpoint tensor schema: {name}")
    parsed = {}
    for key, spec in tensors.items():
        if not isinstance(key, str) or not key or not isinstance(spec, Mapping):
            raise CheckpointError(f"invalid checkpoint tensor schema: {name}")
        shape = spec.get("shape")
        if (
            not isinstance(shape, (list, tuple))
            or any(type(dimension) is not int or dimension < 0 for dimension in shape)
        ):
            raise CheckpointError(f"invalid checkpoint tensor schema: {name}")
        try:
            dtype = torch_dtype(spec.get("dtype"))
        except ValueError as exc:
            raise CheckpointError(f"invalid checkpoint tensor schema: {name}") from exc
        if dtype is None:
            raise CheckpointError(f"invalid checkpoint tensor schema: {name}")
        parsed[key] = (tuple(shape), dtype)
    return parsed


def _module_tensor_schema(module) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    return {
        key: (tuple(value.shape), value.dtype)
        for key, value in module.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def _replace_meta_tensor(module, key: str, shape, dtype, *, name: str) -> None:
    if "." in key:
        # Migrated kernels expose flat buffers. A nested key means the layout
        # was not declared by this kernel, so keep the exact-template check.
        raise CheckpointError(f"checkpoint tensor schema differs: {name}")
    if key in module._parameters:
        old = module._parameters[key]
        module._parameters[key] = torch.nn.Parameter(
            torch.empty(shape, dtype=dtype, device="meta"),
            requires_grad=bool(old.requires_grad) if old is not None else False,
        )
    elif key in module._buffers:
        module._buffers[key] = torch.empty(shape, dtype=dtype, device="meta")
    else:
        raise CheckpointError(f"checkpoint tensor schema differs: {name}")
    if key == "bias" and hasattr(module, "bias_dtype"):
        module.bias_dtype = dtype


def _validate_rules(
    parsed: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    rules: Mapping[str, TensorRule],
    *,
    name: str,
) -> None:
    for key, rule in rules.items():
        spec = parsed.get(key)
        if spec is None or not rule.accepts(*spec):
            raise CheckpointError(f"checkpoint tensor schema differs: {name}")


def restore_tensor_schema(module, schema, *, kernel, module_config, name: str) -> None:
    """Validate a descriptor against the kernel and apply it to the template."""

    parsed = parse_tensor_schema(schema, name=name)
    template = _module_tensor_schema(module)
    resolve = getattr(kernel, "checkpoint_tensor_rules", None)
    if callable(resolve):
        try:
            rules = resolve(module_config)
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"checkpoint tensor schema differs: {name}") from exc
    else:
        rules = None
    if rules is None:
        # Kernels that have not declared a layout keep the exact-template
        # comparison they had before the descriptor existed.
        if template != parsed:
            raise CheckpointError(f"checkpoint tensor schema differs: {name}")
        return
    _validate_rules(parsed, rules, name=name)
    for key, (shape, dtype) in parsed.items():
        if template.get(key) == (shape, dtype):
            continue
        if key not in template or key not in rules:
            raise CheckpointError(f"checkpoint tensor schema differs: {name}")
        _replace_meta_tensor(module, key, shape, dtype, name=name)
    if _module_tensor_schema(module) != parsed:
        raise CheckpointError(f"checkpoint tensor schema differs: {name}")


def bundle_tensor_schema(path: str | Path) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Read a safetensors bundle's key/shape/dtype header without its payload."""

    try:
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            schema = {}
            for key in tensors.keys():
                slice_ = tensors.get_slice(key)
                dtype = _SAFETENSORS_DTYPES.get(slice_.get_dtype())
                if dtype is None:
                    raise CheckpointError(
                        f"unsupported checkpoint tensor dtype: {slice_.get_dtype()}"
                    )
                schema[key] = (tuple(slice_.get_shape()), dtype)
            return schema
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"invalid checkpoint tensor bundle: {path}") from exc


def validate_bundle_tensor_schema(
    bundle_schema: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    schema,
    *,
    name: str,
) -> None:
    """Check the safetensors header against the committed descriptor."""

    parsed = parse_tensor_schema(schema, name=name)
    if set(bundle_schema) != set(parsed):
        raise CheckpointError(f"checkpoint tensor schema differs: {name}")
    for key, expected in parsed.items():
        if bundle_schema.get(key) != expected:
            raise CheckpointError(f"checkpoint tensor schema differs: {name}")


__all__ = [
    "TENSOR_SCHEMA_VERSION",
    "bundle_tensor_schema",
    "capture_tensor_schema",
    "parse_tensor_schema",
    "restore_tensor_schema",
    "tensor_schema_from_layout",
    "validate_bundle_tensor_schema",
]
