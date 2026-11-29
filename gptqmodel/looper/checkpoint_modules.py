# SPDX-License-Identifier: Apache-2.0
"""Explicit constructors for packed checkpoint modules; no dynamic imports from data."""

from enum import Enum

import torch

from ..nn_modules.exllamav3 import ExllamaV3Linear
from ..nn_modules.qlinear import BaseQuantLinear
from ..nn_modules.qlinear.paro import ParoLinear
from ..quantization.config import resolve_quant_format, serialize_quant_bits
from ..quantization.module_config import ModuleConstructorConfig, module_constructor_config
from ..utils.importer import get_auto_backend_kernel_mapping
from .checkpoint_store import CheckpointError
from .checkpoint_tensor_schema import capture_tensor_schema, restore_tensor_schema


def is_packed_module(module):
    return isinstance(module, (BaseQuantLinear, ExllamaV3Linear))


def _serialize_value(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, dict):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return str(value)


def _deserialize_pack_dtype(value, default):
    if value is None:
        return default
    if not isinstance(value, str):
        raise CheckpointError("invalid checkpoint pack dtype")
    dtype = getattr(torch, value, None)
    if dtype not in {torch.int8, torch.int16, torch.int32, torch.int64}:
        raise CheckpointError(f"unsupported checkpoint pack dtype: {value}")
    return dtype


def _deserialize_float_dtype(value, *, kind):
    if not isinstance(value, str):
        raise CheckpointError(f"invalid packed {kind} dtype")
    dtype = {
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
    }.get(value)
    if dtype is None:
        raise CheckpointError(f"invalid packed {kind} dtype")
    return dtype


def _kernel_path(kernel):
    return f"{kernel.__module__}.{kernel.__qualname__}"


def _resolve_checkpoint_kernel(checkpoint_kernel, default_kernel, config, format_value):
    if checkpoint_kernel is None:
        return default_kernel
    candidates = {default_kernel}
    registry = get_auto_backend_kernel_mapping()
    candidates.update(
        registry.get(config.method, {}).get(format_value, {}).values()
    )
    for kernel in candidates:
        if _kernel_path(kernel) == checkpoint_kernel:
            return kernel
    raise CheckpointError(
        f"checkpoint module kernel is unavailable: {checkpoint_kernel}"
    )


def packed_module_config(module, config, *, module_name=None, tensor_schema=None):
    dimensions = {
        "in_features": module.in_features,
        "out_features": module.out_features,
    }
    if type(module) is ExllamaV3Linear:
        return {
            **dimensions,
            "kind": "exl3",
            "out_dtype": str(module.out_dtype),
            "buffers": {
                key: {
                    "shape": list(value.shape),
                    "torch_dtype": str(value.dtype).removeprefix("torch."),
                }
                for key, value in module.state_dict().items()
            },
        }
    constructor = module_constructor_config(module, config, module_name=module_name)
    bias = getattr(module, "bias", None)
    module_config = {
        **dimensions,
        "bits": serialize_quant_bits(constructor.bits),
        "group_size": constructor.group_size,
        "desc_act": constructor.desc_act,
        "sym": constructor.sym,
        "bias": bias is not None,
        "pack_dtype": _serialize_value(constructor.pack_dtype),
        "format": _serialize_value(constructor.format),
    }
    # Biases are stored at the source model dtype (fp16/bf16/fp32), not the
    # kernel's default fp16 placeholder. Record the real width so the restore
    # rebuild matches the bundle instead of tripping the schema comparison.
    if isinstance(bias, torch.Tensor):
        module_config["bias_dtype"] = str(bias.dtype)
    # AWQ keeps the source scale width (fp16/bf16) through ``pack()``, while
    # the restore template allocates ``scales`` at fp16. Record any other width
    # so the rebuild matches the bundle instead of tripping the schema
    # comparison (#6153). FP16 needs no entry: it is the template default.
    scales = getattr(module, "scales", None)
    if isinstance(scales, torch.Tensor) and scales.dtype != torch.float16:
        module_config["scales_dtype"] = str(scales.dtype)
    if constructor.kind is not None:
        module_config["kind"] = constructor.kind
    if constructor.options:
        module_config["options"] = _serialize_value(constructor.options_dict())
    if is_packed_module(module):
        module_config["kernel"] = _kernel_path(type(module))
    if getattr(module, "QUANT_TYPE", None) == "bitsandbytes":
        module_config["compute_dtype"] = str(module.compute_dtype) if module.compute_dtype is not None else None
        if module.is_4bit:
            # Packed QuantState JSON length depends on values, not dimensions.
            module_config["quant_state_shape"] = list(module.weight_quant_state.shape)
    if getattr(module, "QUANT_TYPE", None) in {"gptq_bitblas", "awq_bitblas"}:
        module_config["compute_dtype"] = str(module.quant_config.torch_dtype)
    if constructor.kind == "qqq":
        module_config["group_scales"] = "s_group" in module.state_dict()
    escapes = getattr(module, "nf12_escapes", None)
    if isinstance(escapes, torch.Tensor):
        # NF12's escape table is data-dependent: the kernel allocates an empty
        # `(0, 8)` table and `pack()` fills as many rows as the weights need,
        # so the restore template cannot reproduce the shape from the config
        # alone (#4792).
        module_config["escape_rows"] = int(escapes.shape[0])
    if constructor.kind == "macaq":
        # `BH`/`pre_scale` are allocated at the run's compute dtype, which is
        # not the source config's dtype; record it so the restore template
        # matches the bundle instead of tripping the schema comparison (#4792).
        module_config["compute_dtype"] = str(module.compute_dtype)
    if tensor_schema is None:
        tensor_schema = capture_tensor_schema(module)
    if tensor_schema is not None:
        # The descriptor is the complete persistent layout of the packed
        # state. It is authoritative on restore; the per-field hints above
        # remain for readers of previously committed generations.
        module_config["tensor_schema"] = tensor_schema
    return module_config


def restore_packed_module(module_config, *, name, config, kernel, lm_head_name):
    with torch.device("meta"):
        if module_config.get("kind") == "exl3":
            dtype = {
                "torch.float16": torch.float16,
                "torch.bfloat16": torch.bfloat16,
                "torch.float32": torch.float32,
            }.get(module_config["out_dtype"])
            if dtype is None:
                raise CheckpointError("invalid EXL3 output dtype")
            return ExllamaV3Linear(
                in_features=module_config["in_features"],
                out_features=module_config["out_features"],
                name=name,
                out_dtype=dtype,
                tensor_storage={
                    "stored_tensors": {
                        f"{name}.{key}": value for key, value in module_config["buffers"].items()
                    }
                },
            )
        module_config = dict(module_config)
        schema_config = dict(module_config)
        kind = module_config.pop("kind", None)
        group_scales = module_config.pop("group_scales", True)
        checkpoint_kernel = module_config.pop("kernel", None)
        checkpoint_pack_dtype = module_config.pop("pack_dtype", None)
        checkpoint_format = module_config.pop("format", None)
        checkpoint_tensor_schema = module_config.pop("tensor_schema", None)
        has_compute_dtype = "compute_dtype" in module_config
        dtype_name = module_config.pop("compute_dtype", None)
        escape_rows = module_config.pop("escape_rows", None)
        checkpoint_bias_dtype = module_config.pop("bias_dtype", None)
        checkpoint_scales_dtype = module_config.pop("scales_dtype", None)
        quant_state_shape = module_config.pop("quant_state_shape", None)
        if kind == "paro":
            kernel = ParoLinear
        module_format = resolve_quant_format(
            checkpoint_format if checkpoint_format is not None else config.format,
            config.method,
        )
        kernel = _resolve_checkpoint_kernel(
            checkpoint_kernel,
            kernel,
            config,
            module_format,
        )
        # The checkpoint's own constructor config is authoritative. Global method
        # defaults only fill fields the config does not carry.
        constructor = ModuleConstructorConfig(
            bits=module_config.pop("bits"),
            group_size=module_config.pop("group_size"),
            desc_act=module_config.pop("desc_act"),
            sym=module_config.pop("sym"),
            pack_dtype=_deserialize_pack_dtype(
                checkpoint_pack_dtype, config.pack_dtype
            ),
            format=module_format,
            options=tuple(dict(module_config.pop("options", {})).items()),
            kind=kind,
        )
        kwargs = dict(config.quant_linear_init_kwargs())
        kwargs.update(constructor.constructor_kwargs())
        kwargs.update({
            "name": name,
            "lm_head_name": lm_head_name,
            "register_buffers": True,
        })
        if has_compute_dtype and dtype_name is None:
            kwargs["dtype"] = None
        elif dtype_name is not None:
            kwargs["dtype"] = _deserialize_float_dtype(dtype_name, kind="compute")
        module = kernel(**module_config, **kwargs)
        if checkpoint_bias_dtype is not None:
            # The kernel allocates its bias placeholder at its default width.
            # Restore the bundle's width so the tensor schema matches.
            bias = getattr(module, "bias", None)
            if isinstance(bias, torch.Tensor):
                bias_dtype = _deserialize_float_dtype(checkpoint_bias_dtype, kind="bias")
                if bias.dtype != bias_dtype:
                    module.bias = bias.to(bias_dtype)
                    module.bias_dtype = bias_dtype
        if checkpoint_scales_dtype is not None:
            # The kernel allocates ``scales`` at fp16; restore the width the
            # bundle stores so the tensor schema matches (#6153).
            scales = getattr(module, "scales", None)
            if isinstance(scales, torch.Tensor):
                scales_dtype = _deserialize_float_dtype(checkpoint_scales_dtype, kind="scale")
                if scales.dtype != scales_dtype:
                    module.scales = torch.empty(
                        scales.shape, dtype=scales_dtype, device=scales.device
                    )
        if quant_state_shape is not None:
            if (
                len(quant_state_shape) != 1
                or type(quant_state_shape[0]) is not int
                or not 0 < quant_state_shape[0] <= 65536
            ):
                raise CheckpointError("invalid packed BNB metadata shape")
            module.weight_quant_state = torch.empty(
                quant_state_shape, dtype=torch.uint8, device="meta"
            )
        if escape_rows is not None:
            if type(escape_rows) is not int or escape_rows < 0:
                raise CheckpointError("invalid packed NF12 escape row count")
            escapes = getattr(module, "nf12_escapes", None)
            if isinstance(escapes, torch.Tensor):
                module.nf12_escapes = torch.empty(
                    (escape_rows, *escapes.shape[1:]),
                    dtype=escapes.dtype,
                    device=escapes.device,
                )
        if kind == "qqq" and not group_scales:
            # QQQ's pack path omits this optional buffer for per-channel scales.
            del module.s_group
        if checkpoint_tensor_schema is not None:
            restore_tensor_schema(
                module,
                checkpoint_tensor_schema,
                kernel=kernel,
                module_config=schema_config,
                name=name,
            )
        return module
