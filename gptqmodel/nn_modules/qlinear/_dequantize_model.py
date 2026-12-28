# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Optional

import torch
import torch.nn as nn


def _quantized_module_device(module: nn.Module) -> torch.device:
    """Resolve the device without assuming the packed checkpoint buffer is resident."""

    qweight = getattr(module, "qweight", None)
    if isinstance(qweight, torch.Tensor):
        return qweight.device
    for tensor in module.buffers():
        if isinstance(tensor, torch.Tensor):
            return tensor.device
    for tensor in module.parameters():
        if isinstance(tensor, torch.Tensor):
            return tensor.device
    return torch.device("cpu")


def dequantize_quantized_model(
    model: nn.Module,
    dtype: Optional[torch.dtype],
    *,
    quantized_type: type[nn.Module],
    unsupported_backend_message: str,
    decode_weight: Callable[[nn.Module, torch.dtype], torch.Tensor],
) -> nn.Module:
    """Replace one backend's quantized linears with dense Torch linears."""

    # Import lazily because this helper is imported while the qlinear package is
    # initializing its backend modules.
    from . import BaseQuantLinear, resolve_dequantize_dtype

    target_dtype = None
    for name, module in list(model.named_modules()):
        if isinstance(module, BaseQuantLinear) and not isinstance(module, quantized_type):
            raise ValueError(unsupported_backend_message)

        if not isinstance(module, quantized_type):
            continue

        if target_dtype is None:
            target_dtype = resolve_dequantize_dtype(model, module, dtype)

        # Preserve the quantized layer's device. The meta shell avoids
        # allocating dense parameters that are immediately replaced below.
        device = _quantized_module_device(module)
        new_module = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device="meta",
        )
        new_module.weight = nn.Parameter(
            decode_weight(module, target_dtype).T.detach().to(device=device, dtype=target_dtype)
        )
        new_module.bias = (
            nn.Parameter(module.bias.detach().to(device=device, dtype=target_dtype))
            if module.bias is not None
            else None
        )

        if "." in name:
            parent_name, module_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            module_name = name

        setattr(parent, module_name, new_module)

    config = getattr(model, "config", None)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    return model
