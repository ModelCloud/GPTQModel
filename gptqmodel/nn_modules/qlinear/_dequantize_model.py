# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Optional

import torch
import torch.nn as nn


def dequantize_quantized_model(
    model: nn.Module,
    dtype: Optional[torch.dtype],
    *,
    quantized_type: type[nn.Module],
    unsupported_backend_message: str,
    decode_weight: Callable[[nn.Module, torch.dtype], torch.Tensor],
    embedding_type: Optional[type[nn.Module]] = None,
) -> nn.Module:
    """Replace one backend's quantized modules with dense Torch modules."""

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

        is_embedding = embedding_type is not None and isinstance(module, embedding_type)
        module_dtype = target_dtype
        if is_embedding and dtype is None:
            output_dtype = getattr(module, "embedding_output_dtype", None)
            if callable(output_dtype):
                module_dtype = output_dtype()

        # Preserve the quantized layer's device. The meta shell avoids
        # allocating dense parameters that are immediately replaced below.
        device = module.qweight.device
        if is_embedding:
            # Embedding tables already store [vocab, hidden] in the decoded
            # weight layout; only linears need the transposed [out, in] weight.
            new_module = nn.Embedding(
                module.in_features,
                module.out_features,
                device="meta",
            )
            new_module.weight = nn.Parameter(
                decode_weight(module, module_dtype).detach().to(device=device, dtype=module_dtype)
            )
        else:
            new_module = nn.Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                device="meta",
            )
            new_module.weight = nn.Parameter(
                decode_weight(module, module_dtype).T.detach().to(device=device, dtype=module_dtype)
            )
            new_module.bias = (
                nn.Parameter(module.bias.detach().to(device=device, dtype=module_dtype))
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
