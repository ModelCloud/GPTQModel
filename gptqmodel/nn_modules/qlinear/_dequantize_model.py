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
) -> nn.Module:
    """Replace one backend's quantized modules with dense Torch modules."""

    # Import lazily because this helper is imported while the qlinear package is
    # initializing its backend modules.
    from . import BaseQuantLinear, resolve_dequantize_dtype
    from .torch import TorchQuantEmbeddings

    target_dtype = None
    for name, module in list(model.named_modules()):
        is_embedding = isinstance(module, TorchQuantEmbeddings)
        if not is_embedding and not isinstance(module, quantized_type):
            if isinstance(module, BaseQuantLinear):
                raise ValueError(unsupported_backend_message)
            continue

        if target_dtype is None:
            target_dtype = resolve_dequantize_dtype(model, module, dtype)

        # If the packed buffer has been released, keep the decoded device.
        qweight = getattr(module, "qweight", None)
        device = qweight.device if isinstance(qweight, torch.Tensor) else None
        # The meta shell avoids allocating dense parameters twice.
        if is_embedding:
            module_dtype = dtype if dtype is not None else module.embedding_output_dtype()
            new_module = nn.Embedding(module.in_features, module.out_features, device="meta")
            # The decoder returns [vocab, hidden] in the same precision used
            # for quantized lookups. Narrow only the reconstructed weights.
            weight = module.dequantize_weight(dtype=module._embedding_decode_dtype(module_dtype))
        else:
            module_dtype = target_dtype
            new_module = nn.Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                device="meta",
            )
            weight = decode_weight(module, module_dtype).T
        new_module.weight = nn.Parameter(weight.detach().to(device=device, dtype=module_dtype))
        del weight
        if not is_embedding and module.bias is not None:
            new_module.bias = nn.Parameter(module.bias.detach().to(device=new_module.weight.device, dtype=module_dtype))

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
