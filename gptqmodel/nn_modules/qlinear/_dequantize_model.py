# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterator
from typing import Optional

import torch
import torch.nn as nn


def _iter_module_owners(
    model: nn.Module,
) -> Iterator[tuple[nn.Module, Optional[nn.Module], Optional[str]]]:
    """Yield every module occurrence with its parent and attribute name.

    ``named_modules`` de-duplicates shared module instances, which hides the
    other owners of an aliased layer. Walk ``_modules`` directly instead, while
    tracking only the current ancestry so a cycle cannot recurse forever.
    """

    stack = [(model, None, None, frozenset())]
    while stack:
        module, parent, attribute, ancestors = stack.pop()
        yield module, parent, attribute

        next_ancestors = ancestors | {id(module)}
        children = list(module._modules.items())
        for name, child in reversed(children):
            if child is None or id(child) in next_ancestors:
                continue
            stack.append((child, module, name, next_ancestors))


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

    quantized_modules: dict[int, nn.Module] = {}
    owner_references: dict[int, list[tuple[nn.Module, str]]] = {}
    root_id: Optional[int] = None

    for module, parent, attribute in _iter_module_owners(model):
        if isinstance(module, BaseQuantLinear) and not isinstance(module, quantized_type):
            raise ValueError(unsupported_backend_message)

        if not isinstance(module, quantized_type):
            continue

        key = id(module)
        if key not in quantized_modules:
            quantized_modules[key] = module
            owner_references[key] = []

        if parent is None:
            root_id = key
            continue

        references = owner_references[key]
        if not any(
            owner is parent and name == attribute for owner, name in references
        ):
            references.append((parent, attribute))

    target_dtype = None
    replacements: dict[int, nn.Module] = {}
    for key, module in quantized_modules.items():
        if target_dtype is None:
            target_dtype = resolve_dequantize_dtype(model, module, dtype)

        # Preserve the quantized layer's device. The meta shell avoids
        # allocating dense parameters that are immediately replaced below.
        device = module.qweight.device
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
        replacements[key] = new_module

    if root_id is not None:
        result = replacements[root_id]
    else:
        result = model

    for key, replacement in replacements.items():
        for parent, attribute in owner_references[key]:
            setattr(parent, attribute, replacement)

    config = getattr(model, "config", None)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    return result
