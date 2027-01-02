# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterator
from typing import Optional

import torch
import torch.nn as nn


def _iter_module_owners(
    model: nn.Module,
) -> Iterator[tuple[nn.Module, Optional[nn.Module], Optional[str]]]:
    """Yield the root and every registered child slot in the module graph.

    ``named_modules`` de-duplicates shared module instances, which hides the
    other owners of an aliased layer. Yield each slot but expand the children
    of each module only once, including when containers are shared or cyclic.
    """

    stack = [(model, None, None)]
    expanded = set()
    while stack:
        module, parent, attribute = stack.pop()
        yield module, parent, attribute

        key = id(module)
        if key in expanded:
            continue
        expanded.add(key)
        for name, child in reversed(tuple(module._modules.items())):
            if child is None:
                continue
            stack.append((child, module, name))


def dequantize_quantized_model(
    model: nn.Module,
    dtype: Optional[torch.dtype],
    *,
    quantized_type: type[nn.Module],
    unsupported_backend_message: str,
    decode_weight: Callable[[nn.Module, torch.dtype], torch.Tensor],
) -> nn.Module:
    """Replace one backend's quantized layers with dense Torch modules."""

    # Import lazily because this helper is imported while the qlinear package is
    # initializing its backend modules.
    from . import BaseQuantLinear, resolve_dequantize_dtype
    from .torch import TorchQuantEmbeddings

    quantized_modules: dict[int, nn.Module] = {}
    owner_references: dict[int, list[tuple[nn.Module, str]]] = {}

    for module, parent, attribute in _iter_module_owners(model):
        if not isinstance(module, (quantized_type, TorchQuantEmbeddings)):
            if isinstance(module, BaseQuantLinear):
                raise ValueError(unsupported_backend_message)
            continue

        key = id(module)
        if key not in quantized_modules:
            quantized_modules[key] = module
            owner_references[key] = []

        if parent is not None:
            owner_references[key].append((parent, attribute))

    target_dtype = None
    replacements: dict[int, nn.Module] = {}
    for key, module in quantized_modules.items():
        if target_dtype is None:
            target_dtype = resolve_dequantize_dtype(model, module, dtype)

        # If the packed buffer has been released, keep the decoded device.
        qweight = getattr(module, "qweight", None)
        device = qweight.device if isinstance(qweight, torch.Tensor) else None
        # Embeddings inherit TorchLinear but index rows of the decoded table.
        if isinstance(module, TorchQuantEmbeddings):
            output_dtype = dtype if dtype is not None else module.embedding_output_dtype()
            decode_dtype = module._embedding_decode_dtype(output_dtype)
            table = module.dequantize_weight_tiled(
                dtype=output_dtype, decode_dtype=decode_dtype
            ).detach()
            replacements[key] = nn.Embedding.from_pretrained(table, freeze=False)
            continue

        # The meta shell avoids allocating dense parameters twice.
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
            nn.Parameter(module.bias.detach().to(device=new_module.weight.device, dtype=target_dtype))
            if module.bias is not None
            else None
        )
        replacements[key] = new_module

    missing = object()
    config = getattr(model, "config", None)
    original_config = getattr(config, "quantization_config", missing)
    attempted_slots = []
    try:
        for key, replacement in replacements.items():
            for parent, attribute in owner_references[key]:
                attempted_slots.append((parent, attribute, quantized_modules[key]))
                setattr(parent, attribute, replacement)

        if original_config is not missing:
            del config.quantization_config
    except BaseException:
        # Restore registered slots directly so rollback cannot call the setter
        # or registration hook that raised during replacement.
        for parent, attribute, original in reversed(attempted_slots):
            parent._modules[attribute] = original
        if original_config is not missing and getattr(config, "quantization_config", missing) is not original_config:
            object.__setattr__(config, "quantization_config", original_config)
        raise

    return replacements.get(id(model), model)
