# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Output operations for linears that pass the original input and a reduced base.

The caller adds any bias once, before the adapter. Backends opt in to native
rank-16 decode by supplying an architecture resolver. Resolve eligibility on
the current binding and batch, never cache adapter tensors across requests.
"""
from __future__ import annotations

import math

import torch

from ...adapter.adapter import Adapter, Lora
from ...utils.torch import dynamo_is_compiling


def apply_adapter_output(x: torch.Tensor, out: torch.Tensor, adapter: Adapter, *, arch_key=None) -> torch.Tensor:
    """Apply the adapter and return the module's activation dtype."""
    if (
        arch_key is not None
        and type(adapter) is Lora
        and x.shape == (1, 4096)
        and x.is_cuda
        and not torch.is_grad_enabled()
        and not dynamo_is_compiling()
        and arch_key(x.device) in ("sm_89", "sm_120", "sm_121", "gfx1201")
    ):
        from .lora_cuda import lora16_decode

        result = lora16_decode(x, out, adapter)
        if result is not None:
            return result
    return finish_adapter(x, out, adapter, output_dtype=x.dtype)


def finish_adapter(x, out, adapter, *, output_dtype=None):
    """Apply the binding once to the backend's chosen base precision."""
    if adapter is not None:
        out = adapter.apply(x=x, out=out)
    if output_dtype is not None and out.dtype != output_dtype:
        out = out.to(dtype=output_dtype)
    return out


def finish_flat_adapter(x, out, adapter, rows):
    """Apply to explicit 2D views for empty batches and unmaterialized projections."""
    flat = x.reshape(rows, x.shape[-1])
    base = out.reshape(rows, out.shape[-1])
    return finish_adapter(flat, base, adapter).reshape(out.shape)


def finish_awq_output(x, out, adapter, input_dtype, *, pending_bias=None):
    """Round AWQ's base before applying the adapter to the original input.

    Only GEMV passes a pending bias. Its kernel returns an owned wide
    accumulator for biased calls, so the addition needs no extra buffer.
    """
    if pending_bias is not None:
        out.add_(pending_bias)
    if out.dtype != input_dtype:
        out = out.to(dtype=input_dtype)
    return finish_adapter(x, out, adapter)


def adapter_base_dtype(x: torch.Tensor, bias: torch.Tensor | None, adapter: Adapter | None) -> torch.dtype:
    """Keep the reduced base at least as wide as its bias until LoRA adds."""
    return reduced_base_dtype(x.dtype, bias, adapter)


def reduced_base_dtype(dtype, bias, adapter):
    """Torch GPTQ reduction output policy, also available to the offline inventory."""
    if adapter is None or dtype not in (torch.float16, torch.bfloat16):
        return dtype
    if bias is None:
        return torch.float32
    return torch.promote_types(torch.float32, bias.dtype)


def lora_prefill_tile(module, x, streaming, arch_key):
    """Select a range-safe tile for rank-16 inference. See docs/torch-streaming-decode-dtype.md."""
    adapter = module.adapter
    if (
        type(adapter) is not Lora
        or not x.is_cuda
        or x.shape[0] < 512
        or torch.is_grad_enabled()
        or dynamo_is_compiling()
        or x.dtype != torch.float16
        or module.bias is not None
    ):
        return 0
    arch = arch_key(x.device)
    if arch not in ("gfx1201", "sm_89", "sm_120"):
        return 0
    if streaming:
        tile = module._stream_tile_width(x.element_size())
        if x.shape[0] < 2048 or not 512 <= tile <= 2048:
            return 0
    elif x.shape[0] in (512, 2048) and x.shape[1] == module.out_features == 4096:
        # At 512 rows on CUDA a second launch costs more than the
        # smaller workspace saves. Release the weight before allocating out.
        tile = 4096 if arch in ("sm_89", "sm_120") and x.shape[0] == 512 else 2048
    else:
        return 0
    from ._packed_cuda import can_decode

    if (
        module.bits == 4
        and module.pack_dtype == torch.int32
        and not module.training and not module.planar
        and all(t is not None for t in (module.qweight, module.qzeros, module.scales, module.g_idx))
        and (
            can_decode(x.dtype, module.qweight, module.scales, module.qzeros, module.g_idx, module.bits)
            or (module._triton_dequant_enabled and module._can_use_triton_dequant())
        )
        and module.scales.dtype == x.dtype
        and module.g_idx.shape == (module.in_features,)
        and module.qweight.shape == (math.ceil(module.in_features / 8), module.out_features)
        and module.qzeros.shape == (module.scales.shape[0], module.out_features // 8)
        and max(module.in_features * tile, module.qweight.numel(), module.scales.numel()) < 2**31
        and module.qweight.device == module.qzeros.device == module.scales.device == x.device
        and module._decoded_weight_fits(x.dtype)
        and adapter._lora_scale_folded
        and adapter.lora_A is not None
        and adapter.lora_A.dtype == x.dtype
        and adapter.lora_A.shape == (module.in_features, 16)
        and adapter.lora_B is not None
        and adapter.lora_B.shape == (16, module.out_features)
        and adapter.lora_B.dtype == x.dtype
        and adapter.lora_A.device == adapter.lora_B.device == x.device
        and adapter.lora_B.is_contiguous()
        and x.shape[0] % 32 == 0
        and module.out_features % 64 == tile % 64 == 0
        and x.shape[0] * module.out_features < 2**31
    ):
        return tile
    return 0
