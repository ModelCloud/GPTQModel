# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shard already packed projection operands without decoding weight planes.

Axis 0 partitions outputs and axis 1 partitions inputs. The caller owns
the input-parallel reduction and applies the replicated bias after it.
"""

import torch
from torch import nn

from gptqmodel_nfx.nf12.api import NF12Weight, check_weight_shape
from gptqmodel_torch.projection_traits import PackedShardTraits


def _nf12_weight(module):
    if module.tp_layout.scalar_exponent:
        return module.weight
    if module.adapter is not None or getattr(module, "smooth", None) is not None:
        raise ValueError("NF12 sharding requires an unmodified input")
    return NF12Weight(module.nf12_packed, module.nf12_escapes, module._exp_base())


def _nf12_shard(module, axis, rank, size):
    weight = _nf12_weight(module)
    n, k = weight.shape
    # NF12 SPEC 4.2: tiles are [16 outputs, 64 inputs], with three
    # 512-byte planes. A matrix column slice would cut across planes.
    tiles = weight.packed.view(n // 16, k // 64, 1536)
    local = _slice(tiles, axis, rank, size)
    packed = local.view(local.size(0) * 16, local.size(1) * 96)
    words = packed.view(torch.int32).view(-1, 3, 32, 4)
    # Gather only referenced escape rows. Limit the temporary indices for
    # escape-heavy checkpoints and rewrite L0 in local canonical order.
    count = words[:, 0].numel() - int(torch.count_nonzero(words[:, 0]))
    escapes = weight.escapes.new_empty((count, 8))
    if count:
        start = 0
        for chunk in words.split(2048):
            tile, atom, lane = (chunk[:, 0].transpose(1, 2) == 0).nonzero(as_tuple=True)
            if not tile.numel():
                continue
            slot = (tile, 1 + atom // 2, lane, 2 * (atom % 2))
            indices = chunk[slot].long().bitwise_and_(0xFFFFFFFF)
            if int(indices.max()) >= weight.escapes.size(0):
                raise ValueError("NF12 escape index outside source table")
            stop = start + tile.numel()
            torch.index_select(weight.escapes, 0, indices, out=escapes[start:stop])
            chunk[slot] = torch.arange(start, stop, dtype=torch.int32, device=packed.device)
            start = stop
    bias = module.bias
    if bias is not None:
        bias = _slice(bias, 0, rank, size) if axis == 0 else bias.detach().clone()
    if module.tp_layout.scalar_exponent:
        return type(module).from_weight(NF12Weight(packed, escapes, weight.exp_base), bias).eval()
    local_layer = type(module)(bits=12, in_features=packed.shape[1] * 2 // 3, out_features=packed.shape[0],
                             bias=bias is not None, register_buffers=False, name=module.name)
    local_layer.register_buffer("nf12_packed", packed)
    local_layer.register_buffer("nf12_escapes", escapes)
    local_layer.register_buffer("nf12_exp_base", module.nf12_exp_base.clone())
    if bias is not None:
        local_layer.register_buffer("bias", bias)
    local_layer.post_init()
    return local_layer.eval()


def validate_projection(module, *, axis: int, rank: int, size: int) -> None:
    if type(axis) is not int or axis not in (0, 1) or type(rank) is not int or type(size) is not int or not 0 <= rank < size:
        raise ValueError("Invalid packed projection axis or rank")
    layout = getattr(module, "tp_layout", None)
    if not isinstance(layout, PackedShardTraits):
        raise ValueError("This projection does not declare packed tensor sharding")
    if layout.indexed_escapes:
        weight = _nf12_weight(module)
        n, k = weight.shape
        if weight.device.type == "meta" or weight.shape != (module.out_features, module.in_features):
            raise ValueError("NF12 sharding requires resident weights with the declared shape")
        if weight.shape[axis] % size:
            raise ValueError("Uneven NF12 projection shard")
        check_weight_shape(n // size if axis == 0 else n, k // size if axis == 1 else k)
        return
    if module.bits != 4 or module.pack_dtype != torch.int32 or module.adapter is not None:
        raise ValueError("Tensor sharding requires supported INT4 projections with int32 packing and no adapter")
    k, n, group = module.in_features, module.out_features, module.group_size
    if k <= 0 or n <= 0 or group <= 0 or k % group or k % layout.input_tile:
        raise ValueError("Invalid packed projection group or tile shape")
    if n % (layout.output_tile * (size if axis == 0 else 1)):
        raise ValueError("Output shard splits a packed word or scale tile")
    if axis == 1 and (k % (size * group) or k % (size * layout.input_tile)):
        raise ValueError("Input shard splits a quantization group or weight tile")
    if module.qweight.is_meta or module.qweight.dtype != torch.int32 or module.qweight.shape != (
        k // layout.input_tile, n * layout.words_per_column
    ):
        raise ValueError("Unexpected packed weight shape, dtype or device")
    if module.scales.shape != (k // group, n) or not module.scales.is_floating_point():
        raise ValueError("Unexpected scale shape or dtype")
    if module.bias is not None and module.bias.shape != (n,):
        raise ValueError("Unexpected projection bias shape")
    if layout.permuted_scales:
        # A single group uses a different scale permutation. Do not cross
        # that boundary or split a runtime padding region.
        local_k = k // size if axis == 1 else k
        if (not getattr(module, "_marlin_repacked", False) or module._marlin_tile_padding is not None
                or module.g_idx.numel() or module.qzeros.numel() or not module.sym
                or local_k <= group or local_k % 128):
            raise ValueError("Marlin TP requires aligned symmetric grouped tiles without activation reordering")
    else:
        if module.qzeros.shape != (k // group, n // 8) or module.qzeros.dtype != torch.int32:
            raise ValueError("Unexpected packed zero-point shape or dtype")
        if module.g_idx.shape != (k,) or module.g_idx.dtype != torch.int32:
            raise ValueError("Invalid input group map")
        if axis == 1 and not torch.equal(module.g_idx, torch.arange(k, device=module.g_idx.device) // group):
            raise ValueError("Input sharding requires contiguous groups")


def _slice(tensor, dim, rank, size):
    width = tensor.size(dim) // size
    # Even already-contiguous views must release the global allocation.
    return tensor.detach().narrow(dim, width * rank, width).clone(memory_format=torch.contiguous_format)


def shard_projection(module, *, axis: int, rank: int, size: int):
    validate_projection(module, axis=axis, rank=rank, size=size)
    layout = module.tp_layout
    if layout.indexed_escapes:
        return _nf12_shard(module, axis, rank, size)
    k = module.in_features // (size if axis == 1 else 1)
    n = module.out_features // (size if axis == 0 else 1)
    options = {
        "bits": 4, "group_size": module.requested_group_size, "sym": module.sym, "desc_act": module.desc_act,
        "in_features": k, "out_features": n, "bias": module.bias is not None,
        "format": module.format, "name": module.name, "gptq_signed_scales": module.gptq_signed_scales,
    }
    device = module.qweight.device
    if layout.permuted_scales:
        local = type(module)(**options, dtype=module.compute_dtype)
    else:
        local = type(module)(**options, register_buffers=False, compile=module._compile_enabled)
    for name in ("qweight", "scales", "qzeros", "g_idx", "bias"):
        source = getattr(module, name)
        if source is None:
            if name == "bias" and not layout.permuted_scales and not hasattr(local, name):
                local.register_buffer(name, None)
            continue
        if source.numel() == 0 or (name == "g_idx" and axis == 0) or (name == "bias" and axis == 1):
            value = source.detach().clone()
        else:
            value = _slice(source, 0 if name == "bias" else 1 - axis, rank, size)
            if name == "g_idx":
                value.sub_(rank * (k // module.group_size))
        if layout.permuted_scales and name != "bias":
            setattr(local, name, nn.Parameter(value, requires_grad=False))
        else:
            local.register_buffer(name, value)
    local._qzeros_format = module._qzeros_format
    local.qzeros_format = module.qzeros_format.detach().clone()
    if layout.permuted_scales:
        local.is_k_full = module.is_k_full
        local.is_lm_head = module.is_lm_head
        local._marlin_repacked = True
        local._marlin_tile_padding = None
        local._marlin_stream_workspaces = {}
        local.workspace = torch.zeros_like(module.workspace)
        if module.bias is not None:
            local._marlin_bias_padding = (n, n)
    local.to(device=device)
    if not layout.permuted_scales:
        local.post_init()
    return local.eval()
