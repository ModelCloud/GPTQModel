# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch projections and weight-only RTN export for standard INT4 GPTQ checkpoints."""

from functools import partial

import torch
from torch import nn

from .awq_quantize import _quantize_affine_groups
from .nn import fixed_row_projection, linear_with_checkpoint_bias


_GPTQ_PACK_TILE_ELEMENTS = 1 << 23
_GPTQ_CHECK_TILE_ELEMENTS = 1 << 23


def validate_gptq_config(quant):
    for key in ("method", "quant_method"):
        if key in quant and quant[key] != "gptq":
            raise ValueError(f"Unsupported GPTQ {key}={quant[key]!r}")
    fmt = quant.get("checkpoint_format", quant.get("format", "gptq"))
    if fmt not in ("gptq", "gptq_v2") or quant.get("format", fmt) != fmt:
        raise ValueError("Expected a standard gptq or gptq_v2 checkpoint format")
    if type(quant.get("bits")) is not int or quant["bits"] != 4 or quant.get("pack_dtype", "int32") != "int32":
        raise ValueError("Standalone GPTQ requires 4-bit weights packed in int32 words")
    if quant.get("dynamic"):
        raise ValueError("Per-module dynamic GPTQ quantization is unsupported")
    group_size = quant.get("group_size")
    if type(group_size) is not int or (group_size < 1 and group_size != -1):
        raise ValueError("GPTQ group_size must be positive or -1")
    return group_size


def _unpack_last(words, shifts=None):
    if shifts is None:
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=words.device)
    unpacked = words.unsqueeze(-1) >> shifts
    unpacked.bitwise_and_(15)
    return unpacked.flatten(-2)


def _pack_last(codes):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    width = codes.shape[-1]
    if width % 8:
        raise ValueError("Packed GPTQ codes require a last dimension divisible by eight")
    leading = codes.shape[:-1]
    rows = 1
    for dim in leading:
        rows *= dim
    out = torch.empty((rows, width // 8), dtype=torch.int32, device=codes.device)
    if rows:
        flat = codes.reshape(rows, width)
        chunk_rows = max(1, _GPTQ_PACK_TILE_ELEMENTS // max(1, width))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            chunk = flat[start:stop].to(torch.int32, copy=True).unflatten(-1, (-1, 8))
            chunk.bitwise_left_shift_(shifts)
            out[start:stop].copy_(chunk.sum(-1, dtype=torch.int32))
            del chunk
    return out.reshape(*leading, width // 8)


def _all_finite_tiled(tensor):
    if tensor.numel() == 0:
        return True
    cols = tensor.shape[-1] if tensor.ndim else 1
    rows = tensor.numel() // cols
    flat = tensor.reshape(rows, cols)
    chunk_rows = max(1, _GPTQ_CHECK_TILE_ELEMENTS // max(1, cols))
    peak = None
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        tile_peak = flat[start:stop].abs().amax()
        peak = tile_peak if peak is None else torch.maximum(peak, tile_peak)
    return bool(torch.isfinite(peak))


def _gptq_linear(x, weight, bias, out=None):
    if (
        x.device.type == "cuda"
        and torch.version.hip is None
        and x.dtype == weight.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_autocast_enabled("cuda")
        and (bias is None or bias.dtype != torch.float64)
    ):
        # CUDA can round split reductions in the output dtype. The FP32-output
        # operators have no autograd formula, so use the shared fallback for gradients.
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        )
        if not needs_grad:
            flat = x.reshape(-1, x.shape[-1])
            if bias is None:
                output = torch.mm(flat, weight.T, out_dtype=torch.float32)
            elif torch.compiler.is_compiling():
                output = torch.mm(flat, weight.T, out_dtype=torch.float32) + bias.float()
            else:
                output = torch.addmm(bias.float(), flat, weight.T, out_dtype=torch.float32)
            if out is not None:
                out.copy_(output.view(*x.shape[:-1], weight.shape[0]))
                return out
            return output.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])
    output = linear_with_checkpoint_bias(x, weight, bias)
    if out is not None:
        out.copy_(output)
        return out
    return output


class GPTQLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size, bias, *, checkpoint_format="gptq", row_tile_size=0):
        super().__init__()
        if in_features % 8 or out_features % 8 or checkpoint_format not in ("gptq", "gptq_v2"):
            raise ValueError("Standard INT4 GPTQ requires input and output widths divisible by eight")
        group = in_features if group_size == -1 else group_size
        groups = (in_features + group - 1) // group
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.checkpoint_format = checkpoint_format
        self.row_tile_size = row_tile_size
        self.register_buffer("qweight", torch.empty(in_features // 8, out_features, dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty(groups, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(groups, out_features))
        self.register_buffer("g_idx", torch.arange(in_features, dtype=torch.int32) // group)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._scale_range = None

    def _apply(self, fn, recurse=True):
        self._scale_range = None
        return super()._apply(fn, recurse=recurse)

    def set_scales(self, scales, *, device=None):
        # Evaluate the small range summary before moving source weights to CUDA.
        bound = scales.abs().amax().item() * 15
        with torch.inference_mode(False):
            value = scales.to(device=device)
            if torch.is_inference(value):
                value = value.clone()
        self.scales = value
        self._scale_range = (value, value._version, bound)

    def _weight_bound(self):
        scales = self.scales
        if torch.is_inference(scales):
            return scales.abs().amax().item() * 15
        cached = self._scale_range
        if cached is None or cached[0] is not scales or cached[1] != scales._version:
            self._scale_range = (scales, scales._version, scales.abs().amax().item() * 15)
        return self._scale_range[2]

    def _decode_tile(self, start, end, shifts, groups, decode_dtype, operand_dtype):
        codes = _unpack_last(self.qweight[:, start:end].T, shifts)
        zeros = _unpack_last(self.qzeros[:, start // 8 : end // 8], shifts)
        if self.checkpoint_format == "gptq":
            zeros.add_(1).bitwise_and_(15)
        codes.sub_(zeros[groups].T)
        del zeros
        decoded = codes.to(decode_dtype)
        del codes
        scale_tile = self.scales[:, start:end][groups].T
        decoded.mul_(scale_tile)
        del scale_tile
        if operand_dtype == decode_dtype:
            return decoded
        weight = decoded.to(operand_dtype)
        del decoded
        return weight

    def forward(self, x):
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected input with last dimension {self.in_features}, got shape {tuple(x.shape)}."
            )
        if x.device != self.qweight.device:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found {self.qweight.device} and {x.device}."
            )
        if self.out_features == 0:
            bias = self.bias
            if bias is not None and bias.device != x.device:
                raise RuntimeError(f"Expected bias on the same device as input, but found {bias.device} and {x.device}.")
            if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
                # Connect gradients using empty operands, without casting or flattening the input.
                empty_input = x[..., :0]
                if bias is None:
                    return empty_input.clone()
                return empty_input + bias.to(x.dtype)
            return x.new_empty((*x.shape[:-1], 0))
        if x.numel() == 0:
            if self.in_features == 0:
                raise ValueError("GPTQLinear requires positive input width")
            torch.finfo(x.dtype)  # Apply the same dtype check as the tiled path.
            shape = (*x.shape[:-1], self.out_features)
            if not torch.is_grad_enabled():
                return x.new_empty(shape)
            output = x.reshape(shape).clone() if x.requires_grad else x.new_empty(shape)
            # Empty slices give trainable operands shaped zero grads without reading their values.
            for operand in (self.scales, self.bias):
                if operand is not None and operand.requires_grad:
                    output = output + operand[:0].sum(dtype=x.dtype)
            return output
        # Tile outputs so peak expanded weight memory stays bounded on wide FFNs.
        tile = max(8, 8 * ((2**20 // self.in_features) // 8))
        groups = self.g_idx.long()
        bound = self._weight_bound()
        decode_dtype = (
            torch.float64 if bound > torch.finfo(torch.float32).max or x.dtype == torch.float64 else torch.float32
        )
        # Overflowing individual weights can still have a finite dot product.
        operand_dtype = decode_dtype if bound > torch.finfo(x.dtype).max else x.dtype
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=self.qweight.device)
        output = torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        for start in range(0, self.out_features, tile):
            end = min(start + tile, self.out_features)
            weight = self._decode_tile(start, end, shifts, groups, decode_dtype, operand_dtype)
            bias = self.bias[start:end] if self.bias is not None else None
            tile_out = output[..., start:end]
            if self.row_tile_size:
                project = partial(_gptq_linear, weight=weight, bias=bias)
                tile_output = fixed_row_projection(x, project, self.row_tile_size)
                tile_out.copy_(tile_output)
                del tile_output, project
            else:
                _gptq_linear(x, weight, bias, out=tile_out)
            del weight, tile_out
        return output


@torch.no_grad()
def quantize_gptq_weight(weight, *, group_size=128, checkpoint_format="gptq_v2"):
    """Pack groupwise affine RTN weights into GPTQ v1 or v2 on-disk layout."""
    if weight.ndim != 2 or not weight.numel() or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected a nonempty floating-point [out, in] projection")
    out_features, in_features = weight.shape
    group = in_features if group_size == -1 else group_size
    if type(group_size) is not int or group < 1 or in_features % group or in_features % 8 or out_features % 8:
        raise ValueError("INT4 GPTQ conversion requires aligned projection and group dimensions")
    if checkpoint_format not in ("gptq", "gptq_v2"):
        raise ValueError("Expected gptq or gptq_v2")
    grouped = weight.reshape(-1, group)
    if not _all_finite_tiled(grouped):
        raise ValueError("Weights and their decoded grid values must be finite")
    # Codes are 4-bit integers; keep the full code plane in uint8 instead of
    # the source weight dtype while the packer casts each lane to INT32.
    codes, scales, zeros = _quantize_affine_groups(grouped, 4, codes_dtype=torch.uint8)
    code_min, code_max = codes.aminmax(dim=1, keepdim=True)
    if not (
        ((code_min - zeros) * scales).isfinite().all()
        and ((code_max - zeros) * scales).isfinite().all()
    ):
        raise ValueError("Weights and their decoded grid values must be finite")
    zeros = zeros.reshape(out_features, -1).T.int()
    if checkpoint_format == "gptq":
        zeros = (zeros - 1) & 15
    return {
        "qweight": _pack_last(codes.reshape_as(weight)).T.contiguous(),
        "qzeros": _pack_last(zeros).contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
        "g_idx": torch.arange(in_features, device=weight.device, dtype=torch.int32) // group,
    }
