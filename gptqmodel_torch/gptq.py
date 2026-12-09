# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch projections and weight-only RTN export for standard INT4 GPTQ checkpoints."""

import torch
from torch import nn

from .awq_quantize import _quantize_affine_groups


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


def _unpack_last(words):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=words.device)
    return ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def _pack_last(codes):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    return (codes.to(torch.int32).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)


class GPTQLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size, bias, *, checkpoint_format="gptq"):
        super().__init__()
        if in_features % 8 or out_features % 8 or checkpoint_format not in ("gptq", "gptq_v2"):
            raise ValueError("Standard INT4 GPTQ requires input and output widths divisible by eight")
        group = in_features if group_size == -1 else group_size
        groups = (in_features + group - 1) // group
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.checkpoint_format = checkpoint_format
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

    def forward(self, x):
        # Tile outputs so peak expanded weight memory stays bounded on wide FFNs.
        tile = max(8, 8 * ((2**20 // self.in_features) // 8))
        groups = self.g_idx.long()
        bound = self._weight_bound()
        decode_dtype = (
            torch.float64 if bound > torch.finfo(torch.float32).max or x.dtype == torch.float64 else torch.float32
        )
        # Overflowing individual weights can still have a finite dot product.
        operand_dtype = decode_dtype if bound > torch.finfo(x.dtype).max else x.dtype
        wide_bias = (
            self.bias is not None
            and self.bias.dtype != x.dtype
            and torch.finfo(self.bias.dtype).bits >= torch.finfo(x.dtype).bits
        )
        cuda_fp32_reduce = (
            operand_dtype == x.dtype
            and x.device.type == "cuda"
            and torch.version.hip is None
            and x.dtype in (torch.float16, torch.bfloat16)
            and not torch.is_autocast_enabled("cuda")
            and (self.bias is None or self.bias.dtype != torch.float64)
        )
        narrow_linear = operand_dtype == x.dtype and not wide_bias
        # A 2-D biased linear uses addmm even when the original input is
        # strided. Batched matmul followed by bias can round too early.
        flat = x.reshape(-1, x.shape[-1]) if cuda_fp32_reduce or (narrow_linear and self.bias is not None) else x
        output_shape = x.shape[:-1]
        outputs = []
        for start in range(0, self.out_features, tile):
            end = min(start + tile, self.out_features)
            codes = _unpack_last(self.qweight[:, start:end].T)
            zeros = _unpack_last(self.qzeros[:, start // 8 : end // 8])
            if self.checkpoint_format == "gptq":
                zeros = (zeros + 1) & 15
            weight = (codes - zeros[groups].T).to(decode_dtype) * self.scales[:, start:end][groups].T
            weight = weight.to(operand_dtype)
            bias = self.bias[start:end] if self.bias is not None else None
            if cuda_fp32_reduce:
                # CUDA can split the reduction and round each partial sum in the output dtype.
                # The FP32-output operators have no autograd formula, so keep the linear
                # path when a caller differentiates through an operand.
                needs_grad = torch.is_grad_enabled() and (
                    x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
                )
                if not needs_grad:
                    if bias is None:
                        output = torch.mm(flat, weight.T, out_dtype=torch.float32)
                    elif torch.compiler.is_compiling():
                        output = torch.mm(flat, weight.T, out_dtype=torch.float32) + bias.float()
                    else:
                        output = torch.addmm(bias.float(), flat, weight.T, out_dtype=torch.float32)
                    outputs.append(output.to(x.dtype).reshape(*output_shape, end - start))
                    continue
            # Autocast can narrow either the regular projection or the wide epilogue.
            with torch.autocast(x.device.type, enabled=False):
                if narrow_linear:
                    if bias is not None:
                        bias = bias.to(operand_dtype)
                    output = nn.functional.linear(flat, weight, bias)
                else:
                    wide_dtype = (
                        torch.float64
                        if decode_dtype == torch.float64 or (bias is not None and bias.dtype == torch.float64)
                        else torch.float32
                    )
                    if bias is not None:
                        bias = bias.to(wide_dtype)
                    output = nn.functional.linear(x.to(wide_dtype), weight.to(wide_dtype), bias)
            outputs.append(output.to(x.dtype).reshape(*output_shape, end - start))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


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
    codes, scales, zeros = _quantize_affine_groups(grouped, 4)
    if not (torch.isfinite(grouped) & torch.isfinite((codes - zeros) * scales)).all():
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
