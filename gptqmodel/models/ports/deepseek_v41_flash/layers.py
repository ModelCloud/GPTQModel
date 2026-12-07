# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Operators for the published DeepSeek-V4.1-Flash weight format."""

import torch
from torch import nn

from gptqmodel_torch.deepseek_v41.layers import (
    V41Expert as V41Expert,
)
from gptqmodel_torch.deepseek_v41.layers import (
    V41HyperConnection as V41HyperConnection,
)
from gptqmodel_torch.deepseek_v41.layers import (
    V41MoE as V41MoE,
)
from gptqmodel_torch.deepseek_v41.layers import (
    V41PackedLinear as V41PackedLinear,
)
from gptqmodel_torch.deepseek_v41.layers import (
    V41RMSNorm as V41RMSNorm,
)
from gptqmodel_torch.deepseek_v41.layers import (
    V41Router as V41Router,
)
from gptqmodel_torch.deepseek_v41.layers import (
    _quantize_fp8_blocks as _quantize_fp8_blocks,
)
from gptqmodel_torch.deepseek_v41.layers import (
    collapse_streams as collapse_streams,
)
from gptqmodel_torch.deepseek_v41.layers import (
    expand_streams as expand_streams,
)
from gptqmodel_torch.deepseek_v41.layers import (
    fp4_roundtrip as fp4_roundtrip,
)
from gptqmodel_torch.deepseek_v41.layers import (
    fp8_roundtrip as fp8_roundtrip,
)

from ....utils.macaq_triton import mxfp8_scaled_linear
from ....utils.marlin import (
    gptq_marlin_gemm,
    marlin_make_workspace_new,
    mxfp4_marlin_prepare,
    mxfp8_marlin_prepare,
)
from ....utils.marlin_scalar_type import scalar_types


class V41NativeMXLinear(nn.Module):
    """Run block-scaled MMA directly from the checkpoint's packed bytes."""

    def __init__(self, source):
        super().__init__()
        self.groups = source.groups
        self.register_buffer("weight", source.weight if source.fp4 else source.weight.view(torch.uint8))
        self.register_buffer("scale", source.scale.view(torch.uint8))

    def forward(self, x):
        codes, scale = _quantize_fp8_blocks(x)
        # These scales are powers of two. The FP32 exponent is the E8M0 byte.
        exponents = (scale.view(torch.int32) >> 23).to(torch.uint8).squeeze(-1)
        return mxfp8_scaled_linear(
            codes.flatten(-2), exponents, self.weight, self.scale, groups=self.groups, dtype=x.dtype,
        )


class V41MarlinLinear(nn.Module):
    """Execute the released MX weight codes in Marlin's packed layout."""

    def __init__(self, source):
        super().__init__()
        self.groups = source.groups
        self.in_features = source.in_features
        self.group_width = source.out_features // source.groups
        self.weight_type = scalar_types.float4_e2m1f if source.fp4 else scalar_types.float8_e4m3fn
        if source.fp4:
            prepare = mxfp4_marlin_prepare
            scales = source.scale
        else:
            prepare = mxfp8_marlin_prepare
            # DeepSeek shares each 32x32 exponent across 32 output rows.
            # Marlin reads one exponent byte per output row and K group.
            scales = source.scale.view(torch.uint8).repeat_interleave(32, dim=0).view(source.scale.dtype)
        if self.groups == 1:
            qweight, scales = prepare(source.weight, scales)
        else:
            weights = source.weight.split(self.group_width)
            packed = [prepare(weight, scale) for weight, scale in zip(weights, scales.split(self.group_width), strict=True)]
            qweights, group_scales = zip(*packed, strict=True)
            qweight, scales = torch.stack(qweights), torch.stack(group_scales)
        self.register_buffer("qweight", qweight)
        # Keep the exponent bytes opaque to dtype-changing module moves.
        self.register_buffer("scales", scales.view(torch.uint8))

    def _project(self, x, qweight, scales, workspace):
        flat = x.reshape(-1, self.in_features).contiguous()
        output = gptq_marlin_gemm(
            a=flat, c=None, b_q_weight=qweight, b_bias=None, b_scales=scales,
            global_scale=None, b_zeros=None, g_idx=None, perm=None, workspace=workspace,
            b_q_type=self.weight_type, size_m=flat.size(0), size_n=self.group_width,
            size_k=self.in_features, use_fp32_reduce=True,
        )
        return output.reshape(*x.shape[:-1], self.group_width)

    def forward(self, x):
        if not x.is_cuda or x.dtype != torch.bfloat16:
            raise ValueError("DeepSeek V4.1 Marlin projections require CUDA bfloat16 activations")
        x = fp8_roundtrip(x)
        # Each forward owns its locks so concurrent streams do not share them.
        workspace = marlin_make_workspace_new(x.device)
        scales = self.scales.view(torch.float8_e8m0fnu)
        if self.groups == 1:
            return self._project(x, self.qweight, scales, workspace)
        return torch.stack([
            self._project(group, qweight, group_scales, workspace)
            for group, qweight, group_scales in zip(x.unbind(-2), self.qweight, scales, strict=True)
        ], dim=-2)
