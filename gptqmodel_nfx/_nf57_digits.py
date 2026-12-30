# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact signed base-128 NF57 digit panels shared by Ada and RDNA4."""

from functools import cache

import torch


@cache
def _kernels(device):
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver

    from ._ext import source_root

    major, minor = torch.cuda.get_device_capability(device)
    module, split = compile_cuda(source_root() / "nf57_digits.cu", b"cutlass_split", [f"-arch=sm_{major}{minor}"])
    return module, split, _check(driver.cuModuleGetFunction(module, b"cutlass_combine"))


def accumulate(layer, x, output, invalid, width, decode, panel_mm):
    rows, k = x.shape
    n = layer.out_features
    # A single allocation for both digit matrices leaves the decoded panel
    # free to release its allocator segment for the larger integer product.
    digits = torch.empty((12 * (rows + width), k), dtype=torch.int8, device=x.device)
    a, b = digits.split((12 * rows, 12 * width), dim=0)
    if torch.version.hip:
        from ._nf57_hip_digits import cutlass_combine, cutlass_split

        cutlass_split[(rows * k // 256,)](x, a, invalid, rows * k)
    else:
        from ._nf57_cuda import _encode, _merge

        _, split, combine = _kernels(x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        _encode(split, stream, x, a, invalid)
    for start in range(0, n, width):
        packed = layer.packed[start:start + width]
        panel = decode(packed, layer.escapes, layer.exp_base, width, k).view(torch.float64)
        if torch.version.hip:
            cutlass_split[(width * k // 256,)](panel, b, invalid, width * k)
        else:
            _encode(split, stream, panel, b, invalid)
        del panel
        products = panel_mm(a, b)
        if products is None:
            return False
        if torch.version.hip:
            cutlass_combine[(rows * width // 128,)](products, output, start, rows, width, n)
        else:
            _merge(combine, stream, products, output, start, width, digits=True)
        del products
    return True
