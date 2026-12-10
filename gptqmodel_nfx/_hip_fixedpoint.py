# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RDNA4 NF57 inference for square 4096 and 8192 weights.

Eligible magnitudes are exact 84-bit unsigned integers times 2**-80.
A 128-column panel uses 18 MiB for int32 products. At K=8192 the activation
and weight digits occupy 24 and 12 MiB respectively. The transient 8 MiB
decoded panel is released before the zero-workspace hipBLASLt product.
"""

from functools import lru_cache

import torch

from ._nf57_digits import accumulate


@lru_cache(maxsize=1)
def _panel_mm():
    from torch.utils.cpp_extension import load

    from ._ext import hip_source_root
    from .hip import source_root

    # Keep the hipBLASLt development library optional for ordinary HIP
    # inference. Its absence selects the same bounded native FP64 fallback.
    name = "gptqmodel_nfx_hip_int8"
    source = source_root() / "nfx_hip_int8.cu"
    try:
        staged = hip_source_root(name, source)
        module = load(name=name, sources=[str(staged / source.name)], extra_ldflags=["-lhipblaslt"])
    except (OSError, RuntimeError, ImportError):
        return None
    return module.nf57_int8_panel


def linear(layer, x):
    rows, k = x.shape
    n = layer.out_features
    width = 256 if rows == 64 else 128
    panel_mm = _panel_mm()
    if panel_mm is None:
        return None
    decode = layer.load_kernel().decode57_bits
    invalid = torch.zeros(1, dtype=torch.int32, device=x.device)
    output = x.new_empty(rows, n)
    for inputs, part in zip(x.split(256), output.split(256)):
        if not accumulate(layer, inputs, part, invalid, width, decode, panel_mm):
            return None
    if invalid.item():
        return None
    if layer.bias is not None:
        output.add_(layer.bias)
    return output
