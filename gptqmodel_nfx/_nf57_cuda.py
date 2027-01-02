# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF57 packed prefill kernel launches shared by both INT8 panel formats."""

import ctypes

from gptqmodel_torch._nvrtc import _check, driver


_ENCODE = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
_ENCODE_PACKED = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                  ctypes.c_void_p, ctypes.c_void_p)
_MERGE = (ctypes.c_void_p,) * 2 + (ctypes.c_int,) * 4


def _encode(kernel, stream, x, out, invalid):
    count = x.numel()
    args = (x.data_ptr(), out.data_ptr(), invalid.data_ptr(), count)
    _check(driver.cuLaunchKernel(kernel, (count + 127) // 128, 1, 1, 128, 1, 1, 0, stream, (args, _ENCODE), 0))


def _encode_packed(kernel, stream, packed, escapes, exp_base, width, k, out, invalid):
    count = width * k
    args = (packed.data_ptr(), escapes.data_ptr(), escapes.shape[0], exp_base, width, k, out.data_ptr(),
            invalid.data_ptr())
    _check(driver.cuLaunchKernel(kernel, (count + 127) // 128, 1, 1, 128, 1, 1, 0, stream, (args, _ENCODE_PACKED), 0))


def _merge(kernel, stream, products, result, start, width, *, digits=False):
    count = result.shape[0] * width
    args = (products.data_ptr(), result.data_ptr(), start, result.shape[0] if digits else count, width, result.shape[1])
    _check(driver.cuLaunchKernel(kernel, (count + 127) // 128, 1, 1, 128, 1, 1, 0, stream, (args, _MERGE), 0))
