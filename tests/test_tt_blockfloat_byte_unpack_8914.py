# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.tt_blockfloat_quant import _unpack_codes


@pytest.mark.parametrize("size", [511, 512])
def test_bf4_unpack_preserves_both_nibbles_and_odd_tail(size):
    packed = torch.arange(256, dtype=torch.uint8)
    expected = torch.tensor([nibble for byte in range(256) for nibble in (byte % 16, byte // 16)],
                            dtype=torch.uint8)
    assert torch.equal(_unpack_codes(packed, 4, (1, size)), expected[:size].reshape(1, size))


def test_bf4_portable_inference_does_not_widen_packed_code_planes():
    class PackedWidening(TorchDispatchMode):
        def __init__(self):
            self.events = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.ops.aten.stack.default and args[0][0].dtype == torch.int16:
                self.events.append(args[0][0].shape)
            return func(*args, **kwargs)

    values = torch.arange(512).reshape(8, 64)
    codes = (values % 16).to(torch.uint8)
    exponents = ((values[:, ::16] // 16) % 5 - 2).to(torch.int8)
    weight = torch.ldexp((codes.float() - 7) / 4, exponents.repeat_interleave(16, dim=1).int())
    x = ((values[:1] % 11) - 5).float()
    layer = TTBlockfloatLinear(bits=4, in_features=64, out_features=8, bias=False,
                              backend=BACKEND.TT_BLOCKFLOAT, dtype=torch.float32).eval()
    layer.set_quantized_state(codes, exponents)
    with torch.inference_mode(), PackedWidening() as trace:
        actual = layer(x)
    torch.testing.assert_close(actual, x @ weight.T, rtol=0, atol=0)
    assert trace.events == []
