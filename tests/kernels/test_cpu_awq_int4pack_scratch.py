# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU AWQ int4pack should not expand checkpoint words to full int64 planes."""

import pytest
import torch

from tests.kernels.test_awq_runtime_dtype_storage import (
    TorchAtenAwqLinear,
    TorchFusedAwqLinear,
    _build_checkpoint,
    _copy_checkpoint,
)
from tests.kernels.test_cpu_int4_mmap_detach_4785 import _aten_available
from tests.kernels.test_torch_int8_repack_scratch import _LiveBytesProbe


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("cls", [TorchAtenAwqLinear, TorchFusedAwqLinear])
@pytest.mark.parametrize("sym", [False, True])
def test_cpu_awq_int4pack_scratch(cls, sym):
    codes, zeros, words, packed_zeros, scales, bias = _build_checkpoint(256, 128, 32, sym=sym)
    module = cls(
        bits=4, group_size=32, sym=sym, desc_act=False, in_features=256,
        out_features=128, bias=True, register_buffers=True,
    )
    _copy_checkpoint(module, words, packed_zeros, scales, bias)
    module.eval()
    expected = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes.t().contiguous(), 1)
    probe = _LiveBytesProbe(ignore=module.buffers())
    with probe:
        if cls is TorchAtenAwqLinear:
            module.transform_cpu(torch.bfloat16)
        else:
            module.transform_cpu_awq(torch.bfloat16)
    assert torch.equal(module.qweight, expected)
    assert torch.equal(module._cpu_zero_codes, zeros)
    assert probe.peak < 5 * codes.numel()
    assert module._cpu_zero_codes.dtype == torch.uint8


@pytest.mark.parametrize("avx512", [False, True])
def test_cpu_awq_checkpoint_inverse_scratch(avx512):
    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import (
        rebuild_avx512_awq_qweight,
        rebuild_awq_qweight,
    )
    from tests.test_cpu_int4_snapshot_5013 import _AwqAvx512RuntimeLayout, _pack_awq_int4_mirror

    codes, _, words, zeros, _, _ = _build_checkpoint(256, 128, 32, sym=False)
    if avx512:
        packed, _ = _pack_awq_int4_mirror(words, zeros, 128, 256)
        rebuild = rebuild_avx512_awq_qweight
    else:
        if not _aten_available():
            pytest.skip("ATen CPU int4pack ops are unavailable")
        packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes.t().contiguous(), 1)
        rebuild = rebuild_awq_qweight
    module = _AwqAvx512RuntimeLayout(packed, 128, 256)
    with _LiveBytesProbe(ignore=(packed,)) as probe:
        actual = rebuild(module)
    assert torch.equal(actual, words)
    # Allow unpacked byte planes, output words and one widened lane.
    assert probe.peak < 4 * codes.numel(), probe.peak
