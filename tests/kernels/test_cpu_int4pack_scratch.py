# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU GPTQ repack must only need one full int32 matrix alongside the packed output."""

import pytest
import torch

from tests.kernels.test_cpu_int4_mmap_detach_4785 import (
    TorchAtenLinear,
    TorchFusedLinear,
    _aten_available,
    _packed_module,
)
from tests.kernels.test_torch_int8_repack_scratch import _LiveBytesProbe


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("cls", [TorchAtenLinear, TorchFusedLinear])
@pytest.mark.parametrize("reorder", [False, True])
def test_cpu_int4pack_scratch(cls, reorder):
    module = _packed_module(cls)
    if reorder:
        module.g_idx = module.g_idx.flip(0)
    words = module.qweight
    shifts = torch.arange(0, 32, 4)
    codes = ((words.unsqueeze(1) >> shifts[:, None]) & 15).flatten(0, 1)
    order = torch.argsort(module.g_idx, stable=True)
    expected = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes[order].t().int().contiguous(), 1)
    probe = _LiveBytesProbe(ignore=module.buffers())
    with probe:
        module.transform_cpu(torch.bfloat16)
    assert torch.equal(module.qweight, expected)
    assert probe.peak < 5 * codes.numel()


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("cls", [TorchAtenLinear, TorchFusedLinear])
@pytest.mark.parametrize("reorder", [False, True])
def test_cpu_int4pack_checkpoint_scratch(cls, reorder):
    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import rebuild_gptq_qweight

    module = _packed_module(cls)
    if reorder:
        module.g_idx = module.g_idx.flip(0)
    original = module.qweight.clone()
    module.transform_cpu(torch.bfloat16)
    probe = _LiveBytesProbe(ignore=module.buffers())
    with probe:
        rebuilt = rebuild_gptq_qweight(module)
    assert torch.equal(rebuilt, original)
    # Include the result, inverse permutation and a single widened lane.
    assert probe.peak < 3 * module.in_features * module.out_features, probe.peak
