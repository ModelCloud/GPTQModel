# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.utils import macaq_triton


@pytest.mark.cuda
@pytest.mark.parametrize("wide_weight", [False, True])
@torch.inference_mode()
def test_macaq_w4a16_decodes_once_in_the_consuming_dtype(wide_weight):
    if not torch.cuda.is_available() or torch.version.hip is not None or not macaq_triton.TRITON_AVAILABLE:
        pytest.skip("NVIDIA Triton required")
    n, k = 128, 256
    packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((n, k // 32), 123, dtype=torch.uint8, device=packed.device)
    x = torch.zeros((16, k), dtype=torch.float16, device=packed.device)
    x[:, 0] = 0.5
    bias = torch.full((n,), 0.0625, dtype=torch.float32, device=packed.device)

    def run():
        return macaq_triton.mxfp4_w4a16_linear(x, packed, scales, bias=bias, wide_weight=wide_weight)

    run()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result = run()
    torch.testing.assert_close(result, torch.full_like(result, 0.09375), rtol=0, atol=0)
    weight_casts = [event for event in profile.key_averages(group_by_input_shape=True)
                    if event.key == "aten::_to_copy" and event.input_shapes[0] == [n, k]]
    assert not weight_casts
