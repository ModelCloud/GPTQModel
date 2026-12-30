# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA coverage for both VPTQ output epilogues, including empty calls."""

import pytest
import torch

from gptqmodel.utils.vptq_cuda import vptq_cuda_linear


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("vector_len", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [0, 1, 4, 128])
def test_vptq_epilogue_preserves_wide_output_on_current_stream(vector_len, dtype, rows):
    # Code zero reconstructs the constant matrix 1. The partial final vector
    # must read only the seven valid bias values, including on the vec4 path.
    with torch.cuda.stream(torch.cuda.Stream()):
        indices = torch.zeros(1, (7 + vector_len - 1) // vector_len, 32, dtype=torch.int32, device="cuda")
        centers = torch.ones(1, 256 * vector_len, device="cuda", dtype=dtype)
        x = torch.full((rows, 128), 512.0, dtype=dtype, device="cuda")
        wide = torch.arange(7, device="cuda", dtype=torch.float32) - 65536
        # Alternate launch variants on the same packed tensors. A premature
        # FP16 cast of the dot product would leave an infinite biased result.
        for bias in (None, wide, wide.abs().neg().clamp_min(-32768).to(dtype), None):
            actual = vptq_cuda_linear(
                x, indices, centers, None, None, None, None, None, None, bias,
                group_size=128, in_features=128, out_features=7, vector_len=vector_len,
                outlier_size=0, outlier_vector_len=1, num_centroids=256, num_res_centroids=0,
                index_bits=8, res_bits=0, norm_dim=0,
            )
            expected = torch.full((rows, 7), 65536.0, device="cuda")
            if bias is not None:
                expected += bias.float()
            torch.testing.assert_close(actual, expected.to(dtype), atol=0, rtol=0)
