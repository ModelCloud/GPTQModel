# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils import vptq_cuda
from gptqmodel.utils.arch import cuda_capability


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("vector_len", "out_features", "rows", "expected_route"),
    [(4, 4096, 8, "fused"), (4, 4096, 9, "dense"),
     (8, 4096, 3, "fused"), (8, 4096, 4, "dense"), (8, 1024, 4, "fused")],
)
@torch.inference_mode()
def test_vptq_cuda_crossover_uses_packed_kernel_geometry(
    vector_len, out_features, rows, expected_route, monkeypatch,
):
    if not torch.cuda.is_available() or cuda_capability(torch.device("cuda")) not in ((8, 9), (12, 0)):
        pytest.skip("the tuned VPTQ cutoff requires SM 8.9 or SM 12.0")

    module = VPTQCudaLinear(
        bits=4, in_features=4096, out_features=out_features, bias=False,
        vector_lens=[-1, vector_len], num_centroids=[-1, 16],
        num_res_centroids=[-1, -1], group_size=4096, group_num=-1,
        enable_norm=False, enable_perm=False, dtype=torch.float16,
    ).cuda().eval()
    module.indices.zero_()
    module.centroids.weight.data.fill_(0.5)
    module.post_init()

    fused = vptq_cuda.vptq_cuda_linear
    dense = vptq_cuda.vptq_cuda_dequantize
    seen = []

    def observe_fused(*args, **kwargs):
        seen.append("fused")
        return fused(*args, **kwargs)

    def observe_dense(*args, **kwargs):
        seen.append("dense")
        return dense(*args, **kwargs)

    monkeypatch.setattr(vptq_cuda, "vptq_cuda_linear", observe_fused)
    monkeypatch.setattr(vptq_cuda, "vptq_cuda_dequantize", observe_dense)
    inputs = torch.full((rows, module.in_features), 0.125, device="cuda", dtype=torch.float16)
    actual = module(inputs)
    expected = torch.full_like(actual, 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert seen == [expected_route]
