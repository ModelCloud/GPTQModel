# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils import vptq_cuda
from gptqmodel.utils.arch import cuda_capability


SM89_CASES = [
    # vec4 kernel cutoffs by output width.
    (4, 1024, 8, "fused"),
    (4, 1024, 9, "dense"),
    (4, 2304, 6, "fused"),
    (4, 2304, 7, "dense"),
    (4, 2560, 5, "fused"),
    (4, 2560, 6, "dense"),
    (4, 4096, 5, "fused"),
    (4, 4096, 6, "dense"),
    # Generic kernel cutoffs by output width.
    (8, 1024, 2, "fused"),
    (8, 1024, 3, "dense"),
    (8, 1280, 2, "fused"),
    (8, 1280, 3, "dense"),
    (8, 1536, 1, "fused"),
    (8, 1536, 2, "dense"),
    (8, 4096, 1, "fused"),
    (8, 4096, 2, "dense"),
    (8, 4096, 4, "dense"),
    (16, 1024, 2, "fused"),
    (16, 1024, 3, "dense"),
    (16, 4096, 1, "fused"),
    (16, 4096, 2, "dense"),
    (16, 4096, 4, "dense"),
    (2, 4096, 1, "fused"),
    (2, 4096, 2, "dense"),
]

SM120_CASES = [
    (4, 1024, 8, "fused"),
    (4, 1024, 9, "dense"),
    (4, 4096, 8, "fused"),
    (4, 4096, 9, "dense"),
    (8, 1024, 4, "fused"),
    (8, 1024, 5, "dense"),
    (8, 4096, 3, "fused"),
    (8, 4096, 4, "dense"),
    (16, 4096, 4, "fused"),
    (16, 4096, 5, "dense"),
]

CASES = [
    ((8, 9), *case) for case in SM89_CASES
] + [
    ((12, 0), *case) for case in SM120_CASES
]


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("capability", "vector_len", "out_features", "rows", "expected_route"),
    CASES,
)
@torch.inference_mode()
def test_vptq_cuda_crossover_uses_packed_kernel_geometry(
    capability, vector_len, out_features, rows, expected_route, monkeypatch,
):
    if not torch.cuda.is_available():
        pytest.skip("the tuned VPTQ cutoff requires an NVIDIA CUDA device")
    if cuda_capability(torch.device("cuda")) != capability:
        pytest.skip(f"the tuned VPTQ cutoff case is for SM {capability[0]}.{capability[1]}")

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


@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_crossover_preserves_wide_codebook_range(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("the tuned VPTQ cutoff requires an NVIDIA CUDA device")
    if cuda_capability(torch.device("cuda")) != (8, 9):
        pytest.skip("the vec16 SM 8.9 cutoff routes four rows to the dense path")

    module = VPTQCudaLinear(
        bits=4, in_features=4096, out_features=4096, bias=False,
        vector_lens=[-1, 16], num_centroids=[-1, 16],
        num_res_centroids=[-1, 16], group_size=4096, group_num=-1,
        enable_norm=False, enable_perm=False, dtype=torch.float16,
    ).cuda().eval()
    module.indices.zero_()
    module.centroids.weight.data.fill_(40000.0)
    module.res_centroids.weight.data.fill_(40000.0)
    module.post_init()
    assert not module._cuda_half_range_fits()

    seen = []
    dequantize = vptq_cuda.vptq_cuda_dequantize

    def observe_dense(*args, **kwargs):
        seen.append("dense")
        return dequantize(*args, **kwargs)

    monkeypatch.setattr(vptq_cuda, "vptq_cuda_dequantize", observe_dense)
    inputs = torch.full((4, module.in_features), 2.0 ** -13, device="cuda", dtype=torch.float16)
    actual = module(inputs)
    torch.testing.assert_close(actual, torch.full_like(actual, 40000.0), rtol=0, atol=0)
    assert seen == ["dense"]
