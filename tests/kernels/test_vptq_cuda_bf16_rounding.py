# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ CUDA dense decode must round the codebook sum once to the activation dtype."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.vptq import pack_vptq_indices


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="VPTQ CUDA native reconstruction requires NVIDIA CUDA",
)

SMALL_CENTROID = 1.0 + 2.0**-8
SMALL_RESIDUAL = 2.0**-12
SMALL_SUM = SMALL_CENTROID + SMALL_RESIDUAL


def _module(cls, *, vector_len=4):
    return cls(
        bits=4,
        in_features=32,
        out_features=8,
        bias=False,
        vector_lens=(-1, vector_len),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        dtype=torch.float16,
        group_size=-1,
    ).cuda().eval()


def _single_sum_expected() -> torch.Tensor:
    # FP32 reconstruction rounded once to the BF16 activation dtype.
    return torch.tensor(SMALL_SUM, dtype=torch.float32).to(torch.bfloat16)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("vector_len", [4, 8])
@pytest.mark.parametrize("cls", [VPTQCudaLinear, VPTQLinear])
@torch.inference_mode()
def test_vptq_bf16_rounds_codebook_sum_once(vector_len, cls):
    module = _module(cls, vector_len=vector_len)
    module.indices.zero_()
    module.centroids.weight.fill_(SMALL_CENTROID)
    module.res_centroids.weight.fill_(SMALL_RESIDUAL)
    module.post_init()

    x = torch.zeros((1, 32), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 1.0
    out = module(x)

    expected = _single_sum_expected()
    assert expected.item() == 1.0078125
    assert out.dtype is torch.bfloat16
    assert out[0, 0].item() == expected.item()


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("vector_len", [4, 8])
@torch.inference_mode()
def test_vptq_cuda_bf16_rounds_once_when_fp16_range_overflows(vector_len):
    """A wide codebook bound must not force an FP16 intermediate on a small value."""

    module = _module(VPTQCudaLinear, vector_len=vector_len)
    device = module.indices.device
    num_indices = module.num_indices

    main_codes = torch.ones((1, num_indices, 32), dtype=torch.int64, device=device)
    res_codes = torch.ones((1, num_indices, 32), dtype=torch.int64, device=device)
    main_codes[:, :, 0] = 0
    res_codes[:, :, 0] = 0
    module.indices.copy_(
        pack_vptq_indices(main_codes, 4, res_indices=res_codes, res_bits=1)
    )

    centroids = module.centroids.weight.view(1, 16, vector_len)
    residuals = module.res_centroids.weight.view(1, 2, vector_len)
    centroids[:, 0].fill_(40000.0)
    centroids[:, 1].fill_(SMALL_CENTROID)
    residuals[:, 0].fill_(40000.0)
    residuals[:, 1].fill_(SMALL_RESIDUAL)
    module.post_init()
    assert not module._cuda_half_range_fits()

    x = torch.zeros((1, 32), dtype=torch.bfloat16, device=device)
    x[0, 1] = 1.0
    out = module(x)

    expected = _single_sum_expected()
    assert out.dtype is torch.bfloat16
    assert out[0, 0].item() == expected.item()


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_fp32_activation_keeps_codebook_rounding():
    """FP32 activations retain the established FP16 codebook rounding policy."""

    module = _module(VPTQCudaLinear, vector_len=4)
    module.indices.zero_()
    module.centroids.weight.fill_(1000.0)
    module.res_centroids.weight.fill_(SMALL_RESIDUAL)
    module.post_init()

    x = torch.zeros((1, 32), dtype=torch.float32, device="cuda")
    x[0, 0] = 1.0
    out = module(x)

    assert out.dtype is torch.float32
    assert out[0, 0].item() == 1000.0
