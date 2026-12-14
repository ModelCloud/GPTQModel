# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real-kernel check that GPTQ Triton tiles never read past K.

`quant_matmul_248_kernel` has no K mask. For `in_features=1088` the old
pruner kept `BLOCK_SIZE_K=128`, which reads 64 columns past the row and
returned garbage (max abs error ~870 on an FP16 fixture).
"""

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear  # noqa: E402
from gptqmodel.nn_modules.triton_utils import kernels  # noqa: E402
from gptqmodel.quantization import FORMAT  # noqa: E402


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _module(in_features, out_features=128, bits=4, group_size=128):
    module = TritonV2Linear(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    ).cuda().eval()
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(-2**31, 2**31, module.qweight.shape, device="cuda", dtype=torch.int32)
        )
        module.qzeros.copy_(
            torch.randint(-2**31, 2**31, module.qzeros.shape, device="cuda", dtype=torch.int32)
        )
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    return module


def _decoded_weight(module):
    pack_factor = 32 // module.bits
    maxq = (1 << module.bits) - 1
    group_index = module.g_idx.to(torch.int64)
    shifts = torch.arange(pack_factor, device=module.qweight.device, dtype=torch.int64) * module.bits
    codes = ((module.qweight.to(torch.int64).unsqueeze(1) >> shifts[None, :, None]) & maxq)
    codes = codes.reshape(module.in_features, module.out_features)
    zeros = ((module.qzeros.to(torch.int64).unsqueeze(-1) >> shifts[None, None, :]) & maxq)
    zeros = zeros.reshape(module.scales.shape[0], module.out_features)
    return (codes - zeros[group_index]).float() * module.scales[group_index].float()


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("in_features", [1088, 896])
def test_quant_matmul_248_matches_fp64_oracle_for_non_multiple_k(in_features):
    torch.manual_seed(9712)
    module = _module(in_features)
    x = torch.randn(64, in_features, device="cuda", dtype=torch.float16)
    oracle = x.double() @ _decoded_weight(module).to(x.dtype).double()

    kernels.quant_matmul_248_kernel.cache.clear()
    out = kernels.quant_matmul_248(
        x, module.qweight, module.scales, module.qzeros, module.g_idx,
        module.bits, module.maxq,
    )
    torch.cuda.synchronize()

    assert out.dtype == torch.float16
    torch.testing.assert_close(out.double(), oracle, rtol=2e-3, atol=2e-3)
    tile = kernels.quant_matmul_248_kernel.best_config.kwargs["BLOCK_SIZE_K"]
    assert in_features % tile == 0
