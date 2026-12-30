# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Per-token-count Triton kernels must not recompile for every new M.

The GGUF wide-output restore kernel and the W4A/NVFP4 activation packers used to
declare the token count (and sizes derived from it) as ``tl.constexpr``. Every
new batch size then paid a full Triton compile (tens to hundreds of
milliseconds) on the first forward.
"""

import pytest
import torch


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _compiled_variants(kernel, device):
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton version does not expose device_caches")
    entry = caches[device]
    return len(entry[0])


@requires_cuda
@pytest.mark.cuda
def test_gguf_bias_cast_reuses_one_compilation_across_m():
    from gptqmodel.nn_modules.qlinear import gguf_bias_cuda, gguf_triton
    from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
    from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel

    in_features, out_features = 256, 64
    linear = torch.nn.Linear(in_features, out_features, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(1.0)
        linear.bias.zero_()
    source = GGUFTorchLinear(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=in_features, out_features=out_features,
        bias=True, register_buffers=False,
    )
    source.pack_original(linear, scales=None, zeros=None)
    source.post_init()
    module = GGUFTritonKernel(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=in_features, out_features=out_features,
        bias=True, register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    module = module.to("cuda").eval()

    device = torch.cuda.current_device()

    def variants():
        if gguf_bias_cuda.supported(torch.device("cuda", device)):
            return gguf_bias_cuda._kernel.cache_info().currsize
        kernel = gguf_triton._gguf_bias_repair_kernel
        return _compiled_variants(kernel, device) if kernel.device_caches else 0

    before = variants()

    for rows in (16, 17, 33, 64):
        module(torch.full((rows, in_features), 300.0, device="cuda", dtype=torch.bfloat16))

    after = variants()
    assert after > 0 and after - before <= 1


@requires_cuda
@pytest.mark.cuda
def test_w4a_grouped_fp8_gemm_reuses_one_compilation_across_m():
    from gptqmodel.nn_modules.qlinear import w4a_cuda

    if w4a_cuda.native_fp8_gemm_error() is not None:
        pytest.skip(f"native FP8 GEMM unavailable: {w4a_cuda.native_fp8_gemm_error()}")

    k, n = 256, 128
    weight = (torch.randn(k, n, device="cuda") / 4).to(torch.float8_e4m3fn)
    scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float32) + 0.5
    before = w4a_cuda._gemm.cache_info()

    for rows in (16, 17, 33, 64):
        w4a_cuda.fp8_linear(
            torch.randn(rows, k, device="cuda", dtype=torch.float16), weight, scales, None
        )

    after = w4a_cuda._gemm.cache_info()
    assert after.misses - before.misses <= 1
    assert after.hits - before.hits >= 3


@requires_cuda
@pytest.mark.cuda
def test_nvfp4_pack_reuses_one_compilation_across_m():
    from gptqmodel.nn_modules.qlinear import w4a_nvfp4_cuda as native

    if torch.version.hip or native.driver is None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Native NVFP4 activation packing requires SM89+ and CUDA bindings")

    before = native._pack_kernel.cache_info()
    global_scale = torch.tensor([1.0], device="cuda")
    for rows in (16, 17, 33, 64):
        native.nvfp4_pack_and_swizzle(
            torch.randn(rows, 256, device="cuda", dtype=torch.float16),
            global_scale,
            recipe="nvidia",
        )

    after = native._pack_kernel.cache_info()
    assert after.misses - before.misses <= 1
    assert after.hits - before.hits >= 3
