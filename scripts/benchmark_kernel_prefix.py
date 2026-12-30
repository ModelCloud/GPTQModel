# SPDX-License-Identifier: Apache-2.0
"""Compare the same Triton kernel with stock and prefixed entry names on CUDA."""

import torch

from scripts.bench_ab import ab, format_result


def compare(m, q, scales, zeros, groups, weights):
    import triton

    from gptqmodel.nn_modules.triton_utils import gptq_gemm, gptq_gemv

    k, n = weights.shape
    x = torch.randint(-4, 5, (m, k), device="cuda").half()
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    expected = (x.float() @ weights).half()
    if m <= 16:
        fn = gptq_gemv._gptq_gemv_kernel
        cfg = gptq_gemv.launch_config(x.device)
        grid = (triton.cdiv(n, cfg.block_n), m)
        args = (x, q, scales, zeros, groups, x, y, k, n, k // 128, 1,
                gptq_gemv.block_k_for(k, x.device), cfg.block_n, 4, False)
        options = {"num_warps": cfg.num_warps}
    else:
        fn = gptq_gemm._gptq_gemm_small_m_kernel
        cfg = gptq_gemm.launch_config(x.device)
        bm, bn = gptq_gemm.tile_for_m(cfg, m)
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
        args = (x, q, scales, zeros, groups, x, y, m, k, n, k // 128, 1,
                bm, bn, cfg.block_k, 4, False, 1, False)
        options = {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages}
    stock = triton.jit(fn.fn)

    def baseline():
        return stock[grid](*args, **options)

    def candidate():
        return fn[grid](*args, **options)

    for launch in (baseline, candidate):
        y.fill_(float("nan"))
        binary = launch()
        assert binary.name.startswith("cutlass_") == (launch is candidate), binary.name
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        print(binary.name, "max error", (expected - y).abs().max().item())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate()
    y.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    print(format_result(f"M={m}", ab(baseline, candidate)), flush=True)


def main():
    import triton

    torch.manual_seed(2)
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    k = n = 2048
    codes = torch.randint(0, 16, (k, n), device="cuda", dtype=torch.int32)
    # Dyadic weights and integer activations give an exact FP32 accumulation oracle.
    weights = (codes - 8).float() / 16
    shifts = torch.arange(8, device="cuda", dtype=torch.int32) * 4
    q = (codes.view(-1, 8, n) << shifts[None, :, None]).sum(1).int()
    scales = torch.full((k // 128, n), 1 / 16, device="cuda", dtype=torch.float16)
    zeros = torch.full((k // 128, n // 8), 0x88888888 - 2**32, device="cuda", dtype=torch.int32)
    groups = torch.arange(k, device="cuda", dtype=torch.int32) // 128
    for m in (1, 4, 16, 256, 1024):
        compare(m, q, scales, zeros, groups, weights)


if __name__ == "__main__":
    main()
