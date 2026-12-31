# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 native packed CUDA decode + matmul versus TorchLinear dispatch.

Run with PYTHONPATH=. python tests/benchmark/benchmark_gptq_cuda_small_m.py
on NVIDIA SM80+ with CUDA bindings installed.
"""

import argparse
import statistics

import torch

from gptqmodel.nn_modules.qlinear import _packed_cuda
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


SHAPES = [
    (4096, 4096),
    (4096, 11008),
    (11008, 4096),
    (4096, 14336),
    (14336, 4096),
    (2048, 2048),
]
MS = [1, 2, 8, 16, 64]


def _make(module_cls, in_features, out_features, dtype, bits=4, group_size=128):
    module = module_cls(
        bits=bits, group_size=group_size, sym=False, format=FORMAT.GPTQ_V2, desc_act=False,
        in_features=in_features, out_features=out_features,
        pack_dtype=torch.int32, bias=False, register_buffers=True,
    ).to(device="cuda", dtype=dtype).eval()
    module.optimize = lambda *args, **kwargs: None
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


def _bench(fn, flush):
    for _ in range(10):
        fn()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(50)]
    for start, end in events:
        flush.zero_()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in events) * 1000


def _dense_forward(module, x):
    weight = _packed_cuda.decode(x.dtype, module.qweight, module.scales, module.qzeros, module.g_idx, module.bits)
    if weight is None:
        raise RuntimeError("Expected native packed CUDA decoder on SM80+ with CUDA bindings")
    return x @ weight


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--bits", choices=[2, 3, 4, 8], type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    torch.manual_seed(3982)
    flush = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    print("# Cold-L2 median us")
    print("K N M cuda_decode_mm torch_forward speedup")
    for k, n in SHAPES:
        module = _make(TorchLinear, k, n, dtype, args.bits, args.group_size)
        for m in MS:
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            baseline = _bench(lambda: _dense_forward(module, x), flush)
            forward = _bench(lambda: module(x), flush)
            print(f"{k} {n} {m} {baseline:.2f} {forward:.2f} {baseline / forward:.2f}x")


if __name__ == "__main__":
    main()
