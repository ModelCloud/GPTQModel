# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Measure symmetric vs mirrored TorchLinear with identical decoded weights.

Run from the project root with PYTHONPATH=. python tests/benchmark/benchmark_iterative_gptq.py
Both grids are packed normally. This does not measure AUTO selection or Marlin.
"""

import argparse
import statistics
import time

import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.iterative_gptq import _export_grid


def _layer(codes, steps, bits, mirror, device):
    n = codes.size(0)
    midpoint = 1 << (bits - 1)
    if not mirror:
        codes = torch.where((steps < 0).unsqueeze(-1), -codes, codes)
        steps = steps.abs()
    weight, scales, zeros = _export_grid(codes, steps, midpoint)
    linear = torch.nn.Linear(n, n, bias=False)
    linear.weight.copy_(weight)
    packed = TorchLinear(
        bits=bits, group_size=128, desc_act=False, sym=not mirror, in_features=n, out_features=n,
        bias=False, register_buffers=False, format=FORMAT.GPTQ_V2, name="proj", compile=False,
    )
    packed.pack_block(linear, scales, zeros, torch.arange(n, dtype=torch.int32) // 128, workers=1)
    packed.to(device)
    packed.post_init()
    return packed.eval()


@torch.inference_mode()
def measure(bits, args):
    device = torch.device(args.device)
    n = args.width
    midpoint = 1 << (bits - 1)
    codes = torch.randint(-midpoint, midpoint, (n, n // 128, 128), dtype=torch.int8)
    steps = torch.empty(n, n // 128).uniform_(0.001, 0.01).half().float()
    steps[::2, ::2].neg_()
    # Keep the grids exactly equivalent to isolate inference timing.
    codes.masked_fill_((steps < 0).unsqueeze(-1) & (codes == -midpoint), 1 - midpoint)
    pair = [_layer(codes, steps, bits, mirror, device) for mirror in (False, True)]
    expected = (codes * steps.unsqueeze(-1)).flatten(1).to(device)
    for layer in pair:
        assert torch.equal(layer.dequantize_weight(dtype=torch.float32).T, expected)
    for tokens in (1, 128):
        x = torch.randn(tokens, n, device=device, dtype=torch.float16)
        assert torch.equal(pair[0](x), pair[1](x))
        times = [[], []]
        for trial in range(args.repeats + 10):
            for i in (trial % 2, 1 - trial % 2):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter_ns()
                pair[i](x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if trial >= 10:
                    times[i].append((time.perf_counter_ns() - start) / 1e6)
        a, b = map(statistics.median, times)
        print(f"TorchLinear W{bits} M={tokens}, symmetric {a:.4f} ms, mirrored {b:.4f} ms, delta {b/a-1:+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.width < 128 or args.width % 128 or args.repeats < 1:
        parser.error("Use width divisible by 128 and positive repeats.")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for b in (3, 4):
        measure(b, args)
