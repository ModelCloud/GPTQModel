# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare static LoRA fusion with independent calls on the same packed model."""

import argparse
import json
import statistics
import time

import torch

from gptqmodel.adapter.adapter import Lora
from tests.module_tree.test_llama_fusion import _wrapper


@torch.inference_mode()
def benchmark(device, iterations):
    model, _ = _wrapper(device=device)
    layer = model.model.model.layers[0]
    for module in (layer.self_attn.q, layer.self_attn.k, layer.self_attn.v, layer.mlp.gate, layer.mlp.up):
        module.adapter = Lora(
            rank=8,
            lora_A=torch.randn(module.in_features, 8, device=device, dtype=torch.float16) / 8,
            lora_B=torch.randn(8, module.out_features, device=device, dtype=torch.float16) / 8,
        )
    groups = [g for g in model.fuse().groups if g.parent in (layer.self_attn, layer.mlp)]
    if len(groups) != 2:
        raise RuntimeError("Expected eligible QKV and gate/up groups")
    for group in groups:
        for rows in (1, 512):
            measure(group, rows, device, iterations)


def measure(group, rows, device, iterations):
    x = torch.randn(rows, 64, device=device, dtype=torch.float16)

    def direct():
        return tuple(module(x) for module in group.modules)

    def fused():
        outputs = group.execute(x)
        if outputs is None:
            raise RuntimeError("Fusion fell back during measurement")
        return outputs

    def synchronize():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    reference = direct()
    result = fused()
    torch.testing.assert_close(result, reference)
    error = max(float((a.float() - b.float()).abs().max()) for a, b in zip(result, reference, strict=True))
    del result, reference
    times = {"direct": [], "fused": []}
    peaks = {}
    for name in ("direct", "fused", "fused", "direct") * 4:
        run = direct if name == "direct" else fused
        for _ in range(5):
            run()
        synchronize()
        if x.is_cuda:
            torch.cuda.reset_peak_memory_stats(x.device)
            initial = torch.cuda.memory_allocated(x.device)
        start = time.perf_counter()
        for _ in range(iterations):
            run()
        synchronize()
        times[name].append((time.perf_counter() - start) * 1e6 / iterations)
        if x.is_cuda:
            peak = torch.cuda.max_memory_allocated(x.device) - initial
            peaks[name] = max(peaks.get(name, 0), peak)
    print(json.dumps({
        "device": str(x.device), "widths": group.widths, "rows": rows, "max_abs_error": error,
        "median_us": {k: statistics.median(v) for k, v in times.items()}, "peak_extra_bytes": peaks,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    torch.set_num_threads(1)
    benchmark(torch.device(args.device), args.iterations)
