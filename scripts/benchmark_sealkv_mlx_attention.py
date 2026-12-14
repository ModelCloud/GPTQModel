# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare paired SealKV packed Metal attention implementations."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from gptqmodel.utils.sealkv import KVBitsConfig, SealKVConfig
from gptqmodel.utils.sealkv_mlx_attention import packed_attention
from gptqmodel.utils.sealkv_mlx_cache import SealKVMlxCache


def load_baseline(path):
    spec = spec_from_file_location("gptqmodel.utils.sealkv_mlx_attention_baseline", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load attention baseline from {path}")
    baseline = module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return baseline.packed_attention


def dense_pair(shape, dtype):
    return {name: mx.random.normal(shape, dtype=dtype) for name in ("k", "v")}


def measure(baseline, dtype, context, warmups, repeats):
    cache = SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3"), 128, dtype=dtype)
    packed_tokens = context - cache.sink_size - cache.window
    block = dense_pair((1, 1, 1, cache.block_size, 128), dtype)
    packed = {
        field: mx.repeat(value, packed_tokens // cache.block_size, axis=-3)
        for field, value in cache._seal(block).items()
    }
    sink = dense_pair((1, 1, cache.sink_size, 128), dtype)
    tail = dense_pair((1, 1, cache.window, 128), dtype)
    query = mx.random.normal((1, 4, 1, 128), dtype=dtype)
    mx.eval(query, cache.book, cache.signs, *sink.values(), *packed.values(), *tail.values())
    arguments = (query, [sink, packed, tail], cache.book, cache.signs, 3, 128**-0.5)

    reference = baseline(*arguments).astype(mx.float32)
    candidate = packed_attention(*arguments).astype(mx.float32)
    np.testing.assert_allclose(np.array(candidate), np.array(reference), atol=0.002, rtol=0.002)

    calls = (baseline, packed_attention)
    for _ in range(warmups):
        for attention in calls:
            mx.eval(attention(*arguments))

    times = ([], [])
    for index in range(repeats):
        for slot in (0, 1) if index % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            mx.eval(calls[slot](*arguments))
            times[slot].append((perf_counter_ns() - start) / 1e6)
    before, after = (median(samples) for samples in times)
    print(f"{dtype} {context} tokens: {before:.4f} ms -> {after:.4f} ms ({(after / before - 1):+.1%})")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="pre-fix gptqmodel/utils/sealkv_mlx_attention.py")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")

    baseline = load_baseline(args.baseline)
    mx.set_default_device(mx.gpu)
    mx.random.seed(9348)
    for dtype in (mx.float16, mx.bfloat16):
        for context in (32768, 65536):
            measure(baseline, dtype, context, args.warmups, args.repeats)


if __name__ == "__main__":
    main()
