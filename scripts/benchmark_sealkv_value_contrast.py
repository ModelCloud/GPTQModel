# SPDX-License-Identifier: Apache-2.0
"""Measure MLX cache build and incremental attention with 35B Qwen KV geometry."""

import argparse
import csv
import sys
from time import perf_counter_ns

import mlx.core as mx

from gptqmodel.utils.sealkv import KVBitsConfig, SealKVConfig
from gptqmodel.utils.sealkv_mlx_cache import SealKVMlxCache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(*args.contexts, args.steps, args.repeats) < 1:
        parser.error("contexts, steps and repeats must be positive")
    writer = csv.writer(sys.stdout)
    writer.writerow(("context", "rep", "encoder", "prefill_cache_ms", "decode_steps", "decode_ms"))
    mx.random.seed(36)
    configs = (
        ("stock", SealKVConfig(bits=KVBitsConfig(2, 2))),
        ("shared", SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2")),
        ("value_contrast", SealKVConfig.value_contrast_rate2()),
        ("per_token", SealKVConfig.value_contrast_rate2(value_scales="per-token")),
        ("four_token", SealKVConfig.value_contrast_rate2(value_scales="four-token")),
    )
    for context in args.contexts:
        def states(heads, tokens):
            return mx.random.normal((1, heads, tokens, 256), dtype=mx.bfloat16)
        k, v = states(2, context), states(2, context)
        tokens = [(states(16, 1), states(2, 1), states(2, 1)) for _ in range(args.steps)]
        mx.eval(k, v, tokens)
        for rep in range(-1, args.repeats):
            offset = rep % len(configs)
            order = configs[offset:] + configs[:offset]
            for label, config in order:
                cache = SealKVMlxCache(config, 256, mx.bfloat16)
                mx.eval(cache.signs, cache.book)
                start = perf_counter_ns()
                cache.update_and_fetch(k, v)
                mx.eval(*cache.state)
                built = perf_counter_ns()
                for q, new_k, new_v in tokens:
                    history_k, history_v = cache.update_and_fetch(new_k, new_v)
                    mx.eval(mx.fast.scaled_dot_product_attention(q, history_k, history_v, scale=1/16))
                end = perf_counter_ns()
                if rep >= 0:
                    writer.writerow((context, rep, label, (built-start)/1e6, args.steps, (end-built)/1e6))
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
