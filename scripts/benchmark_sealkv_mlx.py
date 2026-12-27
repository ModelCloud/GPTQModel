# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Paired SealKV codec timings on the MLX GPU backend."""

import argparse
import csv
import random
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx

from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel.utils.sealkv_mlx_cache import SealKVMlxCache


BATCH, HEADS, QUERY_HEADS, WIDTH = 1, 8, 32, 128
DTYPE = mx.bfloat16


def dense_pair(tokens):
    shape = (BATCH, HEADS, tokens, WIDTH)
    return {name: mx.random.normal(shape, dtype=DTYPE) for name in ("k", "v")}


def timings(rows, operation, length, key_bits, caches, fn, repeats, before=lambda cache: None, *, warmups=3):
    rng = random.Random(231)
    for _ in range(warmups):
        for cache in caches:
            before(cache)
            mx.eval(*fn(cache))
    for rep in range(repeats):
        order = caches if rng.random() >= 0.5 else caches[::-1]
        for cache in order:
            before(cache)
            start = perf_counter_ns()
            mx.eval(*fn(cache))
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            rows.writerow((operation, length, key_bits, 2, cache.config.codebook, rep, f"{elapsed_ms:.6f}"))


def benchmark(args, rows):
    mx.set_default_device(mx.gpu)
    mx.random.seed(21)
    rows.writerow(("operation", "tokens", "key_bits", "value_bits", "codebook", "pair", "ms"))
    query = mx.random.normal((BATCH, QUERY_HEADS, 1, WIDTH), dtype=DTYPE)
    sink, tail, token = dense_pair(128), dense_pair(255), dense_pair(1)
    mx.eval(query, *sink.values(), *tail.values(), *token.values())

    for key_bits in (2, 3):
        caches = [
            SealKVMlxCache(SealKVConfig(bits=KVBitsConfig(key_bits, 2), codebook=name), WIDTH, dtype=DTYPE)
            for name in ("cptc", f"cptc-rate{key_bits}")
        ]
        for cache in caches:
            mx.eval(cache.book, cache.signs)
        for count, repeats, mode in (
            (16, args.seal_repeats, "encode_seal"),
            (64, args.prefill_repeats, "encode_batch"),
        ):
            block = {
                name: value.reshape(BATCH, HEADS, count // 16, 16, WIDTH)
                for name, value in dense_pair(count).items()
            }
            mx.eval(*block.values())

            def encode(cache):
                return tuple(cache._seal(block).values())

            timings(rows, mode, count, key_bits, caches, encode, repeats)

        for length in (32768, 65536, 131072):
            packed_shape = (BATCH, HEADS, (length - 384) // 16)
            record = {}
            for name, bits in (("k", key_bits), ("v", 2)):
                record[name + "_codes"] = mx.random.randint(
                    0, 256, (*packed_shape, 16, WIDTH * bits // 8), dtype=mx.uint8,
                )
                record[name + "_mean"] = mx.zeros((*packed_shape, 1, WIDTH // 2), dtype=mx.uint8) + 136
                record[name + "_scale"] = mx.full((*packed_shape, 16, 1), 0.5, dtype=DTYPE)
                record[name + "_step"] = mx.full((*packed_shape, 1, 1), 0.125, dtype=DTYPE)
            mx.eval(*record.values())
            span_blocks = args.packed_span_blocks or packed_shape[-1]
            packed = [
                {
                    field: mx.contiguous(array[:, :, start:start + span_blocks])
                    for field, array in record.items()
                }
                for start in range(0, packed_shape[-1], span_blocks)
            ]
            mx.eval(*(array for span in packed for array in span.values()))

            def restore(cache):
                cache.offset = length - 1
                cache._chunks = [sink, *packed, tail]

            def decode(cache):
                keys, values = cache.update_and_fetch(token["k"], token["v"])
                return (mx.fast.scaled_dot_product_attention(query, keys, values, scale=WIDTH**-0.5),)

            timings(rows, "decode_step", length, key_bits, caches, decode, args.decode_repeats, restore)
            if args.packed_attention:
                def decode_packed(cache):
                    return (cache.attend_packed(query, token["k"], token["v"], WIDTH**-0.5),)

                timings(rows, "decode_packed", length, key_bits, caches, decode_packed, args.decode_repeats, restore)

        if args.long_prefill_repeats:
            for length in (32768, 65536, 131072):
                prefill = dense_pair(length)
                mx.eval(*prefill.values())

                def reset(cache):
                    cache.offset = 0
                    cache._chunks = []

                def encode_prefill(cache):
                    cache.update_and_fetch(prefill["k"], prefill["v"])
                    return cache.state

                timings(
                    rows, "encode_prefill", length, key_bits, caches, encode_prefill,
                    args.long_prefill_repeats, reset, warmups=1,
                )
                for cache in caches:
                    reset(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="CSV output path")
    parser.add_argument("--decode-repeats", type=int, default=21)
    parser.add_argument("--seal-repeats", type=int, default=21)
    parser.add_argument("--prefill-repeats", type=int, default=7)
    parser.add_argument("--long-prefill-repeats", type=int, default=0, help="also time 32K, 64K and 128K cache builds")
    parser.add_argument("--packed-span-blocks", type=int, default=0, help="split the packed history to model chunked prefill")
    parser.add_argument("--packed-attention", action="store_true", help="also time direct packed Metal decode")
    args = parser.parse_args()
    if min(args.decode_repeats, args.seal_repeats, args.prefill_repeats) < 1:
        parser.error("repeat counts must be positive")
    if args.long_prefill_repeats < 0 or args.packed_span_blocks < 0:
        parser.error("long prefill repeat count and packed span size must be nonnegative")
    with args.output.open("w", newline="") as output:
        benchmark(args, csv.writer(output))


if __name__ == "__main__":
    main()
