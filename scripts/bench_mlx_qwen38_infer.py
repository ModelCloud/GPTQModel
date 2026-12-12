# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen3.8-27B-shaped GPTQ inference benchmark for Apple silicon.

The projection shapes, group size, bit width and activation dtype match a
native MLX 4-bit GPTQ Qwen3.8-27B decode, but the weights are random and only a
few layers are instantiated, so the benchmark runs in seconds on a laptop.
Every projection goes through :func:`mlx_splitk_dispatch.quantized_matmul`, so
the measured tokens/sec tracks the GPTQ inference dispatch directly.

Prefill is one forward over the prompt; decode is one token per step for each
sequence in the batch (batch > 1 is continuous batching). Both are reported as
tokens/second.

The machine is shared, so every number is a best-of-N minimum rather than a
mean: the minimum is the least contaminated by another process taking the GPU
mid-run. ``--greedy-check`` instead prints a fingerprint of the tokens greedy
decoding produces, so two checkouts can be diffed for output equality.

    python scripts/bench_mlx_qwen38_infer.py
    python scripts/bench_mlx_qwen38_infer.py --decode-batch 16 --steps 24
    python scripts/bench_mlx_qwen38_infer.py --greedy-check
"""

from __future__ import annotations

import argparse
from time import perf_counter

import mlx.core as mx

from gptqmodel.quantization.mlx_splitk_dispatch import quantized_matmul


HIDDEN = 5120
INTERMEDIATE = 17408
HEADS = 24
KV_HEADS = 4
HEAD_DIM = 256
Q_OUT = HEADS * HEAD_DIM * 2  # q + output gate
KV_OUT = KV_HEADS * HEAD_DIM
O_IN = HEADS * HEAD_DIM
GROUP_SIZE = 64
BITS = 4
VOCAB = 32768
SEED = 1234


def _silu(x):
    return x * mx.sigmoid(x)


def _linear(out_features, in_features):
    # Scale like a real init so activations stay O(1); the kernels and their
    # timing do not depend on the weight scale.
    weight = (
        mx.random.normal((out_features, in_features)) / in_features**0.5
    ).astype(mx.bfloat16)
    packed, scales, biases = mx.quantize(weight, group_size=GROUP_SIZE, bits=BITS)
    mx.eval(packed, scales, biases)
    return packed, scales, biases


class _Linear:
    def __init__(self, out_features, in_features):
        self.weight, self.scales, self.biases = _linear(out_features, in_features)

    def __call__(self, x):
        return quantized_matmul(
            x, self.weight, self.scales, self.biases,
            group_size=GROUP_SIZE, bits=BITS,
        )


class _Layer:
    def __init__(self):
        self.q = _Linear(Q_OUT, HIDDEN)
        self.k = _Linear(KV_OUT, HIDDEN)
        self.v = _Linear(KV_OUT, HIDDEN)
        self.o = _Linear(HIDDEN, O_IN)
        self.gate = _Linear(INTERMEDIATE, HIDDEN)
        self.up = _Linear(INTERMEDIATE, HIDDEN)
        self.down = _Linear(HIDDEN, INTERMEDIATE)
        self.attn_norm = mx.ones((HIDDEN,), dtype=mx.bfloat16)
        self.mlp_norm = mx.ones((HIDDEN,), dtype=mx.bfloat16)
        mx.eval(self.attn_norm, self.mlp_norm)

    def __call__(self, x, cache, offset):
        batch, seq, _ = x.shape
        h = mx.fast.rms_norm(x, self.attn_norm, 1e-6)
        qg = self.q(h).reshape(batch, seq, HEADS, 2 * HEAD_DIM)
        q, gate = mx.split(qg, 2, axis=-1)
        q = q.reshape(batch, seq, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = self.k(h).reshape(batch, seq, KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = self.v(h).reshape(batch, seq, KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, HEAD_DIM, traditional=False, base=10000.0, scale=1.0, offset=offset)
        k = mx.fast.rope(k, HEAD_DIM, traditional=False, base=10000.0, scale=1.0, offset=offset)
        if cache is not None:
            cache[0] = k if cache[0] is None else mx.concatenate([cache[0], k], axis=2)
            cache[1] = v if cache[1] is None else mx.concatenate([cache[1], v], axis=2)
            k, v = cache
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=HEAD_DIM ** -0.5,
            mask="causal" if seq > 1 else None,
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq, O_IN)
        out = out * mx.sigmoid(gate.reshape(batch, seq, HEADS, HEAD_DIM)).reshape(batch, seq, O_IN)
        x = x + self.o(out)
        h = mx.fast.rms_norm(x, self.mlp_norm, 1e-6)
        x = x + self.down(_silu(self.gate(h)) * self.up(h))
        return x


class _Model:
    def __init__(self, layers):
        self.layers = [_Layer() for _ in range(layers)]

    def __call__(self, x, caches=None, offset=0):
        for index, layer in enumerate(self.layers):
            cache = None if caches is None else caches[index]
            x = layer(x, cache, offset)
        return x


def _timed(fn, warmups, samples):
    """Return the fastest of ``samples`` runs, in seconds."""
    for _ in range(warmups):
        mx.eval(fn())
    best = float("inf")
    for _ in range(samples):
        started = perf_counter()
        mx.eval(fn())
        best = min(best, perf_counter() - started)
    return best


def _greedy_check(args):
    """Greedy-decode a fixed prompt and print the resulting token ids.

    ``--decode-batch`` sequences each decode independently, so the projection
    row count equals the batch and the batched-dispatch paths are exercised.
    """
    model = _Model(args.layers)
    head = _Linear(VOCAB, HIDDEN)
    final_norm = mx.ones((HIDDEN,), dtype=mx.bfloat16)
    mx.eval(final_norm)
    dtype = mx.bfloat16
    batch = args.decode_batch
    prompt_ids = mx.random.randint(0, VOCAB, (batch, 16))
    mx.eval(prompt_ids)
    table = (mx.random.normal((VOCAB, HIDDEN)) * 0.02).astype(dtype)
    mx.eval(table)
    caches = [[None, None] for _ in range(args.layers)]
    x = table[mx.reshape(prompt_ids, (-1,))].reshape(batch, -1, HIDDEN)
    mx.eval(x)
    offset = 0
    sequences = [[] for _ in range(batch)]
    for _ in range(args.steps):
        h = model(x, caches, offset)
        offset += h.shape[1]
        # A real decoder applies its final norm before the LM head; without it
        # the residual stream is O(1e5) and bf16 argmax is pure noise.
        logits = head(mx.fast.rms_norm(h[:, -1:, :], final_norm, 1e-6)).reshape(batch, -1)
        next_ids = mx.argmax(logits, axis=-1).reshape(batch, 1)
        mx.eval(next_ids)
        flat = [int(token) for token in next_ids.reshape(-1).tolist()]
        for row, token in enumerate(flat):
            sequences[row].append(token)
        x = table[next_ids].reshape(batch, 1, HIDDEN)
        mx.eval(x)
    for row, sequence in enumerate(sequences):
        print(f"greedy_tokens[{row}] " + " ".join(str(t) for t in sequence))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--prefill-tokens", type=int, default=256)
    parser.add_argument("--decode-batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--greedy-check", action="store_true")
    args = parser.parse_args()

    mx.random.seed(args.seed)
    if args.greedy_check:
        _greedy_check(args)
        return

    model = _Model(args.layers)
    dtype = mx.bfloat16

    # Prefill: one causal forward over the prompt.
    prompt = mx.random.normal((1, args.prefill_tokens, HIDDEN)).astype(dtype)
    mx.eval(prompt)
    prefill_s = _timed(
        lambda: model(prompt), args.warmups, args.samples,
    )
    prefill_ms = prefill_s * 1e3
    prefill_tps = args.prefill_tokens / prefill_s

    # Decode: one token per step per sequence, with a KV cache warmed by the
    # prompt so the step cost matches steady-state generation. Batch > 1 is
    # continuous batching. Each sample replays ``steps`` tokens so the per-step
    # cost is not swamped by launch noise.
    batch = args.decode_batch
    prompt_batch = mx.broadcast_to(prompt, (batch, args.prefill_tokens, HIDDEN))
    mx.eval(prompt_batch)
    tokens = [mx.random.normal((batch, 1, HIDDEN)).astype(dtype) for _ in range(args.steps)]
    mx.eval(tokens)

    def decode_run():
        """Time only the ``steps`` decode iterations, not the cache prefill."""
        caches = [[None, None] for _ in range(args.layers)]
        mx.eval(model(prompt_batch, caches, 0))
        started = perf_counter()
        for index in range(args.steps):
            mx.eval(model(tokens[index], caches, args.prefill_tokens + index))
        return perf_counter() - started

    for _ in range(args.warmups):
        decode_run()
    decode_s = min(decode_run() for _ in range(args.samples)) / args.steps
    decode_ms = decode_s * 1e3
    decode_tps = batch / decode_s

    print(f"layers={args.layers} bits={BITS} group={GROUP_SIZE} dtype=bf16")
    print(f"prefill: {args.prefill_tokens} tok in {prefill_ms:.3f} ms -> {prefill_tps:.2f} tok/s")
    print(f"decode:  batch={batch} {decode_ms:.3f} ms/step -> {decode_tps:.2f} tok/s")


if __name__ == "__main__":
    main()
