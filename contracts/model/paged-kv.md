<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Continuous decoder KV contract

New causal text decoders must consume the dispatcher-owned cache. Route through
ContinuousDispatch with the shared page and radix defaults. Pass the supplied
cache through every layer, with a stable layer index and the model's actual
positions, scaling and mask. Use the shared single-query attention path after
positional transforms for ordinary softmax attention. Custom attention may use
cache.update and its own math. Do not silently replace the cache, rebuild full
prompts or store request state on the model.

A dispatcher owns one immutable model and configuration. Publish only successful
steps. Indexed pages are immutable. Branches copy a dense partial prefix into a
private tail and replay the final prompt token for logits. Never borrow partial
recurrent state or a fragment of a sealed block whose mean includes future tokens.
Eviction releases index ownership only. Private inputs, replay and full-prefill
models keep their specialized semantics and must document any exception.

The shared kernel accepts a single query per request in [batch, heads, 1, width]
with matching floating K/V and integral query groups per KV head. It reads only
valid page spans in increasing position order, applies the matching mask span
and scale, and combines page outputs by log-sum-exp in FP32. Output dtype follows
the [forward contract](../kernel/forward-dtype.md). Multi-token prefill, custom
attention and unsupported layouts retain model-owned math. No graph capture or
multi-device guarantee. Packing changes KV storage only.

Exercise the actual public dispatcher with cold, warm, divergent and concurrent
requests. Compare against independent full-context logits or greedy tokens.
Assert reused token counts, immutable ownership under eviction and the zero-budget
control. For lossy storage compare warm to cold under the same quantization policy.
An unsupported model must fail explicitly or have a tested specialized dispatcher.

### Fused CUDA decode

One native CUDA block per query head consumes unmasked single-token FP16 or
BF16 queries on NVIDIA SM80+ with contiguous 16-token pages of width 64
or 128 and a dense final page. Earlier pages are uniformly dense or SealKV
K4V4 with shared rotation and codebook. Reuse a request's per-layer
pointer table only on the same stream with identical immutable slots and
layout. Clear tables on sealing. Bound the final page by its valid length. Accumulate softmax and
rotations in FP32 and return the query dtype. Compare against FP32 attention
on replayed rows with low-precision rounding tolerance. Other layouts,
masked queries and prefill retain their existing paths.

For 16-token CUDA K4V4 pages at these widths, each page shares one allocation
per device across its layers and slots. Store all heads' codes, then all packed means, BF16 steps
and BF16 token scales in that order. Replay must view the same bytes.
Pass two addresses per page and keep the allocation alive through decode.
When tuning register use, check local memory for spills and compare retained
allocator bytes separately from the logical payload in cache statistics.
