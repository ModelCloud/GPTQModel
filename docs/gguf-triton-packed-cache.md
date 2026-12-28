# GGUF Triton packed metadata cache

`GGUFTritonKernel` decodes compact scales, minima, and bit layouts from packed
GGUF `qweight` blocks once per device and format. The cache holds only compact
derived metadata: the per-sub-block scale/min values and, for Q1_0, the u32
sign words used by the SM80 specialization. The packed code bytes (`qs`, `ql`,
`qh`, and the Q1_0 sign bytes) are strided views of `qweight` itself, so they
add no resident memory. A full dequantized layer and a second copy of the
packed codes are never retained. The cache must be rebuilt whenever the source
`qweight` changes.

## Resident memory cost

Beyond `qweight`, the cache keeps the scale/min metadata only:

| Format | Packed bytes per block/row | Retained metadata per block/row | Extra VRAM |
| --- | ---: | ---: | ---: |
| Q1_0 | 130 | 2 (scale) | 0.015x |
| Q4_K | 144 | 32 (scale + min, FP16) | 0.22x |
| Q5_K | 176 | 32 (scale + min, FP16) | 0.18x |
| Q6_K | 210 | 32 (16 signed scales, FP16) | 0.15x |

The metadata widens to FP32 when the K-scale range guard flags a block, which
doubles those columns. The code bytes stay zero-copy regardless.

Before #4748 the cache also materialized a permuted contiguous copy of every
code array, so a model held roughly 2.1x its packed weight bytes. On an RTX
4090 with Llama-3.1-8B Q4_K_M that was 5.61 GiB after load and 9.68 GiB after
one token, with a 4.06 GiB cache against 3.66 GiB of packed weights. With the
views the same model retains the packed weights plus about 0.5 GiB of
scale/min metadata.

## Q1_0_g128 SM80 u32 build scratch

The SM80 `Q1_0_g128` specialization stores four `int32` sign words per block.
Building those words used to cast the whole `(blocks, 16, out_features)` sign
plane to `int32` and combine four byte lanes with shifts and ORs. For a
`6144 x 2048` layer that added a 6 MiB widened source and transient shifted
intermediates on top of the 1.69 MiB retained metadata.

`_pack_q1_0_g128_sign_words` now fills the final `int32` words through their
little-endian byte view, lane by lane. The only allocation is the returned
word tensor, whose bit layout is unchanged. On an RTX 4090 with PyTorch
2.15.0+cu132 and Triton 3.9.0, with `_cuda_device_capability` pinned to
`(8, 0)` to exercise the SM80 cache layout without launching a kernel, the
cache-build peak above the packed-weight baseline fell from 10.69 MiB to
1.69 MiB. The retained cache stayed 1.69 MiB (1.5 MiB sign words plus
0.19 MiB scales), and the forward kernels and dispatch are unchanged.
`tests/kernels/test_gguf_triton_q1_u32_cache_memory.py` pins the peak and the
bitwise word layout.

## K-quant metadata build scratch

The Q4_K, Q5_K, and Q6_K cache builders widen the packed sub-block fields to
FP16/FP32, multiply them by the block scale, and transpose the result into the
`(blocks, subblocks, out_features)` layout the fused kernels read. Decoding
the whole layer at once used to hold the widened source, a separate product
plane, the FP16 range-check operands, and the final transposed copy together.
On a `4096 x 11008` Q6_K layer that added 38.3 MiB of transient scratch above
5.38 MiB of retained metadata.

`_build_k_quant_scale_min` and `_build_q6_k_scale` now multiply in place in the
widened plane and use `amax`/`amin` against the FP16 range limit, so only the
final contiguous metadata remains. The retained metadata shapes, dtypes, and
bits are unchanged; the forward kernels and dispatch are untouched.

```mermaid
flowchart TD
    A["_build_triton_cache for Q4_K, Q5_K, Q6_K"] --> B{"qtype"}
    B -- "Q4_K / Q5_K" --> C["_build_k_quant_scale_min"]
    C --> C1["unpack scale/min bytes"]
    C1 --> C2["multiply in place in widened plane"]
    C2 --> C3["transpose into contiguous scale/min"]
    B -- "Q6_K" --> D["_build_q6_k_scale"]
    D --> D1["widen signed subscales to FP32"]
    D1 --> D2["multiply in place by FP16 block scales"]
    D2 --> D3{"amax/amin exceeds FP16/32 limit?"}
    D3 -- "yes or wide_dot" --> E["cast to FP32"]
    D3 -- "no" --> F["cast to FP16"]
    E --> G["transpose into contiguous scale"]
    F --> G
```

Before this change, both branches materialized a separate full product plane
and kept it alongside the widened source and the final transposed copy. The
old Q6_K range guard also materialized full-size `abs`, multiply and compare
temporaries.

Measured on an RTX 4090 (torch 2.15.0+cu132, Triton 3.9.0), per-layer cache
build, five repetitions:

| Layer shape | Format | Peak before | Peak after | Retained |
| --- | --- | ---: | ---: | ---: |
| 4096 x 4096 | Q4_K / Q5_K | 4.25 MiB | 3.12 MiB | 2.00 MiB |
| 4096 x 4096 | Q6_K | 16.25 MiB | 6.00 MiB | 2.00 MiB |
| 4096 x 11008 | Q4_K / Q5_K | 11.42 MiB | 8.40 MiB | 5.38 MiB |
| 4096 x 11008 | Q6_K | 43.67 MiB | 16.12 MiB | 5.38 MiB |

Cache-build medians stayed within timing noise (for example Q6_K
`4096 x 11008` measured 1.29 ms before and 0.93 ms after; steady-state forward
times were unchanged). `tests/kernels/test_gguf_triton_kquant_cache_memory.py`
pins the peak ratio against retained metadata, the Q6_K FP32 range fallback,
and bitwise equality with an independent NumPy decode.

## Cache flow

```mermaid
flowchart TD
    A["GGUFTritonKernel._forward_triton"] --> B["_get_triton_cache for device and qtype"]
    B --> C["tensor_cache_key of qweight"]
    C --> D{"Stored key matches?"}
    D -- "Yes" --> E["Reuse compact metadata"]
    D -- "No" --> F["_build_triton_cache decodes packed blocks"]
    F --> G["Publish the entry (one cold build per module)"]
    E --> H["Launch GGUF Triton kernel"]
    G --> H
    I["In-place qweight write"] --> J{"Inference tensor?"}
    J -- "No" --> K["PyTorch version increments"]
    K --> C
    J -- "Yes" --> L{"Caller cleared cache?"}
    L -- "Yes" --> F
    L -- "No" --> X["Stale metadata until clear_weight_cache"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X failure
```

`tensor_cache_key` includes tensor identity, version, storage pointer, device,
dtype, shape, and inference status. Normal in-place writes increment the
version; buffer replacement changes the identity. The base quantized-linear
class clears derived caches on checkpoint load and device/dtype moves. Packing
and `GGUFTritonKernel.clear_weight_cache` also clear this cache. Inference
tensors have no version counter, so callers that mutate them inside
`torch.inference_mode()` must call `clear_weight_cache()` afterward.

| Mechanism | Before | After |
| --- | --- | --- |
| Cache hit | `gguf_triton.py:1832-1839` compared only `qweight.data_ptr()`; an in-place write kept the same pointer and reused old metadata | `_get_triton_cache` compares `tensor_cache_key(qweight)` and rebuilds when a versioned weight changes |
| Cache entry | `gguf_triton.py:1745-1829` stored the source pointer in each format-specific metadata dictionary | `_get_triton_cache` stamps one key on every rebuilt entry, independent of format |
| Inference tensor write | Pointer did not change, so stale metadata remained | The documented explicit `clear_weight_cache()` contract invalidates metadata |

The old line references are from the implementation before this cache
correction. Tests replace packed Q1_0, Q1_0_g128, Q4_K, Q5_K, and Q6_K
weights in place, then compare the fused GPU result with an independent NumPy
GGUF decoder and FP64 Torch dot product. They also cover buffer replacement,
checkpoint load, device move, repeated cache hits, and the explicit-clear
contract for inference tensors.

`tests/kernels/test_gguf_triton_packed_weight_memory_4748.py` measures the real
device bytes retained after one forward. For Q4_K, Q5_K, and Q6_K it requires
the retained bytes to stay below 0.6x the packed weight bytes, and it checks
the strided-code forward against an independent FP64 dequantized oracle at
M=1 and M=16.

On an NVIDIA GB10 (SM 12.1), PyTorch 2.15.0+cu132, and Triton 3.9.0,
Q4_K with K=N=1024 retained 655,360 bytes (0.625 MiB) of compact metadata
after cache construction. Cold construction peaked 0.703 MiB above the
packed-weight baseline; the additional expanded-weight cache remained 0
bytes. With resident FP16 inputs, five warmups, and the median of seven sets
of 30 CUDA-event timed forwards, the old pointer-only cache-hit logic and
the new tensor-key logic measured:

| Rows | Pointer-only hit | Tensor-key hit | Hot peak allocator delta |
| --- | ---: | ---: | ---: |
| 1 | 0.0817 ms | 0.0846 ms | 0.002 MiB |
| 16 | 0.0817 ms | 0.0847 ms | 0.031 MiB |

The benchmark used the same fused Q4_K kernel for both paths and changed
only the cache-hit check. No weight was updated during timing.

This cache contract was corrected in
[PR #3664](https://github.com/ModelCloud/GPTQModel/pull/3664).

## Concurrency contract

One module serves many threads, each on its own CUDA stream, so the cache is
shared mutable state. Three rules keep it safe; they are enforced by
`GGUFTritonKernel._get_triton_cache`,
`_publish_triton_cache_ready`/`_wait_for_triton_cache_ready`, and
`clear_weight_cache`.

1. **Publish, then hand over.** `_build_triton_cache` only *enqueues* the
   re-layout kernels, so the builder records its stream and an event
   (`_publish_triton_cache_ready`) before the entry becomes visible. A consumer
   on another stream waits on that event and `record_stream`s the entry's
   tensors, which is what orders the fused matmul after the decode and keeps
   the allocator from recycling the metadata while the kernel runs (#4797).
2. **Retire once, then never touch a stream API.** The first consumer that
   observes the event complete pops the handshake (`_retire_triton_cache_ready`).
   From then on a lookup is a dict read plus a key compare: no stream query, no
   `record_stream` (#4956). That is only sound because of rule 3.
3. **A published entry is never dropped by a peer cold build.** The entry owns
   the `scale`/`min` tensors that every consumer stream reads. The cold build is
   serialized per module (`_triton_cache_build_lock`, a weak map keyed by the
   module so it is not module state), so an N-thread cold burst builds once and
   every thread launches against the entry the module publishes. Without it each
   thread built and stored its own cache, the last store dropped the entry a peer
   had already picked up through the retired path, and the allocator handed those
   blocks to the building stream under a pending kernel: the first concurrent
   forward returned NaN or garbage while warm forwards stayed correct (#5008).

The forward path never iterates or mutates the cache dict; the publish step
snapshots the tensors into an immutable tuple, and retirement is a pair of
single-key pops (#4962). `clear_weight_cache` also takes the build lock, so a
concurrent build cannot re-publish an entry into a dict that was just cleared.
Replacing an entry is reserved for a genuine invalidation — an in-place weight
write, a checkpoint load, or a device/dtype move — none of which may run
concurrently with a forward on that module.

`tests/kernels/test_gguf_triton_cold_cache_contention_5008.py` pins rule 3
deterministically (the first builder is parked, so the second thread provably
reaches the cold path) and end to end (a cold burst must match a serially
warmed twin). `test_gguf_triton_ready_event_retirement_4956.py` and
`test_gguf_triton_concurrent_ready_4962.py` pin rules 1 and 2.

## Q4_K and Q5_K scale range

The packed `d` and `dmin` values are FP16, but their products with 6-bit
subscales can exceed FP16 range. A later subtraction can still leave a finite
weight. Some completed weights also exceed FP16 even though a small activation
gives a finite output. `_build_triton_cache` now uses the shared
`_k_scale_overflows` guard to keep the compact metadata arrays in FP32 for
such blocks. The fused Q4_K and Q5_K kernels reconstruct the weight in that
dtype and use an IEEE FP32 dot. Ordinary packed weights keep FP16 metadata
and the existing FP16 dot path.

```mermaid
flowchart TD
    A["_get_triton_cache detects a changed packed weight"] --> B["_build_triton_cache for Q4_K or Q5_K"]
    B --> C["_k_scale_overflows checks packed d and dmin"]
    C --> D{"FP16 intermediate can exceed range?"}
    D -- "Yes" --> E["Build FP32 scale and minimum metadata"]
    D -- "No" --> F["Build FP16 scale and minimum metadata"]
    E --> G["Fused kernel reconstructs weight and dots in FP32"]
    F --> H["Fused kernel reconstructs weight and dots in FP16"]
    G --> J["Accumulate output in FP32"]
    H --> J
    K["In-place packed weight update"] --> A
    B -. "Old FP16-only path" .-> X["Infinite cached minimum and wrong output"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| K scale metadata | `gguf_triton.py:1796-1826` multiplied `d` and `dmin` by subscales in FP16, so Q5_K could cache an infinite minimum | `_build_triton_cache` keeps the compact scale/minimum arrays in FP32 when `_k_scale_overflows` flags the packed weight |
| Weight reconstruction | `gguf_triton.py:702,801` used FP16 scale/minimum values before the Q4_K/Q5_K dot product | The fused kernels reconstruct and dot in FP32 for flagged blocks, so even a completed weight above FP16 range can contribute to a finite output |

The old line references describe the code before this range correction. On
the NVIDIA GB10, a crafted Q5_K block with `d=74`, 6-bit scale and minimum
`63`, and an encoded maximum code returned `-inf` before the correction even
though an independent NumPy GGUF decoder and FP64 Torch dot product gave a
finite `58.5625`. The corrected Q4_K and Q5_K results both gave `58.5625`.
The GPU regression covers FP16/BF16 inputs, one and eight rows, bias,
repeatability, completed weights above FP16 range, direct wrapper calls,
and packed-weight replacement. For the 64×256 case, the wide
scale and minimum arrays add 2,048 bytes to the compact cache; no expanded
weight is retained.

With normal packed weights at K=N=1024, resident FP16 inputs, five warmups,
and the median of seven sets of 20 CUDA-event timed calls, the hot path was:

| Format, rows | Before | After | Peak allocator delta | Retained compact cache |
| --- | ---: | ---: | ---: | ---: |
| Q4_K, 1 | 0.0872 ms | 0.0868 ms | 0.002 MiB | 655,360 bytes |
| Q4_K, 16 | 0.0866 ms | 0.0868 ms | 0.031 MiB | 655,360 bytes |
| Q5_K, 1 | 0.0913 ms | 0.0914 ms | 0.002 MiB | 786,432 bytes |
| Q5_K, 16 | 0.0920 ms | 0.0915 ms | 0.031 MiB | 786,432 bytes |

The FP32 arrays are selected only for packed blocks whose intermediate range
requires them. These measurements cover the ordinary FP16 metadata path.
This Q4_K/Q5_K range correction was introduced by
[PR #3668](https://github.com/ModelCloud/GPTQModel/pull/3668).

## Q6_K signed scale range

Q6_K stores a signed 8-bit subscale for each 16-element group and a block
scale `d` in FP16. Its decoded code is in `[-32, 31]`. A packed block with
`d=1000` and subscale `127` has a finite effective scale of `127000`, beyond
FP16 range. The previous cache rounded that scale to infinity, so even a zero
code produced `0 × inf = NaN`. Nonzero codes can have weights beyond FP16
while a small FP16 activation still gives a finite output.

The same wide-weight case also affected `GGUFTorchLinear`: its dense and
chunked CUDA paths returned infinity for a finite dot product. They now use
the cached Q6_K bound and FP32 arithmetic only when needed, as shown in the
[K-scale overflow cache flow](gguf-k-scale-overflow-cache.md#finite-output-cuda-fallback-for-k-quants).

`_build_triton_cache` computes Q6_K effective scales in FP32. It keeps the
compact scale array in FP32 when the largest possible signed-code product for
any group exceeds FP16 range; otherwise it converts the array to FP16. The
fused Q6_K kernel reconstructs and dots in IEEE FP32 only for the wide array.

```mermaid
flowchart TD
    A["Packed Q6_K qweight"] --> B["_build_triton_cache computes d times signed subscale in FP32"]
    B --> C{"Any absolute effective scale times 32 exceeds FP16 range?"}
    C -- "Yes" --> D["Keep compact FP32 scale array"]
    C -- "No" --> E["Store compact FP16 scale array"]
    D --> F["_gguf_q6_k_fused_matmul_kernel_impl uses IEEE FP32 dot"]
    E --> G["_gguf_q6_k_fused_matmul_kernel_impl uses FP16 dot"]
    F --> H["Accumulate output in FP32"]
    G --> H
    I["Changed qweight"] --> J["_get_triton_cache rebuilds scale array"]
    J --> B
    B -. "Old FP16 multiplication" .-> X["Infinite scale and NaN for zero code"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Q6_K cache build | `gguf_triton.py:1835-1837` multiplied FP16 `d` by signed subscales and could cache infinity | `_build_triton_cache` multiplies in FP32, then selects FP16 or FP32 for the compact scale array |
| Q6_K fused dot | `gguf_triton.py:906-907` reconstructed the weight and dotted in FP16 | `_gguf_q6_k_fused_matmul_kernel_impl` reconstructs and dots in FP32 for wide scales |

On an NVIDIA GB10, the independent NumPy GGUF decoder and FP64 Torch dot
product give zero for code `0` and `496.09375` for code `1` with the block
above and FP16 input `2**-16`; the latter rounds to `496` in FP16. The
previous fused path returned NaN for code `0`.
GPU tests cover codes `0`, `1`, `-32`, and `31`; positive and negative
subscales; FP16 and BF16; one and eight rows; bias; direct wrappers; ordinary
metadata; and packed-weight replacement. The 64×256 wide scale array adds
2,048 bytes to the compact cache and retains no expanded weights. For
K=N=1024, the wide cache uses 1,048,576 bytes versus 917,504 bytes for the
ordinary FP16 path. Resident-input M=1/M=16 hot forwards measured
0.0884/0.0881 ms for the wide path; ordinary old/new measurements stayed
within timing noise (M=1 0.0877/0.0872 ms, M=16 0.0875/0.0867 ms). The
benchmark used five warmups and median CUDA-event timing of seven groups of
20 forwards; peak allocator deltas were unchanged.

This Q6_K range correction was introduced in
[PR #3670](https://github.com/ModelCloud/GPTQModel/pull/3670).
