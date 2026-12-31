<!--
SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0
-->

# AllSpark checkpoint layout and derived kernel cache

AllSpark W8A16 stores two different weight layouts at once: the checkpoint
layout that the writer serializes, and the kernel layout the GEMM consumes.
They share no shape, so the module has to declare exactly one of them as the
checkpoint owner and treat the other as disposable derived state.

## Layouts

| Layout | Tensors | Registered | Serialized |
| --- | --- | --- | --- |
| GPTQ 8-bit checkpoint | `qweight` `(K/4, N)` int32, `scales` `(K/g, N)` (`(1, N)` for per-channel) | persistent parameter | yes |
| AWQ 8-bit checkpoint | `qweight` `(K, N/4)`, `qzeros` `(K/g, N/4)` int32, `scales` `(K/g, N)` (`(1, N)` for per-channel) | persistent parameter | yes |
| CUDA N32K16 kernel cache | `qweight_packed` `(N32, K)` uint8, `scales_packed` `(g, N32)` (`(N32,)` for per-channel) | non-persistent buffer | no |
| ROCm WMMA cache | `qweight_packed` `(N128, K)` uint8, `scales_packed`/`zeros_packed` `(g, N128)` (`(N128,)` for per-channel) | non-persistent buffer | no |

Both extension layouts are *derived*: they are reproducible from the checkpoint
tensors, and the shape differs between the CUDA and RDNA4 kernels.

## Grouped metadata

For grouped checkpoints (`group_size` 32, 64, or 128) the checkpoint format
stays `gptq` / `gemm`; only the existing group axis in `scales` and `qzeros`
is populated. The derived kernel metadata is group-major on both backends:
CUDA `scales_packed` / `zeros_packed` have shape `(groups, N32)` and ROCm
`scales_packed` / `zeros_packed` have shape `(groups, N128)`. The per-channel
(`group_size=-1` or `K`) alias keeps the original one-dimensional shape. The
`group_size=-1` checkpoint bytes and the HIP source layout are unchanged.

Above the cuBLAS M threshold, grouped weights use the same N32K16 restore
kernel as per-channel weights (the grouped floor is M >= 2048 on the default
policy).  A 64-K restore block spans at most two groups, so it caches their
32-column scale/zero slots in shared memory and applies the affine grid after
the smem transpose; this avoids a second dense-RHS pass.  Biased calls remain
on the fused MMA epilogue.

## CUDA W8A16 dispatch and scratch contract

| Field | Contract |
| --- | --- |
| Operation | W8A16 `A @ dequant(code, scale, zero)` with FP32 accumulation, optional bias added before the single narrowing cast, and a bounded dequantized-RHS cuBLAS fallback for unbiased large batches |
| Regimes | M 1..16 decode, M 512..16385 prefill; K multiple of 16, N multiple of 16 (padded to 32 in the N32K16 layout); group size -1/K or 32/64/128 dividing K; FP16 and BF16 |
| Dispatch domain | Explicit `BACKEND.ALLSPARK`, GPTQ/AWQ 8-bit, `desc_act=False`, symmetric; NVIDIA compute capability 80..120. `M > cublas_m_threshold` (default 1024, Ada 16384 when threshold is default) and `bias=None` route to cuBLAS; grouped cuBLAS additionally requires M >= 2048. All other calls use fused split-K MMA. AUTO format rank is 0, so selection is explicit. |
| Layouts | Packed `qweight` is N32K16 uint8 `(N32, K)`; scales/zeros are group-major `(groups, N32)` or 1-D per-channel; checkpoint tensors remain the persistent source. |
| Numerics | FP32 accumulation and one cast to the activation dtype. The cuBLAS fallback dequantizes output-column tiles into the activation dtype before the GEMM; each output column is computed by one GEMM, so tiling changes only the scratch layout. For BF16, `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` is set for the tiled calls and the prior math mode restored afterwards. FP16 range repair runs after all cuBLAS tiles. Independent FP64 oracle gate is 2e-3 relative/absolute plus one output-dtype ULP. |
| Determinism | Fixed column-tile order and fixed split-K reduction order; repeated calls and tiled versus full-RHS paths are deterministic within the stated tolerance. |
| Arch coverage | Compiled for SM80..SM120; measured in this change on SM89 (RTX 4090) and SM120 (RTX 5090). SM80/90 are compiled but not run here. |
| Resources | Split-K `C_tmp` exists only when `grid_z > 1` and is zero bytes when the tile grid covers at least five SM waves. The cuBLAS dequantized RHS is capped by `max_scratch_bytes` (default 32 MiB); 4096 x 11008 FP16 uses 28.75 MiB. No persistent dense/dequantized cache; one per-call `torch::empty` workspace. |
| Runtime contract | Same current CUDA stream, graph-capture safe, no host synchronization in the tile loop; selectable with the optional `max_scratch_bytes` argument (`1 << 40` restores the full-RHS path). |
| Selectability | Explicit backend or the public `allspark_gemm(..., max_scratch_bytes=...)` argument; no environment switches. |

The lifecycle diagrams, before/after table, and measured memory/latency are in
[AllSpark CUDA scratch](kernel-scratch-lifecycle.md#allspark-cuda-scratch).
The regression is `tests/test_allspark_scratch_memory.py`; the benchmark is
`scripts/bench_allspark_native_scratch.py`.

## ROCm W8A16 dispatch and scratch contract

| Field | Contract |
| --- | --- |
| Operation | W8A16 `A @ dequant(code, scale, zero)` with FP32 accumulation, optional bias added inside the FP32 epilogue, and a bounded dequantized-RHS rocBLAS fallback for large prefill |
| Regimes | Native fused WMMA for `M <= 256` or `N <= 8192`, and for any bias whose dtype differs from the activation dtype; otherwise dense prefill fallback at `M > 256` and `N > 8192` |
| Dispatch domain | Explicit `BACKEND.ALLSPARK`, GPTQ/AWQ 8-bit, RDNA4 `gfx1200`/`gfx1201` only; FP16/BF16 activations, K multiple of 16, N positive multiple of 16; group size -1/K or 32/64/128 dividing K |
| Layouts | Packed `qweight_packed` is N128K16 uint8 `(N128, K)`; scales/zeros are group-major `(groups, N128)` or 1-D per-channel; checkpoint tensors remain the persistent source |
| Numerics | FP32 accumulation and one cast to the activation dtype. Activation-dtype bias uses `torch.addmm` in the FP32 epilogue; a wider FP32 bias routes to the native fused epilogue so it is never narrowed or expanded to FP32 weights. The fallback dequantizes bounded output-column tiles into the activation dtype; each output column is computed once, so tiling changes only scratch layout. Independent FP64 oracle gate is 2e-3 relative/absolute plus one output-dtype ULP. |
| Determinism | Fixed column-tile order from a cached minimum-count integer plan; repeated calls and tiled versus full-RHS paths are deterministic within the stated tolerance. |
| Arch coverage | Compiled for `gfx1200`/`gfx1201`; measured in this change on `gfx1201` (AMD Radeon AI PRO R9700). `gfx1200` is compiled but not run here; CUDA AllSpark is a separate contract above. |
| Resources | Fallback dequantized RHS is capped by `max_scratch_bytes` (default 48 MiB); 4096 x 11008 FP16 uses a 43 MiB tile plus a fixed ~80 MiB ROCm BLAS workspace. Wide FP32 bias uses no dense weight copy. No persistent dense/dequantized cache; one per-call tile at a time. |
| Runtime contract | Same current stream, no host synchronization in the tile loop; selectable with the optional `max_scratch_bytes` argument (`1 << 40` restores the single full-RHS GEMM). |
| Selectability | Explicit backend or the public `allspark_hip_gemm(..., max_scratch_bytes=...)` argument; no environment switches. |

The lifecycle diagrams, before/after table, and measured memory/latency are in
[AllSpark HIP scratch](kernel-scratch-lifecycle.md#allspark-hip-scratch).
The regression is `tests/test_allspark_hip_scratch_memory.py`; the benchmark is
`scripts/bench_allspark_hip_native_scratch.py`.

## Current flow

```mermaid
flowchart TD
    A["load_state_dict(checkpoint)"] --> B["qweight / qzeros / scales registered"]
    B --> C["post_init -> _ensure_repacked"]
    C --> D["packed_ready: cache key matches sources?"]
    D -->|no| E["_repack: CUDA reads packed int32 words<br/>HIP builds (K, N) uint8 codes"]
    E --> F["allspark_repack_gptq_packed or allspark_repack_awq<br/>allspark_hip_repack"]
    F --> G["qweight_packed / scales_packed / zeros_packed<br/>persistent=False"]
    G --> H["_packed_key = source key"]
    D -->|yes| I["forward"]
    H --> I
    I --> J["allspark_gemm or allspark_hip_gemm"]
    J --> K["state_dict / get_state_dict_for_save<br/>export qweight / qzeros / scales"]
```

The checkpoint tensors are never dropped. `set` of the exported names is
`qweight`, `qzeros`, `scales` and `bias` both before and after the first
forward.

## CUDA GPTQ repack without a code plane

The GPTQ checkpoint stores four consecutive K codes per int32 word.  The
earlier CUDA repack copied those bytes into a full `(K, N)` uint8 `codes`
tensor before calling the native swizzle, so the repack peak included both the
code plane and the persistent N32K16 output.  `AllSparkLinear._repack` now
calls `allspark_repack_gptq_packed`, which launches
`rearrange_gptq_packed_weight_as_n32k16_order` and lets
`cutlass_rearrange_kn_weight_as_n32k16_order_ldg16_kernel<FType, true>` read
the packed int32 words directly.  The shared N32K16 reorder and store keep the
layout bit-identical; only the source loader differs.  The HIP WMMA repack
still takes an unpacked byte plane because its fragment order differs.

| Path | Before | After |
| --- | --- | --- |
| CUDA GPTQ repack source | full `(K, N)` uint8 `codes` copy plus native swizzle | native kernel reads `(K/4, N)` int32 words directly |
| CUDA GPTQ repack peak at 4096 x 11008 | 86.02 MiB | 43.02 MiB |
| CUDA repacked bytes / scales | unchanged | bit-identical (`allspark_repack` on the byte view) |
| HIP repack | `(K, N)` byte plane | unchanged |

## Cache invalidation

```mermaid
flowchart LR
    A["qweight / qzeros / scales"] --> B["tensor_cache_key"]
    B --> C["_packed_key"]
    D["load_state_dict"] --> E["BaseQuantLinear._clear_runtime_weight_cache"]
    F["device or dtype move"] --> E
    G["in-place scales.mul_()"] --> H["_version changes"]
    L["inference-mode source write"] --> E2["caller invokes clear_weight_cache"]
    E --> I["clear_weight_cache: _repacked = False"]
    E2 --> I
    H --> J["packed_ready is False"]
    I --> K["next forward repacks from checkpoint tensors"]
    J --> K
```

`forward` re-checks `packed_ready()` rather than trusting the `_repacked` flag
alone. Ordinary tensors expose a version counter, so in-place writes invalidate
the key. Inference-mode tensors do not expose a version counter: code that
mutates them inside `InferenceMode` must call `clear_weight_cache()` explicitly.

## Before / after

| Mechanism | Before | After |
| --- | --- | --- |
| Checkpoint tensors after `post_init` | `del self.qweight, self.scales`; GPTQ set them to `None` (`gptqmodel/nn_modules/qlinear/allspark.py` line 192 of `origin/main`) | kept registered; only the kernel cache is derived |
| AWQ checkpoint tensors | `del self.qweight, self.qzeros, self.scales` (`gptqmodel/nn_modules/qlinear/allspark_awq.py` line 233 of `origin/main`) | kept registered |
| `state_dict()` after a forward | `{bias}` only | `{qweight, qzeros, scales, bias}` |
| `get_state_dict_for_save()` after a forward | `{bias}` only | checkpoint layout |
| Strict reload of the original checkpoint | `size mismatch` / missing keys | succeeds and reproduces the baseline output |
| Kernel layout | unrecoverable, no source tensors | derived cache rebuilt on load/move/mutation |
| Fusion eligibility | `not module._repacked` gate in `shape_error` | `module.packed_ready()` plus a `prepare()` rebuild; only materialized CUDA/ROCm sources repack |

Reproduced on `origin/main` at `77ecd32d6`:

```
before state_dict: {'qweight': (64, 512), 'scales': (1, 512), 'bias': (512,)}
after  state_dict: {'bias': (512,)}
get_state_dict_for_save: {'bias': (512,)}
```

## Failure and ambiguity contract

```mermaid
stateDiagram-v2
    state "Checkpoint loaded" as Loaded
    state "Kernel cache fresh" as Fresh
    state "Kernel cache stale" as Stale
    state "Source not repackable" as Blocked

    Loaded --> Fresh: post_init / first forward
    Fresh --> Stale: load_state_dict
    Fresh --> Stale: device or dtype move
    Fresh --> Stale: versioned qweight/scales write
    Fresh --> Stale: explicit clear after inference-mode write
    Stale --> Fresh: _ensure_repacked
    Stale --> Blocked: operand device is not CUDA/ROCm
    Blocked --> Fresh: move operands to a supported device
```

| Situation | Result |
| --- | --- |
| Export after any number of forwards | checkpoint layout under checkpoint keys |
| `load_state_dict` of the module's own runtime dict | accepted; cache invalidated, repacked on next forward |
| `load_state_dict` of the original checkpoint | accepted; strict load has no missing/unexpected keys |
| In-place write to a versioned `scales`/`qweight` | detected by the cache key; repacked before the next launch |
| Inference-mode source write | caller must invoke `clear_weight_cache()`; repacked before the next launch |
| Fusion over sources whose cache was invalidated | `prepare()` repacks, then the group concatenates the native operands |
| Fusion over CPU/meta operands | declared ineligible; no repack inside a forward |

## See also

- [Kernel validation and cache lifecycle](kernel-validation-and-cache-lifecycle.md)
- [Fusion kernel inventory](fusion-kernel-inventory.md)
- Numerics follow the Torch-oracle contract for every changed path; the
  AllSpark oracles live in `tests/test_allspark_linear.py`,
  `tests/test_allspark_awq.py`, `tests/test_allspark_awq_cuda.py` and
  `tests/test_allspark_scratch_memory.py`.

## CUDA FP16 reconstructed coefficients

The CUDA W8A16 kernels reconstruct FP16 tensor-core operands. An extreme
checkpoint scale can make an intermediate coefficient infinite even when
its product with the input and the final output are finite. Both the packed
MMA path and the cuBLAS prefill path previously returned their narrowed
output directly.

```mermaid
flowchart TD
    A["allspark_w8a16_gemm"] --> B["Packed MMA"]
    A --> C["Unbiased cuBLAS prefill"]
    B --> D["Fused store or f16_gemm_splitk_reduce_kernel"]
    C --> E["repair_fp16_cublas_output on the same stream"]
    D --> F{"FP16 reduction nonfinite"}
    E --> F
    F -->|yes| G["recover_fp16_decoded_coefficient checks the scale and recomputes"]
    F -->|no| H["Store or keep the regular output"]
    G --> H
```

The native MMA epilogues can recompute an exceptional result before storing
it. The cuBLAS path follows its output with a check in the same stream. Both
use the original byte code and optional AWQ zero point, include any supplied
bias, and round the rebuilt result once. They allocate no expanded weights or
extra workspace for correction. CUDA graphs record the same operations.
