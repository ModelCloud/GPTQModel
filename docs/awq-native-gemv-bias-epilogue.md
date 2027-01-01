# Native AWQ GEMV bias epilogue

The native AWQ GEMV family (`GEMV`, `GEMV2`, `GEMV_FAST` prefill and
`GEMV_FAST` decode) accumulates in FP32.  A biased layer used to ask the
kernel for a complete FP32 output plane, add the stored bias on the host and
allocate a second activation-dtype plane for the cast.  The kernels now accept
an optional contiguous 1-D FP16/FP32 bias that joins the complete FP32
reduction before the single output rounding, so the forward materializes only
the visible output plane.

## Old and new flow

```mermaid
flowchart LR
    subgraph OLD["Before: FP32 output plane plus host bias and cast"]
        X0["x: M x K"] --> K0["native GEMV / GEMV_FAST / GEMMV2<br/>fp32_output=True"]
        K0 --> F0["FP32 output M x N"]
        B0["stored bias"] --> A0["host out.add_(bias)"]
        F0 --> A0
        A0 --> C0["out.to(activation dtype)"]
        C0 --> Y0["FP16/BF16 output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bias fused into the FP32 reduction"]
        X1["x: M x K"] --> G1{"FP16 activation and<br/>1-D FP16/FP32 bias?"}
        G1 -- "yes" --> K1["native GEMV / GEMV_FAST / GEMMV2<br/>adds bias to FP32 reduction"]
        B1["stored bias"] --> K1
        K1 --> Y1["output in activation dtype<br/>single rounding"]
        G1 -- "no: BF16 input or BF16/FP64 bias" --> K2["native kernel fp32_output=True"]
        B1 --> A2["host add_ and cast"]
        K2 --> A2
        A2 --> Y2["output in activation dtype"]
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class G1,K2,A2,Y2 fallback
```

The BF16/FP64 bias path is the historical one: a BF16 activation cannot be
rounded to FP16 before its final cast without losing precision, and the kernel
reads only FP16 or FP32 bias operands.  FP64 bias keeps the historical FP32
output plus host add so its peak is unchanged.

## Kernel contracts

### GEMV_FAST prefill (`gemm_fast_forward_prefill`)

| Field | Value |
| --- | --- |
| Operation | 4-bit AWQ affine decode `(code - zero) * scale`, FP32-accumulating GEMM, optional bias added once to the complete FP32 reduction before the single output rounding |
| Regimes | Small-M split-K (`M <= 32`, `SPLITK = 2`, `CTA_K = 128`) and large-M prefill (`M > 32`); `K` and `N` multiples of 128, `N` multiple of 128; group size 128; FP16 activation, FP16 scales/zeros, INT16 packed weights |
| Dispatch domain | `AwqGEMVFastLinear` and `LLMAwqLinear` (`FORMAT.GEMV_FAST` / `FORMAT.LLM_AWQ`, `BACKEND.AWQ_GEMV_FAST`) on NVIDIA CUDA. The op is also callable directly. A 1-D contiguous FP16/FP32 bias on the activation device with length `N` is fused; any other bias or activation dtype keeps the FP32 output + host epilogue |
| Layouts | `qweight` INT16 `[N/4, K]`; `scales` and `zeros` FP16 `[groups, N]`; contiguous; output `[..., N]` in the activation dtype (or FP32 when `fp32_output=True`) |
| Numerics | FP32 accumulator; FP16 bias is widened exactly to FP32 before the add; one rounding to FP16 (or FP32) after the add. Bitwise equal to the previous FP32-output plus host add and cast for FP16/FP32 bias on FP16 activations; within `2e-3` relative of the independent FP64 oracle (measured `2.8e-4`) |
| Determinism | Split-K tiles are semaphore-ordered; the bias add is per output element; repeated runs are bitwise identical |
| Arch coverage | Run on NVIDIA RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0). BF16 input gate requires compute capability 8.0+. CUDA-only; ROCm uses the portable reader |
| Resources | Bias is read once per output element; no shared-memory change; no retained scratch. Visible output plane only; `M <= 32` keeps the unchanged FP32 split-K partial buffer |
| Runtime contract | Every launch uses the current stream and a device guard; no host sync; `KERNEL_FEATURE.GRAPH_CAPTURE` holds and capture/replay is bitwise equal to eager |
| Selectability | Explicit `backend=BACKEND.AWQ_GEMV_FAST`; the old host epilogue is reproducible by calling the op with `fp32_output=True, bias=None` |

### GEMV_FAST decode (`gemv_fast_forward_decode`)

| Field | Value |
| --- | --- |
| Operation | 4-bit AWQ affine decode with FP32 accumulation, optional fused bias before the single rounding |
| Regimes | `1 <= M <= 7`, group size 128, `K` multiple of 64, `N` multiple of 8; `N` multiple of 128 for the module |
| Dispatch domain | 3-D module input with `batch < 8` and `n_tokens == 1`; otherwise the prefill op. Bias fusion has the same FP16/FP32 and activation-dtype gate as prefill |
| Layouts | `qweight` INT16 `[N/4, K]`; `scales`/`zeros` FP16 `[groups, N]`; output `[..., N]` |
| Numerics | FP32 warp reduction, bias added to the complete sum, single rounding. Bitwise equal to the FP32-output plus host add/cast on the same decode kernel; FP64 oracle measured `3.05e-4` relative |
| Determinism | Fixed warp tree and block order; bias add per output element; bitwise repeatable |
| Arch coverage | Run on RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0). CUDA-only |
| Resources | Visible output plane only; shared memory is the existing warp-reduction tile; no retained scratch |
| Runtime contract | Current stream, device guard, launch check; graph capture verified bitwise against eager |
| Selectability | Explicit `backend=BACKEND.AWQ_GEMV_FAST`; old path via `fp32_output=True, bias=None` |

### GEMV (`gemv_forward`)

| Field | Value |
| --- | --- |
| Operation | 4-bit AWQ GEMV with FP32 accumulation and optional fused bias before the single rounding |
| Regimes | `M <= 8`, group sizes 64/128, `K` divisible by group size and 8, `N` multiple of 4 |
| Dispatch domain | `AwqGEMVLinear` (`BACKEND.AWQ_GEMV`) when `rows <= 8`; fused for FP16 activations and a contiguous 1-D FP16/FP32 bias of length `N`; BF16 input or BF16/FP64 bias keeps the FP32 output + host epilogue |
| Layouts | `qweight` INT32 `[N, K/8]`; `zeros` INT32 `[N, packed_groups]`; `scales` FP16 `[N, packed_groups * 8]`; output `[M, N]` |
| Numerics | FP32 warp reduction; bias widened exactly to FP32; one rounding. Bitwise equal to the previous host epilogue; FP64 oracle measured `2.1e-4` relative |
| Determinism | Fixed block and warp tree; bias add per output element; bitwise repeatable |
| Arch coverage | Run on RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0). CUDA-only |
| Resources | Visible output plane only; no retained scratch; shared-memory reduction unchanged |
| Runtime contract | Current stream, device guard, launch check; graph capture verified bitwise against eager |
| Selectability | Explicit `backend=BACKEND.AWQ_GEMV`; old path via `fp32_output=True, bias=None` |

### GEMV2 (`gemmv2_forward`)

| Field | Value |
| --- | --- |
| Operation | Split-K GEMV-format GEMM with FP32 partials, optional fused bias in the FP32 split-K reduction before the single rounding |
| Regimes | `M > 8` in `AwqGEMVLinear`; `group_size` 64/128; `split_k_iters > 0`; `N` multiple of 64; partials chunked to a 64 MiB target in 128-row tiles |
| Dispatch domain | `AwqGEMVLinear` when `rows > 8`; fused under the same FP16 activation and FP16/FP32 bias gate as GEMV; wide bias or non-FP16 activation keeps `fp32_output=True` |
| Layouts | Same packed layout as GEMV; partial buffer `[split_k, rows, N]` FP32 chunked by `awq_chunk_rows`; output `[M, N]` in the activation dtype or FP32 |
| Numerics | FP32 partials summed in fixed split order in `cutlass_reduce_splitk_fp32_to_output_kernel`; bias added to the complete sum before the single rounding. Bitwise equal to the previous host epilogue; FP64 oracle measured `2.9e-4` relative |
| Determinism | Fixed split reduction order and fixed 128-row chunking; bias add per element; bitwise repeatable |
| Arch coverage | Run on RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0). CUDA-only |
| Resources | Unchanged bounded FP32 partial chunk (64 MiB target); bias read per output element; visible output plane only |
| Runtime contract | Current stream, device guard, launch check; chunk loop is shape-static; graph capture verified bitwise against eager |
| Selectability | Explicit `backend=BACKEND.AWQ_GEMV`; old path via `fp32_output=True, bias=None` |

### Host GEMM split-K epilogue

`AwqGemmFn` (`gemm_awq.py`) adds the stored bias to the native split-K FP32
result in place instead of evaluating `(out + bias).to(dtype)`.  FP64 bias
first promotes the FP32 plane to FP64, so the wide bias still joins the
complete reduction without keeping the old FP32 and FP64 planes side by side.
The change is bitwise equal to the previous out-of-place epilogue.

### Host full-weight GEMM row chunks

The large-M full-weight fallback in `AwqGemmFn` reconstructs the whole weight
and multiplies it in FP32. On Ada and Blackwell long prefills it now bounds the
FP32 product by balanced row chunks, preallocates the activation-dtype output,
and fuses the stored bias add with the output rounding through
`torch.add(..., out=output_slice)`. The reconstructed weight is released before
the final cast on the non-chunked path as well. Shapes outside the row-chunk
domain keep the single GEMM; no dense weight or scratch survives the call.

```mermaid
flowchart LR
    subgraph OLDFW["Before: full-row FP32 product and separate bias cast"]
        X0["x_2d"] --> W0["full reconstructed weight"]
        W0 --> P0["FP32 product M x N"]
        P0 --> B0{"bias present?"}
        B0 -- "yes" --> A0["promote and add in place"]
        B0 -- "no" --> C0["cast to x.dtype"]
        A0 --> C0
    end
```

```mermaid
flowchart LR
    subgraph NEWFW["After: bounded FP32 row chunks and fused epilogue"]
        X1["x_2d"] --> G1{"Ada or Blackwell long prefill?"}
        G1 -- "no" --> S1["single full-row GEMM"]
        S1 --> E1["release weight, fused add and round"]
        G1 -- "yes" --> O1["preallocate activation-dtype output"]
        O1 --> L1["row chunk loop"]
        L1 --> P1["FP32 product chunk"]
        P1 --> E2{"bias present?"}
        E2 -- "yes" --> T1["torch.add out=output slice"]
        E2 -- "no" --> U1["copy_ into output slice"]
        T1 --> D1["del product, next chunk"]
        U1 --> D1
        D1 --> W1["del weight, return output"]
    end
```

| Field | Value |
| --- | --- |
| Operation | Full reconstructed AWQ weight, FP32-accumulating GEMM over balanced row chunks, fused bias add and single activation-dtype rounding |
| Regimes | Large-M prefill full-weight fallback (`rows > 1024`, or `rows >= 640` with `fp32_accum=True`) when output-column tiling is not selected |
| Dispatch domain | Ada and Blackwell only. Ada caps at two chunks; Blackwell uses up to six chunks with a bias, and up to three without a bias only when `rows > in_features`. Requires `rows >= in_features`, `rows > 2 * budget_rows`, and a 32 MiB FP32 product budget. Other families and shapes keep the single GEMM |
| Numerics | Fused bias add and rounding are bitwise equal to the previous promote-add-cast, including FP64 bias, with no promoted product plane. Sampled Blackwell row chunks matched the previous full-row GEMM bitwise; Ada row chunks change the GEMM row count and measured at most `5.4e-5` relative, within the independent FP64 packed-code oracle tolerance |
| Resources | Reconstructed weight stays live across chunks; each chunk's FP32 product is released before the next; output is the only full activation-dtype plane. No retained scratch |
| Runtime contract | Shape-static chunk count and loop with no host sync; CUDA graph capture verified bitwise against eager. No environment switch or global state |
| Selectability | Unchanged `backend=BACKEND.AWQ_GEMM`; no opt-in switch. Full scratch and measurement detail is in [legacy AWQ GEMM scratch](kernel-scratch-lifecycle.md#legacy-awq-gemm-dequantize-then-gemm-scratch) |

## Failure paths

| Situation | Behavior |
| --- | --- |
| Bias is not CUDA, on another device, not 1-D length `N`, not contiguous, or not FP16/FP32 | `TORCH_CHECK` rejects the launch before allocating the output |
| Activation is BF16 or bias is BF16/FP64 | Host keeps the FP32 output path and adds the stored bias before the cast |
| No bias | `bias` is `nullptr`; kernels take the unchanged no-bias store |
| `fp32_output=True` with a fused bias | Output is FP32 with the bias added in the FP32 epilogue |
| Empty batch (`M = 0`) | `gemm_fast_forward_prefill` returns the empty activation-dtype output without launching; decode validates `1 <= M <= 7` |

## Validation and measurements

The regression suite is
[`tests/kernels/test_awq_native_bias_scratch.py`](../tests/kernels/test_awq_native_bias_scratch.py).
On base `4ad2d6fff`, 12 of its 30 nodes fail at the peak assertions (GEMV_FAST
prefill 32.25 / 129.00 MiB, GEMV 64.50 / 129.00 MiB, decode 0.252 / 0.441 MiB);
all 30 pass after the change.  The bitwise comparisons, FP64 oracles and graph
capture checks pass on both trees.

Measured with
[`scripts/bench_awq_native_bias_scratch.py`](../scripts/bench_awq_native_bias_scratch.py)
on an RTX 4090 (SM 8.9, torch 2.15.0+cu132, CUDA 13.2) on a shared host with
GPU 0 idle at 4 MiB used and no exclusive lock.  Peak is the synchronized
`torch.cuda.max_memory_allocated` delta over the resident packed module and
input; latency is the interleaved `scripts/bench_ab.py` median (8 rounds x 20
calls; noise floor 3.0%).  A/A self-check reported 1.00x within noise.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_native_bias_scratch.py --rounds 8 --iters 20
```

| Kernel / shape (M x K -> N) | Bias | Peak before | Peak after | Median before | Median after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| GEMV_FAST prefill 512 x 4096 -> 11008, bias FP16 | FP16 | 32.25 MiB | 10.75 MiB | 259.9 us | 240.3 us | 1.08x faster, bitwise |
| GEMV_FAST prefill 512 x 4096 -> 11008, bias FP32 | FP32 | 32.25 MiB | 10.75 MiB | 254.9 us | 239.0 us | 1.07x faster, bitwise |
| GEMV_FAST prefill 2048 x 4096 -> 11008, bias FP16 | FP16 | 129.00 MiB | 43.00 MiB | 1143.2 us | 835.0 us | 1.37x faster, bitwise |
| GEMV_FAST prefill 2048 x 4096 -> 11008, bias FP32 | FP32 | 129.00 MiB | 43.00 MiB | 1135.2 us | 828.1 us | 1.37x faster, bitwise |
| GEMV_FAST decode M=4, 4096 -> 11008 | FP16 | 0.25 MiB | 0.08 MiB | 39.3 us | 39.1 us | within noise, bitwise |
| GEMV2 prefill 512 x 4096 -> 11008, bias FP16 | FP16 | 64.50 MiB | 53.75 MiB | 630.2 us | 565.2 us | 1.11x faster, bitwise |
| GEMV2 prefill 512 x 4096 -> 11008, bias FP32 | FP32 | 64.50 MiB | 53.75 MiB | 628.4 us | 566.7 us | 1.11x faster, bitwise |
| GEMV2 prefill 2048 x 4096 -> 11008, bias FP16 | FP16 | 129.00 MiB | 86.00 MiB | 2581.0 us | 2227.3 us | 1.16x faster, bitwise |
| GEMV2 prefill 2048 x 4096 -> 11008, bias FP32 | FP32 | 129.00 MiB | 86.00 MiB | 2618.9 us | 2264.4 us | 1.16x faster, bitwise |
| GEMV decode M=4, 4096 -> 11008 | FP16 | 0.25 MiB | 0.08 MiB | 60.3 us | 56.9 us | 1.06x faster, bitwise |

The fused outputs match the previous host epilogue bit for bit and stay within
`2.83e-4` (GEMV_FAST) and `2.85e-4` (GEMV/GEMV2) relative of the independent FP64
oracle, inside the `2e-3` inference limit.  No cell regressed beyond the noise
floor.

The [forward dtype contract](../contracts/kernel/forward-dtype.md) is
unchanged: output dtype equals the activation dtype and no dtype-keyed cache
or post-forward cast is introduced.  The
[deterministic ordering contract](../contracts/quantization/deterministic-ordering.md)
is unaffected; the kernels perform no sorting or top-k selection.
