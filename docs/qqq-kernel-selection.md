# QQQ in-memory kernel selection

The eager QQQ quantization loop keeps each within-block error product and
subtraction in FP32. Before this precision scope, ambient autocast could
round the correction before later columns consumed the updated block.
`QQQ._quantize_impl` now disables autocast once per eager block. The grouped
CUDA update keeps its existing native path.

QQQ has two inference kernels:

- `QQQLinear` — the Marlin-derived W4A8 CUDA kernel, declared
  `CONSTRAINTS.dtypes = [torch.float16, torch.bfloat16]`: the INT32 reduction and
  FP32 scales feed an FP16 or a BF16 output epilogue.
- `QQQTorchLinear` — the portable Torch kernel for FP16, BF16 and FP32
  activations on CPU, CUDA, ROCm, XPU, NPU and MPS.

`select_quant_linear` validates each kernel against the model's activation
dtype and the requested device. Both checkpoint reload and QQQ quantization
preflight use this selector. CUDA targets with a compatible device and an
available native runtime can use `QQQLinear` for either 16-bit activation
dtype. AUTO can pack and reload with `QQQTorchLinear` when the native kernel
fails validation, including for FP32 activations.

## Selection flow

```mermaid
flowchart TD
    Q["BaseQModel.quantize"] --> P["Resolve pack backend and preserve target device"]
    R["GPTQModel.load quantized checkpoint"] --> S
    P --> S["select_quant_linear"]
    S --> A{"AUTO or explicit backend?"}
    A -- "AUTO" --> B{"QQQLinear valid for device, dtype and runtime?"}
    B -- "yes" --> N["QQQLinear"]
    B -- "no" --> T{"QQQTorchLinear valid?"}
    T -- "yes" --> L["QQQTorchLinear"]
    T -- "no" --> E["Raise validation error"]
    A -- "explicit" --> F{"Requested kernel valid?"}
    F -- "yes" --> K["Use requested kernel"]
    F -- "no" --> E
    style E fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

During packing, `QQQProcessor._quant_linear_kernel` also checks the native
kernel's dtype declaration and uses cached validation for AUTO. Packed CPU
layers can be rehomed to the portable kernel before their first forward.

## Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| AUTO quantization preflight on CUDA | Validated `BACKEND.QQQ` as an explicit request | Selects a compatible packing kernel for the model dtype and target device |
| In-memory QQQ processor | Used the native dtype declaration to choose a CUDA kernel | Also validates the native runtime and target for AUTO |
| Native output dtypes | FP16 | FP16 and BF16 |
| Portable output dtypes accepted on reload | FP16 and BF16 | FP16, BF16 and FP32 |

## Validation

`tests/test_qqq_bf16_in_memory.py` exercises BF16 in-memory and checkpoint
forwards, quantization preflight with an unavailable native runtime, and an
FP32 checkpoint round trip on CPU. `tests/test_qqq_config.py` checks native
selection, portable fallback and explicit backend rejection.

## Native BF16 epilogue

`qqq_gemm.cu` accumulates the INT8 x INT4 product in INT32 and applies the
FP32 activation scale, the FP16 group scale and the FP32 channel scale before
the output cast. If the channel scale overflows an FP32 intermediate, the
kernel applies the activation scale first to recover a representable scaled
accumulator.
The reordered accumulator is converted to the output dtype as follows.

| Step | FP16 output | BF16 output |
| --- | --- | --- |
| Pair conversion | `cvt.rn.f16.f32` twice, packed into `half2` | one `cvt.rn.bf16x2.f32` |
| Biased path | bias added in FP32, then one `float2_to_half2` | bias added in FP32, then one `float2_to_bf16x2` |
| Shared-memory reorder | 16-bit pairs (FP32 staging when biased) | same bytes; only the final conversion changes |
| Output dtype | activation dtype | activation dtype |

The kernel takes one runtime `out_bf16` flag instead of a second template
instantiation, so the FP16 conversion itself is unchanged and the JIT compile
time does not double. `QQQLinear.forward` allocates `D` with
`A.dtype`, so the module obeys the forward-dtype contract: one input dtype per
module and output dtype equal to input dtype.

`tests/kernels/test_qqq_native_bf16.py` drives the real native forward against
the portable kernel for grouped and per-channel scales, decode and prefill row
counts, bias and no-bias, and column-strided activations. It also pins the wide
bias epilogue with a pre-bias sum above the FP16 range, recovery from an
overflowing intermediate scale product, native FP32 rejection and INT32 packed
weight storage.

The native kernel's per-call INT32 reduce scratch is sized to the rows
`global_reduce` predicates, not the 16-row tensor-core tile pitch: `M` rows for
`M <= 64` and `64 * min(max_par, M // 64)` above.  Single-token decode
allocates one row (56 KiB at `N = 14336`) instead of 16 rows (0.88 MiB).  See
[QQQ small-batch reduce scratch](kernel-scratch-lifecycle.md#qqq-small-batch-reduce-scratch).
When the launch geometry gives every threadblock whole output-column slices,
`global_reduce` never runs and a one-row placeholder replaces the full
`M x N` buffer; see
[QQQ unused prefill reduce scratch](kernel-scratch-lifecycle.md#qqq-unused-prefill-reduce-scratch).

## Rehoming packed modules

After quantization, `rehome_quantized_kernel()` can reinterpret a packed
`QQQLinear` as `QQQTorchLinear` without running the target constructor. The
target cache clear therefore creates `_torch_int_mm_failed_shapes` lazily before
clearing it. This preserves packed buffers while making the first portable
forward safe.

```mermaid
flowchart TD
    A["rehome_quantized_kernel(model)"] --> B["_switch_quant_linear_class(module, QQQTorchLinear)"]
    B --> C["module.__class__ = QQQTorchLinear"]
    C --> D["QQQTorchLinear.clear_weight_cache()"]
    D --> E{"_torch_int_mm_failed_shapes exists?"}
    E -- "no" --> F["create empty set"]
    E -- "yes" --> G["reuse existing set"]
    F --> H["clear cache; continue portable inference"]
    G --> H
    style E fill:#ffe0b2,stroke:#e65100
    style H fill:#c8e6c9,stroke:#2e7d32
```

| Mechanism | Before | After |
| --- | --- | --- |
| Cache reset after class switch | `clear_weight_cache()` assumed the target constructor had run (`gptqmodel/nn_modules/qlinear/qqq.py:688`) | The failed-shape set is created lazily before clearing |
| Packed state | Rehome raised `AttributeError` before inference | Existing packed buffers remain untouched and the cache starts empty |
| Normal constructed target | Constructor-created cache was cleared | Same behavior is preserved |

If a class switch targets a module without the target's constructor-only cache,
the rehome path now initializes only that cache and keeps the existing packed
state. Other kernel selection and unsupported-device errors are unchanged.

## Compiled portable forward

`QQQTorchLinear` uses the fused W4A8 GEMM under `torch.compile` on the
same devices, dtypes and shapes as eager execution. Before this change,
`_can_use_gpu_qqq_gemm()` rejected compiled calls and sent them to
`_int8_weight_for_forward()`. That path expanded an INT8 weight plane on
every call and used an FP32 weight intermediate for grouped scales.

```mermaid
flowchart TD
    A["QQQTorchLinear.forward"] --> B{"_can_use_gpu_qqq_gemm()"}
    B -->|"no"| G["_int8_weight_for_forward()"]
    B -->|"yes"| C["_gpu_packed_weight()"]
    C -->|"eager"| D["_get_or_build_gpu_packed_weight()"]
    C -->|"compiled with cache"| E{"Producer stream differs"}
    D --> E
    C -->|"compiled without cache"| F["_build_gpu_packed_weight()"]
    E -->|"yes"| H["Wait on readiness event and record consumer stream"]
    E -->|"no"| I["qqq_gemm()"]
    H --> I
    F --> R{"NVIDIA with CUDA bindings?"}
    R -->|yes| J["CUDA qqq_repack produces graph-local INT4 words"]
    R -->|no| J2["Triton repack produces graph-local INT4 words"]
    J2 --> I
    J --> I
    G --> K["Portable Torch matmul"]
    I --> L["Output"]
    K --> L
```

On NVIDIA with CUDA bindings, the eager path repacks checkpoint words
using native CUDA. A cold compiled call uses the same kernel through
`gptqmodel::qqq_repack`. ROCm and installations without the bindings
retain the Triton repacker. The fused W4A8 GEMM still requires Triton.

Eager calls publish the packed operands and the event recorded after repacking
as one cache entry. A consumer on another stream waits on that event and
records its stream on the cached tensors so their storage remains valid for
the queued work. A compiled call without a cache builds its own packed
operands for that execution. Eager warmup lets subsequent compiled calls
reuse the packed cache.

| Field | Contract |
| --- | --- |
| Operation | Quantize each activation row to INT8. Multiply by the INT8 grid decoded from INT4 weights. Apply FP32 activation and channel scales and bias before rounding to the activation dtype. |
| Regimes | Decode and prefill with positive M. N and K are divisible by 64, with K also divisible by 128 for grouped weights. K is at most `INT8_INT32_MAX_REDUCTION`. Zero rows return an empty output before dispatch. |
| Dispatch domain | `BACKEND.QQQ_TORCH` in QQQ format with group size 128 or per-channel weights. The fused path requires contiguous INT8 activation codes, FP32 row scales, FP16 or BF16 activations, Triton and an Ada, Blackwell or RDNA4 tuning family. Strided 1-D, 2-D and higher-rank activations are quantized directly into contiguous codes, so the input itself does not need to be contiguous. Other inputs use the portable Torch fallback. |
| Layouts | Checkpoint `B` stores INT32 words for 16 input rows per checkpoint row. The repacker gathers nibbles through the module's inverse permutation and writes contiguous `[K // 8, N]` INT32 words. Group and channel scales use contiguous FP16 and FP32 respectively. |
| Numerics | Exact INT4 repacking and INT32 accumulation. The FP32 epilogue uses overflow-safe scale reassociation, adds bias once, and casts once to the activation dtype. Tests compare with an independent integer oracle at `rtol=atol=2e-3` and require bitwise eager and compiled parity on the covered inputs. |
| Determinism | The repacker writes each output word once. GEMM uses a fixed K-block reduction order with no atomics. |
| Arch coverage | The fused path was exercised on CUDA and ROCm. The Blackwell profile shares the CUDA tile configuration. |
| Resources | The cold repacker writes four bits per weight and forms the nibbles in registers. It allocates the packed layout and small scale and permutation operands. The warmed path reuses its packed operands. The native GEMM's per-call INT32 reduce scratch is sized to the live rows the batch indexes: `M` rows for `M <= 64` (one row for single-token decode), and `64 * min(max_par, M // 64)` rows above. When every launch owns whole output-column slices, `global_reduce` never runs and one placeholder row replaces that buffer; see [QQQ small-batch reduce scratch](kernel-scratch-lifecycle.md#qqq-small-batch-reduce-scratch) and [QQQ unused prefill reduce scratch](kernel-scratch-lifecycle.md#qqq-unused-prefill-reduce-scratch). Activation quantization reads strided higher-rank views directly with a two-dimensional grid instead of copying the input; see [QQQ higher-rank activation quantization scratch](kernel-scratch-lifecycle.md#qqq-higher-rank-activation-quantization-scratch). The portable fused path bounds its transient INT8 activation-code plane by leading-axis row chunks; see [QQQ portable prefill activation-code chunks](kernel-scratch-lifecycle.md#qqq-portable-prefill-activation-code-chunks). The native path bounds the same code plane with launch-aligned row chunks whose reduce-scratch geometry never exceeds the full-batch call; see [QQQ native prefill activation-code chunks](kernel-scratch-lifecycle.md#qqq-native-prefill-activation-code-chunks). |
| Runtime contract | `CONSTRAINTS.compile_level` allows Inductor's `reduce-overhead` mode. `no KERNEL_FEATURE.GRAPH_CAPTURE` covers explicit graph capture. The module invalidates the cache on placement and checkpoint transitions. |
| Selectability | `BACKEND.QQQ_TORCH` selects the portable module. Its family and input gate chooses the fused or Torch path. |

| Mechanism | Before | After |
| --- | --- | --- |
| Compiled gate in `_can_use_gpu_qqq_gemm()` | Dynamo forced the Torch fallback. | Eager and compiled calls use the same fused predicate. |
| Packed GPU operands in `_gpu_packed_weight()` | Eager unpacked and repacked the full code plane during a cache build. | Repacking operates directly on INT4 words. Eager owns the shared cache and cold compiled calls own their temporary packed operands. |
| Scales and activation in `dynamic_quant()` | Dynamo selected the Torch activation quantizer. | Eligible calls can use the native CUDA activation quantizer in both modes. |
| Cache publication | Eager stored the layout and readiness in separate fields. | One cache entry binds the storage to its producing stream and event. Cross-stream consumers wait before GEMM. |

The regressions in `tests/kernels/test_qqq_torch_gpu_gemm.py` cover bitwise
repacking, cross-stream ordering, the transient allocation of the compiled
fused path, and strided higher-rank prefill inputs that must not copy the input
before quantization.

## Chunked portable prefill

When the full INT8 activation-code plane would exceed 4M elements, the portable
fused forward quantizes and multiplies bounded leading-axis row chunks into one
preallocated output.  Each chunk keeps at least 16M output elements so launch
overhead is amortized; decode and smaller batches retain the single-call path.
Chunk rows align to `qqq_gemm_tile`'s `block_m`, and flattened row order is
preserved for contiguous N-D and non-contiguous 2-D/3-D inputs, keeping outputs
bitwise equal to the full-row path.  The measured peak reduction and latency
table are in [QQQ portable prefill activation-code chunks](kernel-scratch-lifecycle.md#qqq-portable-prefill-activation-code-chunks).

## Chunked native prefill

`QQQLinear.forward` previously quantized the full activation batch into an
INT8 code plane before one native `qqq_gemm` call.  At `M = 8192` and
`K = 14336` that transient plane is 112 MiB beside the mandatory 64 MiB
output.  Large prefills now quantize and multiply bounded row chunks into one
preallocated output, releasing each chunk's codes before the next one.

The chunk starts from the 4M-element code budget and 16M-element output budget,
then rounds up to a whole `64 * max_par` native launch batch so chunking does
not add partial `qqq_cuda` launches.  `_native_activation_chunk_rows` also
checks the native `global_reduce` geometry: a chunk is used only when its
`C` scratch rows do not exceed the full batch's rows, walking upward by launch
tiles and otherwise keeping the single full-row call.  Decode (`M <= 16`) and
smaller batches never enter the chunk path.  Chunk launches are sequential on
one stream and share one zeroed split-K lock array; every lock is reset by the
kernel.  The per-chunk reduce scratch keeps the existing per-call ownership.

Outputs remain bitwise equal to the full-row path and match an independent FP64
decode oracle.  The measured peak and latency tables for the RTX 4090 and RTX
5090 are in [QQQ native prefill activation-code chunks](kernel-scratch-lifecycle.md#qqq-native-prefill-activation-code-chunks);
the regression is `tests/kernels/test_qqq_native_prefill_scratch.py` and the
harness is `scripts/bench_qqq_native_code_scratch.py`.
