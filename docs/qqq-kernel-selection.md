# QQQ in-memory kernel selection

The eager QQQ quantization loop keeps each within-block error product and
subtraction in FP32. Before this precision scope, ambient autocast could
round the correction before later columns consumed the updated block.
`QQQ._quantize_impl` now disables autocast once per eager block. The grouped
CUDA update keeps its existing native path.

QQQ has two inference kernels:

- `QQQLinear` — the Marlin-derived W4A8 CUDA kernel, declared
  `SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]`: the INT32 reduction and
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

`QQQTorchLinear` keeps the packed INT4 operands and the fused W4A8 GEMM under
`torch.compile`. Before this change, `_can_use_gpu_qqq_gemm()` rejected every
compiled call (`qqq.py:1199`), so `forward()` fell through to
`_int8_weight_for_forward()` (`qqq.py:1335`) and
materialised a full INT8 plane (plus an FP32 intermediate for grouped scales)
on every compiled forward.

```mermaid
flowchart TD
    A["QQQTorchLinear.forward"] --> B{"fused GPU gate"}
    B -->|"yes"| C["_gpu_packed_weight()"]
    C -->|"eager"| D["locked cache build with data_ptr key"]
    C -->|"compiled"| E["published cache, or build packed INT4 inside graph"]
    D --> F["_gpu_qqq_forward"]
    E --> F
    B -->|"no"| G["_int8_weight_for_forward()"]
    G --> H["portable Torch fallback"]
    F --> I["fused Triton W4A8 GEMM"]
    H --> J["output"]
    I --> J
```

The compiled graph uses the same family gate and the same packed operands as
eager execution. `dynamic_quant()` also keeps the Triton activation quantizer
under Dynamo, so compiled and eager layer outputs are bit-identical. Eager
calls retain the cross-stream event wait; compiled graphs skip the host-side
event query, which is not Dynamo-traceable on every backend.

| Field | Contract |
| --- | --- |
| Operation | Quantize the activation row, run the fused INT8 x INT4 W4A8 GEMM, apply FP32 activation/channel/group scales and bias, cast once to the activation dtype |
| Regimes | Decode and prefill; `M >= 1`, `N` and `K` divisible by 64, `K <= INT8_INT32_MAX_REDUCTION` |
| Dispatch domain | CUDA-family device with `ada`, `blackwell` or `rdna4` tuning family; FP16/BF16 activations; group size 128 or per-channel; Triton GEMM available; eager and compiled both take the fused path |
| Layouts | Checkpoint `B` stays packed INT32; the runtime cache stores the same 4 bits per weight as packed INT32 words plus unpermuted FP16 group and FP32 channel scales |
| Numerics | INT32 accumulation, FP32 scale epilogue with overflow-safe reassociation, one cast to the activation dtype; bounded by 2e-3 against an independent integer oracle |
| Determinism | Fixed K-block reduction order and no atomics; repeated calls are bitwise identical |
| Arch coverage | Run on Ada CUDA and RDNA4 ROCm; Blackwell uses the same CUDA tile profile but was not run for this change |
| Resources | Packed cache is 4 bits per weight; no INT8 or FP32 weight expansion is retained or materialized per compiled forward |
| Runtime contract | `SUPPORTS_COMPILE = True`, `SUPPORTS_GRAPH_CAPTURE = False`; compiled path assumes the packed cache is visible on the executing stream |
| Selectability | `BACKEND.QQQ_TORCH` selects the portable kernel; the family gate chooses fused versus Torch fallback |

| Mechanism | Before | After |
| --- | --- | --- |
| Compiled fused gate (`qqq.py:1199`) | Disabled while Dynamo traced | Same family/dtype gate as eager |
| Packed GPU operands (`qqq.py:1167`) | Eager-only locked `data_ptr`-keyed cache | Compiled graph reuses a published cache or builds the packed INT4 layout inside the graph once |
| Activation quantizer (`qqq.py:835`) | Compiled trace skipped Triton | Triton quantizer is Dynamo-traceable and runs on both paths |
| Cross-stream wait (`qqq.py:1097`) | Host-side event query on every forward | Eager keeps the event wait; compiled graphs skip host event queries |

The compiled-vs-eager scratch regression is
`tests/kernels/test_qqq_torch_gpu_gemm.py::test_compiled_forward_keeps_the_fused_packed_path`.
