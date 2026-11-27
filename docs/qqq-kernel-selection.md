# QQQ in-memory kernel selection

QQQ has two inference kernels:

- `QQQLinear` — the Marlin-derived W4A8 CUDA kernel, declared
  `SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]`: the INT32 reduction and
  FP32 scales feed an FP16 or a BF16 output epilogue.
- `QQQTorchLinear` — the portable Torch kernel, declared
  `SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]` and available on CPU,
  CUDA, ROCm, XPU, NPU and MPS.

The checkpoint reload path already selects a kernel from the model dtype:
`models/base.py` passes `dtype=self.model.dtype` into `select_quant_linear`,
whose `_validate_shared` rejects a kernel whose `SUPPORTS_DTYPES` does not
contain the dtype. The in-memory quantization path did not. On CUDA,
`QQQProcessor._quant_linear_kernel` always returned `QQQLinear`, so
`quantize(..., offload_to_disk=False)` produced a BF16 model whose first
forward raised:

```text
NotImplementedError: QQQLinear is an FP16 kernel; use BACKEND.QQQ_TORCH
for torch.bfloat16 activations.
```

The fix makes both paths read the same `SUPPORTS_DTYPES` declaration through
`BaseQuantLinear.supports_dtype`, and `QQQProcessor.submodule_finalize` passes
the packed module's dtype into the selector. This is issue #4074 item 2.

That BF16 error is now historical. The native kernel writes BF16 as well as
FP16, so on CUDA both 16-bit activation dtypes select `QQQLinear` whenever the
JIT extension is available. FP32 has no native output epilogue: AUTO keeps
`QQQTorchLinear` for it, and an explicit `BACKEND.QQQ` request is rejected
before the launch.

## Selection flow

```mermaid
flowchart TD
    A["QQQProcessor._quant_linear_kernel(dtype)"] --> B{"requested BACKEND<br/>QQQ_TORCH or darwin?"}
    B -- "yes" --> T["QQQTorchLinear<br/>BACKEND.QQQ_TORCH"]
    B -- "no" --> C{"IS_ROCM?"}
    C -- "yes" --> C1{"explicit BACKEND.QQQ?"}
    C1 -- "yes" --> C2["raise NotImplementedError<br/>QQQ_ROCM_UNSUPPORTED"]
    C1 -- "no" --> T
    C -- "no" --> D{"qcfg.device is<br/>cpu or npu?"}
    D -- "yes" --> T
    D -- "no" --> E{"QQQLinear.supports_dtype(dtype)?"}
    E -- "FP16 or BF16" --> N["QQQLinear<br/>BACKEND.QQQ"]
    E -- "other dtype" --> F{"explicit BACKEND.QQQ?"}
    F -- "yes" --> F1["raise NotImplementedError<br/>use BACKEND.QQQ_TORCH"]
    F -- "no (AUTO)" --> T
    style C2 fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style F1 fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

`supports_dtype` is the shared declaration check:

```python
@classmethod
def supports_dtype(cls, dtype):
    if dtype is None:
        return True
    supported = cls.SUPPORTS_DTYPES
    return supported is None or dtype in supported
```

## Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| In-memory CUDA kernel | always `QQQLinear`, `gptqmodel/looper/qqq_processor.py:85-108` | dtype-aware via `QQQLinear.supports_dtype`, `gptqmodel/looper/qqq_processor.py:85-124` |
| dtype contract | duplicated literal `[torch.float16]` knowledge | shared `BaseQuantLinear.supports_dtype`, `gptqmodel/nn_modules/qlinear/__init__.py` |
| Explicit `BACKEND.QQQ` + FP32 | built `QQQLinear`, failed in the first forward | `NotImplementedError` naming `BACKEND.QQQ_TORCH` |
| Native output dtypes | FP16 only | FP16 and BF16 epilogues; the INT32 reduction and FP32 scales are shared |
| Reload path | `dtype=self.model.dtype` into `select_quant_linear` | unchanged |

## Validation

`tests/test_qqq_bf16_in_memory.py` builds a tiny BF16 Llama, quantizes with
`QQQConfig(offload_to_disk=False)` on CUDA, asserts that the selected kernel
supports BF16 (the native kernel when the JIT extension is available, the
portable kernel otherwise), runs an in-memory forward, then saves, reloads, and
runs the reloaded forward. `tests/test_qqq_config.py` pins the selector directly
for FP16, BF16, FP32 and an explicit `BACKEND.QQQ` request.

## Native BF16 epilogue

`qqq_gemm.cu` accumulates the INT8 x INT4 product in INT32 and applies the
FP32 activation scale, the FP16 group scale and the FP32 channel scale before
the output cast. The only dtype-specific step is the final conversion of the
reordered accumulator:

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
bias epilogue with a pre-bias sum above the FP16 range, the FP32 rejection, and
the INT32 packed weight storage.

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