# GGUF kernel selection and fallback

GGUF quantization and loading share one kernel selector,
`select_quant_linear`. The selector orders the AUTO candidates by each kernel's
`CONSTRAINTS.formats` priority:

| Priority | Kernel | Layouts |
| --- | --- | --- |
| 45 | `GGUFTritonKernel` | Q1_0, Q1_0_g128, Q4_K, Q5_K, Q6_K |
| 35 | `GGUFCudaKernel` | CUDA ggml bridge formats |
| 25 | `GGUFCppKernel` | CPU ggml bridge formats |
| 15 | `GGUFTorchLinear` | every `GGUFBits` layout |

The native C++ engines are the fast path but not the exact one: `ggml_mul_mat`
quantizes activations to Q8_0/Q8_1/Q8_K, so `GGUF_CPP` carries a
5e-3..1.5e-2 relative error against an FP64 dequantized-weight oracle even for
FP32 activations. That loss, its bound, and the static native-vs-exact path rule
are documented in
[GGUF C++ activation quantization](gguf-cpp-activation-quantization.md);
`GGUF_TORCH` is the exact engine. The C++ engines stay ahead of `GGUF_TORCH` in
AUTO because they are 40-97x faster per layer on CPU.

A GGUF **bit width is not a layout**. Width 4 is Q4_0 by default, but Q4_K and
IQ4_NL are also 4-bit; width 5 is Q5_K_M by default but Q5_0 is also 5-bit.
Selection therefore resolves the concrete `GGUFBits` spec to a ggml tensor type
(`gguf_tensor_qtype`) and asks each candidate
`supports_gguf_qtype(bits)`. `GGUFTritonKernel` declares
`CONSTRAINTS.gguf_qtypes = {Q1_0, Q1_0_g128, Q4_K, Q5_K, Q6_K}`; every other GGUF
kernel accepts any layout.

Before this change the selector compared only the integer width, so Q4_0 and
Q5_0 selected `GGUFTritonKernel`. Its constructor rejected them with
`NotImplementedError`. The load path survived because `create_quant_layer`
retried the remaining candidates, but the weight-only finalize path passed one
class and aborted on the first module.

## New selection flow

```mermaid
flowchart TD
    A["select_quant_linear(bits, format=GGUF)"] --> B["_normalize_quant_bits<br/>-> GGUFBits"]
    B --> C["gguf_tensor_qtype(concrete_bits)<br/>Q4_0 / Q5_0 / Q4_K / ..."]
    C --> D{"AUTO candidate<br/>supports_gguf_qtype?"}
    D -- "no" --> X["skip candidate<br/>NotImplementedError recorded"]
    D -- "yes" --> E["validate_quant_linear<br/>device, dtype, bits, shape"]
    E -- "reject" --> X
    E -- "accept" --> F["candidate order<br/>Triton -> cpp -> Torch"]
    X --> F
    F --> G["make_quant / create_quant_layer<br/>per-module retry"]
    F --> H["WeightOnlyProcessor.submodule_finalize<br/>per-module retry"]
    G --> I["concrete kernel"]
    H --> I
    style X fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

## Old flow

```mermaid
flowchart TD
    A["select_quant_linear(bits)"] --> B["quant_bits_width(bits)<br/>4 / 5 / 6"]
    B --> C{"bits in<br/>CONSTRAINTS.bits?"}
    C -- "yes" --> D["GGUFTritonKernel selected"]
    C -- "no" --> E["next candidate"]
    D --> F["constructor<br/>Q4_0 / Q5_0 rejected"]
    F --> G["load: create_quant_layer retries<br/>-> GGUFTorchLinear"]
    F --> H["quantize: single class, no retry<br/>-> NotImplementedError aborts"]
    style F fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style H fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

## Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| AUTO layout match | integer width only, `gptqmodel/utils/importer.py::select_quant_linear` | `supports_gguf_qtype(concrete_bits)`, `gptqmodel/nn_modules/qlinear/__init__.py::BaseQuantLinear.supports_gguf_qtype` |
| Triton layout contract | constructor-only set literal, `gptqmodel/nn_modules/qlinear/gguf_triton.py::GGUFTritonKernel.__init__` | class declaration `CONSTRAINTS.gguf_qtypes`, checked before construction |
| Quantize fallback | one class, no retry, `gptqmodel/looper/weight_only_processor.py::submodule_finalize` | retries the AUTO candidate list on `NotImplementedError`, same as `gptqmodel/utils/model.py::create_quant_layer` |
| Explicit backend | constructor error only | explicit selection of an incompatible GGUF kernel fails during selection |
| Q5_0 torch packing | `NotImplementedError` (needs `llama-cpp-python`) | pure NumPy pack/dequant in `gptqmodel/nn_modules/qlinear/gguf.py` |

The fallback is only active for an AUTO request
(`model.quantize_backend in {AUTO, AUTO_TRAINABLE}`). An explicit
`BACKEND.GGUF_TRITON` with a non-fused layout keeps failing loudly, matching the
load path.

## CPU zero-copy packed weight

`GGUFCppKernel.forward` checks the input width and CPU device first. It returns
an empty tensor of shape `(*x.shape[:-1], out_features)` for zero logical rows
or zero output columns, across all CPU GGUF layouts and activation dtypes
(FP16, BF16 and FP32). The result keeps the input's dtype and device, applies
an attached LoRA once, and connects trainable inputs, bias and adapter
projections to autograd. The empty path uses no packed-weight reads, ggml
plans, or weight-decode scratch. A zero input width with rows and output
columns still raises.

`GGUFCppKernel` used to allocate a ggml backend buffer for the whole packed
weight and copy it with `ggml_backend_tensor_set` on every forward. The CPU
backend can read the caller's storage directly, so the forward now wraps the
existing `qweight` with `ggml_backend_cpu_buffer_from_ptr` and binds it to the
graph tensor with `ggml_backend_tensor_alloc`. `post_init()` first copies an
unaligned packed buffer (a safetensors mmap view, for example) into a padded
allocation so `qweight.data_ptr()` is 32-byte aligned.

The copy path stays as the fallback: an unaligned, non-contiguous, or
backend-rejected weight never reaches `ggml_backend_cpu_buffer_from_ptr` (its
`GGML_ASSERT` would abort the process) and produces the same bytes through the
old buffer.

```mermaid
flowchart TD
    A["GGUFCppKernel.forward"] --> V{"Width matches and input is on CPU?"}
    V -- "no" --> R["Raise input error"]
    V -- "yes" --> M{"Zero rows or zero output columns?"}
    M -- "yes" --> O["empty_linear_output"]
    M -- "no" --> B["_use_ggml_cpu_matmul"]
    B -- "no" --> T["_forward_torch_cpu"]
    B -- "yes" --> C["quantized_matmul_cpu"]
    C --> D["_can_wrap_cpu_weight<br/>cpu, uint8, contiguous, 32-byte aligned"]
    D -- "no" --> E["_run_quantized_matmul<br/>zero_copy_weight=False<br/>allocate + ggml_backend_tensor_set"]
    D -- "yes" --> F["_run_quantized_matmul<br/>zero_copy_weight=True"]
    F --> G["ggml_backend_cpu_buffer_from_ptr + ggml_backend_tensor_alloc"]
    G --> H{"backend accepts?"}
    H -- "yes" --> I["graph compute; no weight copy"]
    H -- "no" --> E
    E --> J["graph compute; identical bytes"]
    classDef fallback fill:#fff4e5,stroke:#b36b00,color:#111;
    class E,H fallback;
```

| Case | Before | After |
| --- | --- | --- |
| 2048x8192 Q4_K layer, M=1 | backend buffer allocated, 9,437,184 B copied per forward | storage bound in place; 2.49x faster on this host, bitwise equal |
| 2048x8192 Q4_K layer, M=128 | same copy | 1.04x faster; the copy was already small against the compute |
| Unaligned mmap `qweight` | copy path | `post_init()` aligns once; if alignment is lost the copy path is used |
| Backend rejects the wrapped buffer | not applicable | caught, logged at debug, retried through the copy path |

`tests/kernels/test_gguf_cpp_zero_copy_4395.py` pins the selected path, the
bitwise equality with the copy path, the unaligned fallback, and the
`post_init()` alignment of a safetensors mmap tensor.

### CPU single-row graph reuse

CPU decode previously constructed and freed an entire GGML graph and I/O
allocation for each call. With a wrapped packed weight and compact graph
support, each layer now keeps one single-row graph. The graph references the
original packed tensor and owns only its metadata and one row of input and
output scratch. Calls validate the packed storage address before reusing a
graph. Copies and serialized modules rebuild the graph on their own first
forward. Multi-row calls and older GGML builds use the transient path.

```mermaid
flowchart LR
    A[Native CPU matmul] --> B{Single row and compact zero-copy support}
    B -->|No| C[Build and free transient graph]
    B -->|Yes| D{Current graph matches packed storage}
    D -->|No| E[Build compact graph and bind packed storage]
    D -->|Yes| F[Upload activation and compute]
    E --> F
```

### mmap pages after the aligned copy

The aligned copy cut a Llama-3.2-1B q4_k_m token from 169 ms to 27 ms (#4395),
but the safetensors mmap pages it read stayed mapped for the life of the model.
Every `qweight` was then resident twice: 522 MiB of anonymous aligned copies
plus 522 MiB of file pages (`RssFile`). Re-mapping cannot align the original:
`mmap` preserves the file offset modulo the page size, and the safetensors
header fixes the data offset modulo 32 (every `qweight` in that checkpoint
starts at 24 mod 32; Qwen2.5-0.5B's happen to be aligned and are not copied).

`_align_packed_weight` now calls `_reclaim_file_pages` on the source view once
the copy exists, which `madvise(MADV_DONTNEED)`s the whole pages inside it.
On a file mapping that only unmaps them: the data stays in the page cache, and
any other holder of the view re-faults it.

```mermaid
flowchart TD
    P["GGUFCppKernel.post_init"] --> AL{"qweight cpu uint8 contiguous<br/>and data_ptr % 32 != 0?"}
    AL -- "no" --> Z["keep qweight in place<br/>(aligned mmap is read zero-copy)"]
    AL -- "yes" --> C["aligned = padded torch.empty + copy_<br/>self.qweight = aligned"]
    C --> R["_reclaim_file_pages(old view)"]
    R --> L{"Linux, CPU, >= 1 whole page"}
    L -- "no" --> K["keep pages mapped"]
    L -- "yes" --> M{"_file_backed_range<br/>(/proc/self/maps inode != 0)"}
    M -- "no: heap / anonymous" --> K
    M -- "yes" --> W{"_only_file_pages<br/>(/proc/self/pagemap: no private<br/>copy-on-write or swapped page)"}
    W -- "no: someone wrote the mapping" --> K
    W -- "yes" --> D["madvise(MADV_DONTNEED) on whole pages<br/>inside the tensor only"]
    classDef fallback fill:#fff4e5,stroke:#b36b00,color:#111;
    class K fallback;
```

A private copy-on-write page exists only in this process, and dropping it
would revert someone's write, so any such page skips the advice. Heap memory is
never advised. Partial pages at either end are shared with neighbouring
tensors and stay mapped.

Measured per process (`/proc/self/status`, and `/proc/self/smaps` for the
checkpoint mapping) on Llama-3.2-1B q4_k_m, `GGUF_CPP_CPU`, 8 threads:

| | RssAnon | RssFile | VmRSS | checkpoint mmap Rss | M=1 token |
| --- | --- | --- | --- | --- | --- |
| after load, old | 1237 MiB | 943 MiB | 2181 MiB | 522 MiB | |
| after load, new | 1237 MiB | 423 MiB | 1660 MiB | 2 MiB | |
| after forwards, old | 1282 MiB | 1450 MiB | 2732 MiB | 1023 MiB | 28.4 / 31.4 ms |
| after forwards, new | 1282 MiB | 930 MiB | 2212 MiB | 503 MiB | 27.4 / 22.8 ms |

(The remaining ~500 MiB of checkpoint pages after a forward are the tied
`embed_tokens`/`lm_head`, read in place.) Token time is unchanged within host
noise (two alternating runs each, median of 30 tokens); logits and the saved
checkpoint are bitwise identical. The aligned copy itself stays anonymous: it
is now the only resident copy of the weight.
`tests/kernels/test_gguf_cpp_cpu_mmap_residency.py` asserts per-page residency
of the source range, the copy-on-write guard, and that heap memory is skipped.

## Failure contract

| Situation | Before | After |
| --- | --- | --- |
| `GGUFConfig(bits=4)`, AUTO quantize | `GGUFTritonKernel` selected, abort on first module | `GGUFTorchLinear` selected, quantize completes |
| `GGUFConfig(bits=5, format="q_0")`, AUTO | `GGUFTritonKernel` selected, abort | `GGUFTorchLinear` packs Q5_0 |
| Base Q4_K with a dynamic Q4_0 module, AUTO | base kernel selected, abort on the Q4_0 module | base kernel plus per-module Torch fallback |
| Explicit `BACKEND.GGUF_TRITON`, Q4_0 | abort in the constructor | fail during selection with the layout named |

## Validation

- `tests/test_weight_only.py::test_baseqmodel_quantize_allows_direct_gguf_export`
  parametrizes `q4_0` and `q5_0` and asserts the Torch kernel, the packed shape,
  and the per-module `gguf_tensor_qtype`.
- `test_gguf_auto_selection_rejects_triton_for_non_fused_qtype` pins the
  selector without executing a kernel.
- `test_baseqmodel_quantize_gguf_dynamic_qtype_falls_back_to_torch` pins the
  per-module fallback with a Q4_K base and a Q4_0 dynamic module.
- The pure-NumPy Q5_0 packer and dequantizer match `gguf` 0.19.0 bit-for-bit on
  random blocks (pack bytes equal, dequant max error 0).

Measured on RTX 4090 (CUDA) and R9700 gfx1201 (ROCm 10.1): Q4_0 and Q5_0
quantize, save, reload and generate under AUTO. See the introducing PR for the
exact commands and log excerpts.
