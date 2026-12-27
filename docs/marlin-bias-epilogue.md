<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Marlin bias epilogue and storage

A Marlin layer holds two kinds of floating tensor. `scales` and `qzeros` are
quantization operands: the native kernel multiplies the packed INT4/INT8 codes
by them. The non-quantized `bias` is not an operand. The kernel adds it to the
FP32 accumulator inside `write_result`, then converts the sum to the visible
output dtype once.

`MarlinLinear` and `AwqMarlinLinear` nevertheless used to rewrite the buffer
twice, before that epilogue could run:

* `post_init` replaced `self.bias` with the padded, Marlin-permuted copy
  (`marlin_awq.py:352`, `marlin.py:478` before this change), so `state_dict()`
  and a save carried a runtime layout instead of the checkpoint tensor.
* `forward` assigned `self.bias.data = self.bias.data.to(x.dtype)`
  (`marlin_awq.py:388`, `marlin.py:511` before this change), so the first
  FP16 forward narrowed an FP32 `-65536` to `-inf` permanently.
* both modules inherited `MODEL_DTYPE_BUFFERS = ("bias",)`, so the loader also
  narrowed a wide checkpoint bias to the requested model dtype on load.

The kernel itself never needed either conversion. It reads `b_bias` through the
`scalar_t` of the compute dtype, but the value it adds is FP32 already.

## Current flow

```mermaid
flowchart TD
    A["checkpoint bias at source dtype"] --> B["load_checkpoint_in_model_then_tie_weights"]
    B --> C{"module declares MODEL_DTYPE_BUFFERS?"}
    C -- "Marlin: empty" --> D["keep the checkpoint dtype"]
    C -- "other kernels" --> E["follow the model dtype"]
    D --> F["post_init"]
    F --> G["record _marlin_bias_padding"]
    G --> H["self.bias keeps checkpoint order and dtype"]
    H --> I["_kernel_bias(x): widen to FP32, keep checkpoint order"]
    I --> M["gptq_marlin_gemm(..., bias=logical-width FP32 operand)"]
    M --> N["kernel: map padded tile columns through the fixed permutation, stage FP32, add to the FP32 accumulator"]
    N --> O["single round to the visible dtype"]
    O --> P["adapter.apply"]
    H -. "unchanged by a forward" .-> Q["state_dict() matches the checkpoint"]

    classDef stored fill:#e6f4ea,stroke:#137333,color:#111
    class H,Q stored
```

The derivation is per launch, so nothing widened or permuted is retained. The
kernel reads the registered bias bytes on every launch, so an in-place
`bias.data.fill_()` is observed without a version counter. The registered
buffer is the checkpoint value; a repeated forward, a dtype switch, and a
re-save all see the same tensor.

## Kernel change

`marlin_template.h` staged the bias with the 16-bit `scalar_t` and added
`Dtype::num2float(...)` values to the accumulator. The stage is now FP32:

| Stage | Before | After |
| --- | --- | --- |
| shared-memory extent (`sh_bias_size`) | `thread_n_blocks * 16 / 8` int4 | `thread_n_blocks * 16 / 4` int4 |
| fetch | one `cp_async4` of 8 columns | a scalar gather that maps each padded tile column back through the fixed 32-column permutation; padded columns read zero |
| register fragment | `FragS frag_bias[2][4]` of `half2` | none; the epilogue reads the staged FP32 bias from shared memory |
| epilogue add | `Dtype::num2float(scalar_t)` | the FP32 value directly |

The FP32 stage is twice the 16-bit extent, so it gets its own region after the
B/reduce union (`sh_bias = sh + sh_size_b_red_max`) instead of sharing the
union. The split-K reduction writes the union after the bias copy is issued;
placing the bias after the union means the wider stage can never overlap a
reduction write. The host model in `get_kernel_cache_size()` must mirror both
halves: `sh_bias_size = tb_n * 4` bytes and
`tmp_size = max(sh_b, sh_red) + sh_bias_size`. The `g_idx` stage is likewise
`tb_k / 4` int4, i.e. `tb_k * 4` bytes per pipeline stage.

The caller passes the checkpoint-order bias at its logical width; `size_n` may
be the padded width. `gptq_marlin.cu` widens a half/bfloat16 `b_bias` to FP32
once per call and records that temporary on the stream, so an existing caller
that still passes a 16-bit bias keeps working without a narrowing step. An FP32
operand is used as is.

## Fusion

A fused Marlin executor concatenates the padded N tiles of its sources. Each
source contributes its own padded bias slice, so `_FusionGroup` pads each term
before concatenating and records `_marlin_bias_padding = (numel, numel)` on the
fused view. `_share_operands` publishes those already-padded slices; the native
bias stage permutes the concatenated vector once. `remove()` restores the
checkpoint-order buffer and re-reports the padded width, so a later standalone
forward pads exactly once.

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| FP32 bias `-65536`, FP16 forward | buffer rewritten to `-inf`; output `-inf` | FP32 value kept; output is the finite cancellation |
| FP32 bias `65520` (FP16 overflow midpoint) | `inf` | preserved |
| FP32 bias `-1e-45` (FP16 underflow) | `0` | preserved |
| checkpoint at FP32, loaded with FP16 model dtype | narrowed by the loader | kept, and the launch operand is FP32 |
| save after a forward | published the permuted runtime buffer | publishes the checkpoint tensor |
| tile-misaligned N (`288 -> 320`) | padding baked into the buffer | padding applied only to the launch operand |
| layer without a bias | no `bias` buffer | no `bias` buffer, `_kernel_bias` returns `None` |

Not verified here: a Machete or Swordfish bias, which reads `output.add_(bias)`
after the kernel already rounded the product. Those kernels keep the activation
width for the bias intentionally and are outside this change.

## Validation

`tests/kernels/test_marlin_bias_epilogue.py` covers, for `MarlinLinear` and
`AwqMarlinLinear`, FP32 and BF16 sources at `-65536`, `-65520`, `65504`,
`65520`, `-100000`, `-1e-45` and `0`:

* `post_init` keeps the source dtype, order and value;
* `forward` cancels `-65536` against `128 * 512` in FP16 with a finite result
  and leaves the stored buffer bit-identical;
* the operand keeps checkpoint order and logical width for aligned and
  tile-misaligned shapes, and a distinct per-column bias lands on its own
  output column;
* a `bias.data.fill_()` between forwards is observed by the next launch;
* the derivation is call-local.

`tests/test_marlin_jit.py` pins the storage and launch dtypes, and
`tests/module_tree/test_fusion_kernel_backends.py` keeps the fused path equal to
the unfused one.

## Checkpoint scale precision

Native Marlin requires the activation and its scale operands to have the same
dtype. Previously it narrowed FP16 scales on the first BF16 forward. With a
checkpoint scale of 1 + 2⁻¹⁰ and an FP32 bias of −2048, the reduction from
codes of 9, zero points of 8, and 128 activations of 16 rounded to 0 instead of 2.

Both Marlin wrappers now check the scale conversion before transforming the
checkpoint layout. Exact conversions retain the native packed path. If the
conversion changes a scale, the module keeps its original packed layout.
Its Triton or portable decoder reconstructs the weights in FP32 for one
forward. The shared Torch epilogue accumulates the bias before output
rounding. Dense weights are released after that operation. A module using
this route is ineligible for a fused Marlin projection.

```mermaid
flowchart TD
    A["Packed GPTQ or AWQ checkpoint"] --> B{"Scale conversion to the configured activation dtype is exact?"}
    B -- Yes --> C["Pad and repack for native Marlin"]
    C --> D["Native packed matmul and wide bias epilogue"]
    B -- No --> E["Keep original packed checkpoint layout"]
    E --> F["Decode an FP32 weight for this forward"]
    F --> G["FP32 matmul, bias, and cast to activation dtype"]
```
