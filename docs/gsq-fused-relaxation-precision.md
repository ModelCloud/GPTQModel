# GSQ fused relaxation precision contract

The staged GSQ relaxation has two implementations of the same equations: the
eager Torch autograd function `_ScalarRelaxation` in
`gptqmodel/quantization/gsq_training.py`, and the optional fused kernel
`_GSQCudaRelaxation` in `gptqmodel/quantization/gsq_cuda_relaxation.py`. The
fused kernel is compiled at runtime with NVRTC on NVIDIA and HIPRTC on AMD, and
is what production training runs when the platform allows it.

The two paths must produce the same number, so the fused kernel reproduces the
eager dtype decisions rather than choosing `float` because it happens to be
convenient. Eager's decisions come from the dtypes it actually hands to each
operation, not from the model dtype:

| Stage | Eager dtype source | Contract |
| --- | --- | --- |
| Gumbel draw `-log(-log(u + 1e-8) + 1e-8)` | `uniform` tensor | `uniform`'s dtype (BF16 for a BF16 model) |
| Exponent `(logits * multiplier + noise) / temperature` | `_ScalarRelaxation._compute_dtype` | FP32 for FP16/BF16 logits, logits dtype otherwise |
| `softmax(0)` probability | exponent | the exponent's dtype, saved for backward |
| `expected` and output | FP32 `initial`/`scales` | FP32 |
| Logit gradient | `_compute_dtype(expected.dtype)` | FP32 for a half-precision model |

```mermaid
flowchart TD
    A["cuda_relaxed_scalar_weights: validate dtype, layout, geometry"] --> B{"initial is None or empty geometry?"}
    B -- Yes --> E["Return None so GSQScalarTrainingModule.forward uses eager"]
    B -- No --> C["_GSQCudaRelaxation.forward allocates probability as FP32"]
    C --> D["gsq_forward: per-choice score"]
    D --> F{"logits dtype is FP32?"}
    F -- Yes --> G["noise = -logf -logf u plus eps, FP32"]
    F -- No --> H["bf16 noise chain from the BF16 uniform<br/>bf(bf(log(bf(u + eps))) ...)"]
    G --> I["score = (scaled + noise) / temperature in FP32"]
    H --> I
    I --> J["FP32 softmax over the five scores"]
    J --> K["store probability as FP32, accumulate shift_sum"]
    K --> L["expected = initial + shift_sum, output = expected times scale"]
    L --> M["gsq_backward reads the FP32 probability<br/>and writes logit gradients"]
    M --> N["gsq_scale_reduce reads grad_output and expected<br/>writes grad_scales without a full terms plane"]
    classDef fallback fill:#ffe8e8,stroke:#b30000,color:#111;
    class E fallback;
```

The BF16 branch above is deliberate. Eager computes `torch.log` on a BF16
`uniform` tensor, so `torch.log` rounds its result back to BF16 at each of the
two stages; `bf(bf(log(bf(u + eps))) ...)` reproduces exactly that rounding.
Removing it would make the fused path *more* precise than eager and break the
equality test in the other direction. Everything at or below the exponent,
however, must stay FP32.

## Before and after

Before #4357 the kernel applied `bf()` to the whole BF16 expression, including
the exponent, and stored the probability in a BF16 buffer.

| Element | Before (`bf(bf(bf(scaled) + noise) / temperature)`, BF16 probability) | After |
| --- | --- | --- |
| Exponent | rounded to BF16 (`27c6b7bd5:gptqmodel/quantization/gsq_cuda_relaxation.py:100`) | FP32, matching `_ScalarRelaxation._compute_dtype` |
| Probability buffer | `torch.empty_like(logits)`, BF16 for a BF16 model (`27c6b7bd5:gptqmodel/quantization/gsq_cuda_relaxation.py:459`) | `torch.empty(logits.shape, dtype=torch.float32, device=...)` |
| Backward probability read | `load_choice(probability, ..., fp32)`, so BF16 | direct `float` load |
| `expected` / output | BF16 probability fed an FP32 reduction | FP32 probability |

The backward scale reduction no longer materializes a full `[rows, columns]`
FP32 `scale_terms` plane. `cutlass_gsq_backward` writes only `grad_logits`, and
`cutlass_gsq_scale_reduce` computes the FP32 product `grad_output * expected`
and reduces it over each group in the same warp order as before. The scale
gradient is bitwise unchanged; the transient plane (`4 * rows * columns` bytes)
is removed. See [GSQ staged-training and fused-relaxation
scratch](kernel-scratch-lifecycle.md#gsq-staged-training-and-fused-relaxation-scratch)
for the old/new flow and measurements.

Measured on the `test_cuda_gsq_relaxation_matches_eager_forward_and_gradients`
geometry (3-bit, group size 32, 8x256 weights, BF16 logits, temperature 0.7,
multiplier 125): 218 of 2048 elements exceeded the `1e-4` forward tolerance with
a maximum absolute difference of `5.932e-4`. With the fix the forward difference
is `7.9e-9`, the logit gradient difference is `0`, and the scale gradient
difference is `9.5e-7`, all against the eager oracle.

## Failure and fallback contract

| Situation | Behaviour |
| --- | --- |
| No NVRTC/HIPRTC or unsupported geometry | `cuda_relaxed_scalar_weights` returns `None`; eager runs |
| `KernelConfig.gsq_disable_cuda_relaxation` | eager runs, and the HIPRTC backend is skipped too |
| `KernelConfig.gsq_disable_hip_relaxation` on AMD | eager runs while the CUDA backend stays eligible elsewhere |
| Empty rows or columns | `None`, so eager keeps its autograd contract |

## Eager fallback scratch

The eager `_ScalarRelaxation` path is used for W2, explicit draws
(`trusted_uniform=False`), empty geometry, and unavailable or disabled fused
backends. Its initialization and forward/backward now iterate 16 MiB row
chunks over the candidate planes, reuse the Gumbel-noise scratch in place and
take the module's `valid` mask directly instead of building a full masked copy
of `logits`. The saved probability and expected tensors remain full size
because they are the autograd save contract, and outputs/gradients are
unchanged. See [GSQ scalar-training initialization and eager-relaxation
scratch](kernel-scratch-lifecycle.md#gsq-scalar-training-initialization-and-eager-relaxation-scratch).

## Kernel contract

| Field | State |
| --- | --- |
| Operation | FP32 Gumbel-softmax relaxation over five scalar choices; forward returns `expected * scale`; backward returns logit gradient and per-group scale gradient by warp-reducing `grad_output * expected` |
| Regimes | Staged GSQ training only; `rows * columns` weight elements, five choices, BF16 or FP32 logits; no inference decode/prefill regimes |
| Dispatch domain | `cuda_relaxed_scalar_weights` requires a CUDA device, contiguous BF16/FP32 logits, FP32 initial/scales, matching uniform dtype, bool valid, positive integer group size, `[5, rows, columns]` logits/valid/uniform, `[rows, columns]` initial, `[rows, ceil(columns / group_size)]` scales, nonempty rows/columns and non-None initial; otherwise eager `relaxed_scalar_weights`. NVIDIA selects NVRTC/PTX, ROCm selects HIPRTC/HSACO when `torch.version.hip` is set. |
| Layouts | Contiguous `[5, rows, columns]` logits, valid and uniform; contiguous `[rows, columns]` FP32 initial, expected and output; contiguous `[rows, ceil(columns/group_size)]` FP32 scales and grad_scales; `grad_logits` matches the logits dtype and shape; probability is FP32 `[5, rows, columns]` |
| Numerics | FP32 exponent, softmax, expected and scale-term product; BF16 uniform keeps the two-stage BF16 log chain; NVRTC compiles with `--fmad=false`, HIPRTC with `-ffp-contract=off`; BF16 logit gradient within `rtol=2e-2, atol=2e-2`, FP32 logit and scale gradients within `1e-4`/`1e-5` of the FP64 oracle; forward within `1e-5` |
| Determinism | Per-element forward/backward with a fixed warp-order scale reduction; identical results across repeated runs; no atomics |
| Arch coverage | NVRTC PTX built and run on RTX 4090 (SM 89); HIPRTC source path is present but was not run here |
| Resources | Forward transient: probability `20 * rows * columns` bytes, expected and output `4 * rows * columns` bytes each. Backward transient: `grad_logits` (`rows * columns * logits element size`) and `grad_scales` (`rows * groups * 4`); no full `scale_terms` plane. No shared memory; no retained scratch after backward. The eager fallback bounds masked-logit, noise, scaled, probability and backward categorical planes to 16 MiB row chunks. |
| Runtime contract | Launches on the current Torch stream; no host synchronization in the kernels; no graph-capture claim; autograd entry only; empty geometry falls back to eager |
| Selectability | `KernelConfig(gsq_disable_cuda_relaxation=True)` forces eager; `gsq_disable_hip_relaxation=True` disables only the HIPRTC backend on ROCm; the eager reference is `relaxed_scalar_weights` |

## Tests

`tests/test_gsq_cuda_relaxation.py` holds the contract. The parameterized
`test_cuda_gsq_relaxation_matches_eager_forward_and_gradients` covers BF16 and
FP32 logits with several group sizes and sampling schedules, and now asserts that
both the eager and fused saved probabilities are FP32.
`test_cuda_bf16_relaxation_matches_eager_probability_and_exponent` pins the BF16
case directly: the fused probability must match an independent FP32 Torch oracle
that derives the BF16 noise chain from `uniform` itself, and the test also
demonstrates that re-rounding that probability to BF16 exceeds `1e-4`, so the
assertion cannot silently pass if the rounding returns.

`tests/test_gsq_memory_lifecycle.py` adds the FP64 oracle over tiny, ragged and
representative shapes for BF16 and FP32 logits, non-contiguous upstream
gradients, empty geometry, and the peak-memory gate that forbids the full
`scale_terms` plane.

`tests/test_gsq_training_scratch.py` pins bitwise candidate initialization
against the pre-chunk formula, an FP64 oracle for the eager fallback with
invalid candidate masks, and the bounded peak memory of initialization and
the eager forward+backward step.
