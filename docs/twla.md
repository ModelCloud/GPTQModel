# TWLA ternary weights with low-bit activations

TWLA is a calibrated post-training quantizer that stores every linear weight as
a ternary code `{-1, 0, +1}` with a per-group scale and shift, and can also
quantize the layer input to 2/4/6/8 bits. It targets the W1.58A16 and W1.58A4
regimes, where ordinary 2-bit GPTQ collapses.

- Paper: [TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via
  Post-Training Quantization](https://arxiv.org/abs/2606.13054) by Zhixiong
  Zhao, Zukang Xu, Zhixuan Chen, Xing Hu, Zhe Jiang, and Dawei Yang
  (ICML 2026).
- Reference implementation: [Kishon-zzx/TWLA](https://github.com/Kishon-zzx/TWLA).
- GPT-QModel implementation: `gptqmodel/quantization/twla.py`,
  `gptqmodel/nn_modules/qlinear/twla.py`, and
  `gptqmodel/looper/twla_processor.py` (clean-room implementation from the
  paper's algorithms; no reference code is copied).

TWLA is a native GPT-QModel method. Its checkpoint stores the packed ternary
payload, the two Kronecker rotation factors, and the per-group metadata, so it
loads only through `GPTQModel.load`.

## Method

TWLA has three parts. The first two run per linear layer during calibration;
the third runs once over the whole model.

### E2M-ATQ: Euclidean warm start then manifold relocation

One layer's weight is modeled as `W = mu * 1^T + diag(alpha) * T` with
`T in {-1, 0, +1}` and one `mu`, `alpha` per output row (per quantization
group).

Stage I minimizes the Frobenius objective with coordinate descent:

```
mu    <- mu + mean(W - mu * 1^T - diag(alpha) * T)     # residual-mean correction
alpha <- sum(T * (W - mu)) / sum(|T|)                  # support-aware least squares
T     <- argmin_{t in {-1,0,+1}} (W - mu - alpha * t)^2 # per-entry ternary step
```

The initial pattern uses the TWN threshold `0.75 * mean(|W - mu|)`; every later
pattern uses the element-wise argmin above, which makes the loop a monotone
coordinate descent (paper appendix B.1).

Stage II freezes `T` and solves, per row, the two-by-two system induced by the
calibration second moment `S = X^T X`:

```
[ t^T S t   t^T S 1 ] [alpha]   [ t^T S w ]
[ 1^T S t   1^T S 1 ] [ mu  ] = [ 1^T S w ]
```

The system is solved in float64 after the paper's moment regularization
`S <- S + lambda * Tr(S)/m * I`, with a conservative fallback to the Stage I
values when the Gram determinant is numerically degenerate.

### KOTMS: Kronecker orthogonal tri-modal shaping

KOTMS rotates the weight into a coordinate system whose distribution matches
the ternary codebook. The rotation is a Kronecker product of two small
orthogonal factors, `R = R1 (x) R2`, parameterized by the Cayley transform
`R_k = (I + A_k)^-1 (I - A_k)` of a skew generator `A_k = S_k - S_k^T`, so both
factors stay exactly orthogonal during optimization.

Packed TWLA layers require both dense FP32 factors to be at most 1024 by 1024,
including the identity factors stored when `kotms=False`. Widths greater than
`1024 ** 2` fail before factorization. For smaller widths, the closest divisor
to the square root gives the balanced pair. If even that pair exceeds the
limit, quantization and packed checkpoint loading reject the width.

| Projection | Previous behavior | Current behavior |
| --- | --- | --- |
| Packed TWLA | Built and stored the balanced factors at any supported packed width | Checks the factor dimensions before calibration or buffer allocation |
| Capture-only | Built a temporary packed payload and identity factors | Replays the dense weight and omits the unused packed payload |

```mermaid
flowchart TD
    A["TWLA solver task"] --> B{"Capture-only projection?"}
    B -->|Yes| C["Replay the dense weight"]
    B -->|No| D["validate_kotms_rotation_width"]
    E["TwlaTorchLinear and checkpoint tensor rules"] --> D
    D --> F{"Width and balanced factors fit?"}
    F -->|Yes| G["Use the existing balanced pair"]
    F -->|No| H["Report the unsupported width"]
```

The shaping objective is a symmetric three-component Gaussian mixture over the
rotated rows, with anchors `{-c_i, 0, +c_i}` and a zero-mass regularizer:

```
L_TriGMM = -mean_{i,j} log[ pi+ N(z; +c_i, s_i^2) + pi0 N(z; 0, s_i^2) + pi- N(z; -c_i, s_i^2) ]
L_shape  = L_TriGMM + beta * mean_i (mean_j r_ij0 - rho)^2
```

where `r_ij0` is the posterior responsibility of the central component. The
factors are optimized with Adam for at most `kotms_iters` steps at `kotms_lr`.
The loop stops early once the objective has failed to improve by more than the
absolute `kotms_tol` for `kotms_patience` consecutive steps, so a layer that
converges before the cap does not pay for the remaining steps. The TriGMM loss
has a scale-dependent Gaussian normalizer, but its step-to-step differences do
not, so the threshold is scale invariant. Set `kotms_tol=0` to run the exact
fixed-step schedule.

The loop tracks the best objective and stale-step count on the device and reads
the stop flag every second step, so a plateau stops within one step of the
`kotms_patience` window without synchronizing on every Adam step.

The same rotation is applied to the layer input at inference. Because a
Kronecker product of orthogonal factors is orthogonal, the full-precision
function is preserved:

```
<L X R, L W R> = <X, W>
```

The calibration second moment is rotated analytically,
`S' = K S K^T` with `K = L (x) R^T`, so the ternary solve sees the metric of the
deployed activation path. `kotms_guard` compares the E2M objective with and
without the learned rotation and keeps the identity when the shaped rotation is
worse for that layer; `kotms_guard=False` runs the unguarded paper schedule.
When the layer has no GPTQ error feedback (no calibration Hessian), the
guard's winning E2M result is exactly the final block pass, so it is reused
instead of recomputed.

### ILA-AMP: inter-layer aware activation mixed precision

For per-group activation quantization, the range reduction reads complete
groups and the partial tail in their original storage. The quantization
buffer still pads the tail to a whole group.

```mermaid
flowchart LR
    A["Before: input with a partial group"] --> B["Pad the full input separately for min and max"]
    C["Now: input with a partial group"] --> D["Reduce the complete groups and the actual tail"]
    B --> E["Fit per-group ranges"]
    D --> E
```

Activation quantization is per-token and per-group: each row is split into
groups that mirror the weight groups (`group_size`), and every group resolves
its own asymmetric range `[min, max] * act_clip`.  A whole-row range collapses
the small groups as soon as one outlier shares the row, which is why the
deployed kernel keeps the resolved step local to a group.

ILA-AMP assigns each decoder layer an activation width from `{2, 4, 6, 8}`
under a global average-bit budget. It measures the validation NLL of one layer
at a time (unary cost) and of adjacent layer pairs (interaction cost) relative
to an 8-bit baseline, then solves the chain-structured objective exactly with
dynamic programming over the cumulative budget.  The validation forward scores
one sequence at a time so the logits of a long batch never materialize at once.
The search runs on the model's existing single device; it does not promote a
CPU-resident model to CUDA.  Place the model on a GPU before quantization when
GPU scoring is wanted.  See [TWLA ILA-AMP validation search scratch](kernel-scratch-lifecycle.md#twla-ila-amp-validation-search-scratch).

## Control flow

The feedback loop borrows the current block from the private FP32
projection. Local updates stay within that block. Cross-block feedback
updates the disjoint columns that have yet to be fitted.

```mermaid
flowchart LR
    A["Before: owned projection workspace"] --> B["Clone each block before feedback"]
    C["Now: owned projection workspace"] --> D["Borrow the current block as a view"]
    B --> E["Update the current block and future columns"]
    D --> E
```

The diagram shows how a TWLA quantization run differs from the shared GPTQ
run. Steps marked **TWLA** are the new paths.

```mermaid
flowchart TD
    A[Calibration capture] --> B[Per-module preprocess]
    B --> C{shapes and config valid?}
    C -- no --> X[raise before solving]
    C -- yes --> D[TWLA solver: finalize Hessian]
    D --> E[E2M-ATQ: Stage I Euclidean warm start]
    E --> F[E2M-ATQ: Stage II float64 metric relocation]
    F --> G{KOTMS enabled?}
    G -- no --> H[identity rotation]
    G -- yes --> I[learn L and R by TriGMM shaping]
    I --> J[rotate S analytically]
    J --> K{guard: rotated E2M objective better?}
    K -- no --> H
    K -- yes --> L[keep rotated weight and S]
    H --> M{GPTQ feedback available?}
    L --> M
    M -- yes --> N[Read inverse diagonal validity once and apply GPTQ error feedback across blocks]
    M -- no --> O[reuse the guard's winning E2M result]
    N --> P[pack ternary words and FP16 scales/shifts]
    O --> P
    P --> Q[rotate the replay reconstruction back to the model frame]
    Q --> R[install replay weight for the next layer's capture]
    P --> S[pack TwlaTorchLinear]
    S --> T{ila_amp?}
    T -- no --> U[finalize]
    T -- yes --> V[NLL search plus DP over layer bit widths]
    V --> U
```

The replay step matters: calibration replay feeds a plain `F.linear` with the
*unrotated* activation, while the deployed kernel rotates its input. The replay
weight is therefore the inverse rotation of the packed weight. Leaving it in
the rotated frame silently corrupts every later layer's calibration input.

The inverse-factor diagonal stays fixed through TWLA's sequential GPTQ
feedback. `twla_block_quantize` computes its validity mask before the first
group and reads the mask in bulk. Valid columns still divide by the original
device scalar. Zero and nonfinite diagonals still skip feedback.

| Mechanism | Before | After |
| --- | --- | --- |
| CUDA diagonal validity | Scalar host reads inside every column update | One bulk host transfer before the sequential pass |
| Calibration-free path | The pass had no inverse-factor checks | The pass skips validity preparation when no factor is supplied |

The block pass also removes per-block Python dispatch without changing the
operation order:

| Mechanism | Before | After |
| --- | --- | --- |
| GPTQ column feedback | Python loop over every block column | Native sequential CPU/CUDA/ROCm kernel; CUDA/ROCm blocks wider than 1024 columns are split into consecutive 1024-column chunks inside the launcher |
| Final feedback block | Ran the full feedback pass although no trailing columns remain | Skipped because `w` is not returned and no later block reads those columns |
| Torch feedback fallback | One full `[rows, tail]` FP32 product per column | Rank-one updates process rows in chunks under an 8 MiB product budget |
| Calibration-free groups | One E2M call per group, even when groups are independent | Complete groups flattened into bounded chunks and evaluated with one E2M call per chunk |
| Metadata rounding | One status read per block | One status read per batched chunk; partial groups and calibrated blocks stay per block |

The native feedback kernel keeps the per-element operation order of the
Python loop, including invalid-diagonal skips and disabled FMA contraction.
The batched E2M path applies the same row-wise solve and metadata rounding to
each group; the row budget only controls how many independent groups share a
launch. Workspaces with non-unit column stride keep the original per-group reductions
and Torch feedback. Partial groups and blocks with a calibration second moment retain the
per-block path.

### Native column-feedback contract

| Field | Contract |
| --- | --- |
| Operation | Sequential GPTQ column feedback for one TWLA block: consume columns `[start, end)` in order, subtract each valid column's quantized error times the matching upper-factor row from columns at and beyond `end`, and skip the final block where `end == cols`; columns inside `[start, end)` are intermediate scratch |
| Regimes | Quantization-time only; every layer width and row count admitted by the dispatch domain below |
| Dispatch domain | `twla_block_quantize` with a finite-width float32 `hinv` on CPU or CUDA/ROCm; CPU and CUDA/ROCm accept any block width, and CUDA/ROCm splits blocks wider than 1024 columns inside the launcher. Other device types and `use_native_feedback=False` use the Torch fallback |
| Layouts | `work` `[rows, cols]` and `recon` `[rows, count]` have unit column stride. Work rows must be disjoint and work storage must be separate from both inputs. `hinv` `[cols, cols]` may be row- or column-major; `work` and `recon` share one device |
| Numerics | Bit-exact with the Torch fallback: each element keeps the eager multiply-then-subtract order with FMA contraction disabled; invalid or nonfinite diagonals skip their column exactly as the Torch loop does; wide-block chunks and row-chunked fallback updates preserve that order |
| Determinism | Rows are independent; the column order is fixed; no atomics or cross-row reductions |
| Arch coverage | CPU, NVIDIA CUDA and AMD ROCm builds use the same scalar arithmetic; the JIT compiles for the host's selected CUDA/ROCm target and does not claim unvalidated architectures |
| Resources | CPU scratch is one value/error pair per block column per worker; each CUDA/ROCm launch uses static shared memory `4 * 1024 + 1024` bytes with no global scratch; the Torch fallback bounds its rank-one product to an 8 MiB row-chunk budget |
| Runtime | Launches on the caller's current CUDA/HIP stream under a device guard and checks the launch status; no graph-capture declaration (quantization-only path) |
| Selectability | Pass `use_native_feedback=False` to `twla_block_quantize` for the Torch fallback; CUDA/ROCm blocks of any width stay native |

Scratch lifetimes and measurements are in [TWLA column-feedback scratch](kernel-scratch-lifecycle.md#twla-column-feedback-scratch).

### Quantization scratch bounds

`twla_block_quantize` returns its reconstruction through the same mutable
weight clone that the feedback pass updates, instead of allocating a second
full-layer FP32 plane.  E2M Stage I reuses one row-product scratch beside the
centered weights and ternary codes; `pack_trits` tiles its INT64 widening
under an 8 MiB budget; and `quantize_activation` converts and pads a partial
group into one owned FP32 buffer.  The operation order and outputs are
unchanged.  See [TWLA quantization scratch](kernel-scratch-lifecycle.md#twla-quantization-scratch)
for the before/after diagrams, peak measurements and regression nodes.

## Checkpoint layout

Per quantized linear, stored in safetensors:

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `qweight` | `[in_features // 16, out_features]` | int32 | 16 two-bit ternary lanes per word |
| `scales` | `[num_groups, out_features]` | float16 | per-group scale `alpha` |
| `shifts` | `[num_groups, out_features]` | float16 | per-group shift `mu` |
| `g_idx` | `[in_features]` | int32 | contiguous group index, `column // group_size` (all zero for `group_size=-1`) |
| `twla_l` | `[dim_l, dim_l]` | float32 | left Kronecker factor |
| `twla_r` | `[dim_r, dim_r]` | float32 | right Kronecker factor |
| `twla_enabled` | scalar | int32 | `1` when the rotation is not identity |
| `act_bits` | scalar | int32 | per-module activation width |
| `act_clip` | scalar | float32 | per-group activation range multiplier |

The effective weight rate is `log2(3) ~= 1.58` bits plus the group metadata
(`2 * 16` bits per `group_size` weights) and the rotation overhead
(`dim_l^2 + dim_r^2` FP32 values per layer).

Both packing and checkpoint initialization validate the canonical
`g_idx` map. The last group may be shorter than `group_size`. This check
keeps the saved map consistent with the positional grouping in both
portable and native forward paths.

```mermaid
flowchart LR
    A["Before: round a block's metadata"] --> B["Read scale, shift, and underflow flags"]
    C["Now: round a block's metadata"] --> D["Read one status with both error conditions"]
    B --> E["Reject invalid metadata before feedback"]
    D --> E
```

## Configuration

```python
from gptqmodel.quantization.config import TWLAConfig

config = TWLAConfig(
    bits=2,
    group_size=128,          # or -1 for one group per output row
    sym=False,
    desc_act=False,
    e2m_iters=15,
    kotms=True,
    kotms_iters=100,
    kotms_lr=0.01,
    kotms_guard=True,
    kotms_tol=1e-3,          # absolute objective-improvement floor for early stop
    kotms_patience=5,        # stale steps before stopping
    act_bits=16,             # 16, 2, 4, 6 or 8
    act_clip=1.0,
    ila_amp=False,
    ila_amp_rows=4,          # validation sequences for the NLL search
    ila_amp_seq_len=1024,    # tokens per validation sequence
)
```

`TWLAConfig` rejects `activation`, `gptaq`, `foem`, `g2ptq`, `jointq`,
`moequant`, enabled `gsq`, `static_groups`, `act_group_aware`, and
`mock_quantization`; those are separate pipelines that do not compose with the
ternary solve. `ila_amp=True` forces `offload_to_disk=False` because the NLL
search needs the live quantized model.

`group_size=-1` uses one group per output row. The packed layout requires
`in_features % 16 == 0` and `group_size` to be `-1` or a positive multiple of
16.

## Device support

`TwlaTorchLinear` is a portable Torch kernel declared for `DEVICE.CPU`,
`DEVICE.CUDA` (NVIDIA) and `DEVICE.ROCM` (AMD). The same checkpoint loads on
either GPU family. On a measured GPU family the forward uses a fused Triton
ternary GEMM; CPU, unmeasured GPU families and compiled traces keep the
portable Torch loop. Neither path keeps a dense weight copy.

The portable loop keeps the accumulator in FP32 when the activation magnitude
and the per-coefficient bound from FP16 scales and shifts leave room for the
full dot product. Above that bound, it widens the group products and the
cross-group sum before adding the bias. Compiled forwards keep the selection
on the live activation.

```mermaid
flowchart TD
    A["TwlaTorchLinear.forward"] --> B{"Fused device and layout?"}
    B -->|Yes| C["Fused ternary GEMM"]
    B -->|No| D{"FP32 product range safe?"}
    D -->|Yes| E["FP32 group products"]
    D -->|No| F["FP64 group products"]
    E --> G["Accumulate groups and add bias"]
    F --> G
    G --> H["Round once to activation dtype"]
```

## Forward dispatch

A small nonzero activation step uses the existing affine grid arithmetic in
FP64, then returns to the ordinary activation dtype. An exactly constant
group reconstructs its clipped minimum directly.

```mermaid
flowchart LR
    A["Before: span at or below epsilon"] --> B["Reconstruct the whole group as its minimum"]
    C["Now: activation step below epsilon"] --> D{"Exactly constant?"}
    D -->|Yes| E["Reconstruct its clipped minimum"]
    D -->|No| F["Round the affine grid in FP64"]
```

For FP16 input with KOTMS enabled, the two activation rotations use FP32.
CPU carries those values through the decoded FP32 matmul and rounds the
visible output to FP16. On a fused device, the native path retains its usual
FP16 tensor-core reduction for ordinary rows. A device-side mask selects
rows whose rotated values overflow or round a nonzero coefficient to zero in FP16 and
recomputes only those rows from the original FP32 rotation. Both paths add
the checkpoint bias before output rounding.

```mermaid
flowchart TD
  A["TwlaTorchLinear.forward: FP16 input with KOTMS"] --> B["apply_kronecker in FP32"]
  B --> C{"_can_use_fused?"}
  C -- No --> D["_forward_torch in FP32"]
  C -- Yes --> X{"Native CUDA narrowing available?"}
  X -- Yes --> Y["One CUDA block per row"]
  X -- No --> Z["Bounded Torch chunks"]
  Y --> E["twla_gemm: FP16 tensor-core pass and range mask"]
  Z --> E
  E --> F{"Does a row have a coefficient outside the usable FP16 range?"}
  F -- No --> G["Keep ordinary result"]
  F -- Yes --> H["Recompute and replace flagged rows from wide activations"]
  D --> I["Visible FP16 result"]
  G --> I
  H --> I
```

| Stage | Before | After |
| --- | --- | --- |
| FP16 KOTMS activation | Each rotation product rounded to FP16 | Rotation is FP32 through activation processing |
| Range mask | Triton through 65536 columns, then a tiled Torch fallback | CUDA narrows and flags each row in one pass for all widths. ROCm and missing CUDA bindings use bounded Torch chunks. |
| Fused FP16 reduction | Read all rotated values as FP16 | Preserve the usual FP16 result for ordinary rows and replace range-risk rows before their visible output |

The CUDA narrowing kernel reads FP32 activations using 64-bit strides on the
input device's current stream. Aligned contiguous rows use four-value loads
and stores. Scalar accesses handle odd widths, unaligned and strided views.
A block-wide vote flags any FP16 infinity or nonzero input rounded to zero,
including underflow at the halfway point. Signed zero stays unflagged.
The contiguous FP16 output and one boolean per row are the only global
allocations on this path. The [rotation tests](../tests/kernels/test_twla_torch_gpu_gemm.py)
also verify replay after input changes.

On NVIDIA GB10, the complete `twla_gemm` call with FP16 rotation was faster
for 1, 16 and 512 rows at both 1024 and 4096 input features (128 outputs,
group size 128). At width 4096, a single row fell from 197.79 to 185.34 µs
and 512 rows from 261.54 to 248.82 µs. These are alternating-order CUDA
event medians over 30 runs per implementation after five warmups. The
ternary GEMM kernel itself was unchanged. ROCm timings remain unverified.

The fused kernel decodes the packed words, applies the per-group scale and
shift, and runs the contraction in one launch. The portable loop stays as the
control path and as the fallback for targets whose launch has not been
measured.

```mermaid
flowchart TD
    A[forward] --> B[flatten rows]
    B --> C{KOTMS enabled?}
    C -- yes --> D[rotate activation]
    C -- no --> E[activation unchanged]
    D --> F{act_bits < 16?}
    E --> F
    F -- yes --> G[quantize activation per group]
    F -- no --> H[keep activation]
    G --> I{fused GPU path available?}
    H --> I
    I -- yes --> J[fused ternary GEMM<br/>decode + scale/shift + GEMM]
    I -- no --> K[portable per-group loop]
    J --> L[bias once in the accumulator dtype<br/>single output cast]
    K --> L
```

The fused path requires a CUDA/ROCm activation in FP16, BF16 or FP32, Triton,
a measured tuning family, and no active Dynamo trace. The portable path
remains the control and the CPU path.

| Stage | Portable loop | Fused path |
| --- | --- | --- |
| Decode | one `unpack_trits` per group (32 for `group_size=128`, `in_features=4096`) | inside the GEMM, one bounded K tile at a time |
| Product | one matmul per group | one launch with scale and shift applied to each decoded weight tile before multiplication |
| Output | one FP32 `add_` per group | FP32 accumulation for FP16 activations, FP64 accumulation for BF16 and FP32 activations |
| Weight storage | packed INT32 words + FP16 scales/shifts | unchanged; no dense weight |

The fused kernel uses narrow weight components for the FP16 and BF16
tensor-core products. Before a BF16 or FP32 tile could overflow an FP32
reduction, it computes that tile in FP64 directly from the packed words.
Each K tile stays within one group, and the bias is added once before casting
the output to the activation dtype.

### Bounded forward and GEMM scratch

`TwlaTorchLinear.forward` bounds every transient working plane while keeping
decode launch counts unchanged. On the fused path, KOTMS rotation and
activation quantization process bounded row chunks (at least 1024 rows for a
rotated prefill, a 16 MiB rotation-plane budget, and a 64 MiB activation
quantization budget); each chunk writes into the preallocated output slice.
Decode batches fit one chunk, and a single-chunk call returns the fused
output directly. On the portable path, single-group layers tile the decoded
weight by output columns under a 32 MiB budget (a contiguous row-major tile
for CUDA prefill, the transposed tile for decode and CPU) and write final
output tiles without a full FP32 output cast plane. Grouped layers accumulate
with `addmm_` into one output plane instead of a full matmul result. The
`needs_wide` check reads bounded row slices. `twla_gemm` with
`fp16_rotation=True` splits its FP16 narrowing plane under a 16 MiB budget,
so direct callers are bounded too.

| Stage | Before | After |
| --- | --- | --- |
| KOTMS rotation | Two full FP32 activation planes | Two bounded row-chunk planes |
| Activation quantization | One full FP32 work plane | Chunked when the full plane exceeds 64 MiB |
| Portable per-channel weight | Full `[out, in]` FP32 plane | Output-column tile bounded by 32 MiB |
| Portable grouped accumulation | Full temporary matmul plane | In-place `addmm_` accumulation |
| FP16 rotation repair | Full FP16 narrowed plane | 16 MiB row chunks |

The scratch lifetimes, Mermaid flow diagrams, and measured RTX 4090
before/after peaks and latencies are in
[TWLA inference scratch](kernel-scratch-lifecycle.md#twla-inference-scratch).
Fused outputs and grouped portable outputs are bitwise unchanged; the
portable per-channel column tiling changes only the BLAS tile width and stays
within the FP64-oracle normalized `1e-6` gate for FP32 outputs and the
`2e-3` per-element gate for FP16 outputs.

### Apple Silicon MLX/Metal

`MlxTWLALinear` transfers the packed INT32 ternary words, per-group scales
and shifts, and the two Kronecker factors unchanged. It applies the optional
rotation and per-group activation quantizer with MLX ops. A single-group
layer (`group_size` -1) runs a fused Metal GEMV up to 48 tokens; a grouped
layer runs it up to 16, where the per-group loop starts to lose to decoding. A
SIMD group shares an output column, each lane decodes a strided slice of the
packed trits, and the group reduces the per-group partials. Wider batches
decode one group at a time and multiply it on Metal. The packed weight is
never expanded to a dense layer.

On an M5 Ultra with a synthetic `K=N=4096`, 2-bit ternary, group-128 layer
without rotation and `act_bits=16`, median of 30:

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.05 ms | 3.59 ms | **0.24 ms** | **14.7x** |
| 8 | 12.34 ms | 4.13 ms | **0.30 ms** | **13.8x** |
| 16 | 13.25 ms | 3.94 ms | **0.56 ms** | **7.0x** |
| 48 | 14.09 ms | 4.03 ms | **1.35 ms** | **3.0x** |
| 128 | 15.94 ms | 4.48 ms | **1.48 ms** | **3.0x** |

The fused path is 5.0x faster than the former group loop at one token, 4.3x
at eight and 2.3x at sixteen. It matches the Torch FP32 reference at relative
L2 `2.2e-7`, `2.9e-7` and `2.9e-7`; the 48-token and 128-token dense paths
stay at `7.1e-4`.
With KOTMS rotation the path stays at relative L2 `1.9e-3`; with 4-bit
activation quantization it stays at `1.7e-2`. See
[MLX runtime](mlx-runtime.md#twla-linear-dispatch).

## Measured results

WikiText-2 perplexity on `Qwen/Qwen2.5-1.5B-Instruct`, 16 x 1024 calibration
tokens and 4 x 2048 evaluation tokens. Every quantized row is reloaded from
the saved safetensors checkpoint before scoring. `gptq` is 2-bit asymmetric
GPTQ read through the portable Torch kernel; `twla-*` rows use
`group_size=128`, 15 E2M iterations and 100 KOTMS iterations.

| Configuration | PPL | vs GPTQ W2A16 |
| --- | ---: | ---: |
| FP16 | 10.74 | -99.93% |
| GPTQ W2A16 | 15610.15 | — |
| TWLA W1.58A16, no KOTMS | 384.54 | -97.54% |
| TWLA W1.58A16 | 123.22 | -99.21% |
| TWLA W1.58A4, uniform | 358.84 | -97.70% |
| TWLA W1.58A4-MP (ILA-AMP) | 176.83 | -98.87% |

ILA-AMP assigned 6 bits to the first two layers, 2 bits to layers 14 and 17,
and 4 bits to the remaining 24 layers (budget 112, average 4). At the same
average activation budget it halves the uniform-A4 perplexity (176.83 vs
358.84).

Cross-device check of the same recipe on ROCm:

| Configuration | PPL |
| --- | ---: |
| FP16 | 10.74 |
| TWLA W1.58A16 | 213.26 |
| TWLA W1.58A4, uniform | 322.17 |

The unquantized score matches the CUDA run to 0.006%, which is the
device-support signal. The ternary checkpoints differ because the calibration
Hessian is accumulated by a different BLAS implementation, and a 1.58-bit
solve is sensitive to its rounding; the ROCm run also spread quantization
across four devices.

These are small-calibration numbers: 16k calibration tokens on a 1.5B model is
well below the paper's budget, so absolute values are not comparable to the
paper's tables. The equal-calibration comparison is the signal: TWLA W1.58A16
is about 127x lower perplexity than 2-bit GPTQ, KOTMS contributes a 3.1x
improvement over the same solver without it, and ILA-AMP halves the
uniform-A4 loss at the same average budget.

### Per-shape throughput

Synthetic packed checkpoints, `group_size=128`, FP16, median of 30 iterations
after 10 warmup calls. `portable` is the per-group Torch loop; `fused` is the
single-launch ternary GEMM. Decode rows are 1 and 16 tokens; prefill rows are
512 and 2048 tokens.

| in_features | out_features | rows | portable ms | fused ms | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 4096 | 1 | 4.783 | 0.091 | 52.5x |
| 4096 | 4096 | 16 | 4.782 | 0.086 | 55.9x |
| 4096 | 4096 | 512 | 6.300 | 0.479 | 13.2x |
| 4096 | 4096 | 2048 | 13.569 | 1.748 | 7.8x |
| 4096 | 11008 | 1 | 5.614 | 0.123 | 45.6x |
| 4096 | 11008 | 16 | 5.711 | 0.124 | 46.2x |
| 4096 | 11008 | 512 | 10.577 | 1.201 | 8.8x |
| 4096 | 11008 | 2048 | 33.101 | 4.495 | 7.4x |

Reproduce with:

```bash
python scripts/benchmark_twla_gemm.py --device cuda:0 --dtype float16
```

The fused kernel is not a full dense GEMM: the packed weight is read once per
output tile and decoded in registers. The portable loop remains the reference
for numerical tests and the fallback when Triton or a measured launch is
unavailable.

## Deviations and limits

- Stage I's ternary step uses the appendix's element-wise argmin rather than
  the TWN threshold the main-text pseudocode repeats. Both start from the same
  pattern; the argmin makes each iteration monotone.
- The TriGMM anchors are computed from the centered row (`c = mean|z - mean z|`)
  with a shared outer-component width proportional to `c`, following the
  reference implementation's behavior. The paper's appendix writes `c` from the
  raw row and a single `std` width; that variant measured slightly worse on
  every probed layer, so the centered form is the default.
- The reference implementation additionally splits each block into a salient
  column set quantized with a two-basis (nine-level) ternary code and the rest
  with plain ternary. That structural search is not part of the paper's
  Algorithm 3 and is not implemented here; every weight uses one ternary code.
- `desc_act` (activation-order permutation) and group-aware activation
  reordering are rejected: both permute columns, which breaks the fixed
  Kronecker reshape.
