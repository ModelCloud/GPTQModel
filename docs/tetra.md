# Tetra 2-bit block quantization

Tetra ([arXiv:2609.35465](https://arxiv.org/abs/2609.35465)) stores one
24-weight block in a single 48-bit word. The word is a Leech-lattice point
`y_j = p + 2 c_j + 4 k_j` with `sum_j k_j == p (mod 2)`: `c` is one of the
4,096 Golay codewords, the three disjoint octads turn that code into a
64-state trellis, and a shared 4,096-row table stores the 2,048 cheapest rank
vectors of each parity class. Two gain levels and one scale per output row
finish the reconstruction, so a checkpoint needs about 2.0 bits per weight for
the quantized projections.

This page documents how GPT-QModel builds the tables, quantizes, stores and
executes a Tetra checkpoint. The implementation is derived from the paper; no
reference source was copied.

## Quantization flow

```mermaid
flowchart LR
    A["Before: FP32 input"] --> B["Unnormalized FP32 butterfly"]
    B --> C["Divide by the Hadamard normalization"]
    D["Now: FP32 input"] --> E{"Can the unnormalized butterfly exceed FP32?"}
    E -->|No| B
    E -->|Yes| F["Recompute the affected rows in FP64"]
    F --> G["Return the normalized coefficients in FP32"]
```

```mermaid
flowchart TD
    A["GPTQModel.load with TetraConfig"] --> B["TetraProcessor"]
    B --> C["Calibration capture: H = mean x^T x per module"]
    C --> D["Shared-input dedup: sibling projections adopt one Hessian"]
    D --> E["Tetra.quantize_weight"]
    E --> F{"should_use_fallback(fallback, nsamples, expected_nsamples)?"}
    F -- yes --> G["Rotate W; fit row scales and gain centroids"]
    G --> H["Encode each 24-column block independently"]
    H --> P
    F -- no --> I["Build rotation Q = Q_odd x H_m x D"]
    I --> J["Rotate W and H"]
    J --> K["Row scale = RMS block norm"]
    K --> L["Fit two gain centroids by Lloyd-Max"]
    L --> M["Damped inverse-Cholesky factor U, H^-1 = U^T U"]
    M --> N{"24-column block loop"}
    N --> O["Encode block: two trial scales, shrink grid, both parities, trellis join, rank repair"]
    O --> Q["Decode the chosen word and form the block error"]
    Q --> R["Compensate: W_rest -= E U_QQ^-1 U_Qq"]
    R --> N
    N --> S["Tail columns left unquantized and compensated"]
    S --> P["TetraQuantResult: codes, row_scales, gain_centroids, tail, rotation"]
    P --> T["TetraLinear.pack"]
    T --> U["Save checkpoint"]
```

The row scale preserves the true RMS block norm down to the smallest
positive FP32 value. Gain fitting uses that stored scale, including for
quiet rows in an otherwise ordinary layer. An exactly zero row uses a
positive placeholder and encodes zero.

```mermaid
flowchart LR
    A["Before: normalize the packed columns"] --> B["Allocate a second matrix for squared values"]
    C["Now: normalize the packed columns"] --> D["Square the private normalization buffer"]
    B --> E["Reduce each row's energy"]
    D --> E
```

The encoder searches two trial scales (`1.0` and `1.14` times the
shape-gain scale) and a short shrink grid. `search_effort` selects the grid:

| Effort | Scale ratios | Shrinks | Relative MSE on Gaussian blocks | Measured encode time |
| --- | --- | --- | --- | --- |
| `fast` | `1.0` | `1.0, 0.7` | 10.9% | ~10 us / block |
| `balanced` (default) | `1.0, 1.14` | `1.0, 0.7` | 9.6% | ~20 us / block |
| `paper` | `1.0, 1.14` | `1.0, 0.88, 0.7, 0.55` | 9.2% | ~38 us / block |

The gain-centroid fit is deterministic: when a layer has more block gains than
the sampling limit, it uses a stratified sample of the sorted gains instead of
the global RNG, so re-quantizing the same weights and configuration produces
bit-identical centroids.

```mermaid
flowchart LR
    A["Before: one cluster mask"] --> B["Read the mask's any flag"]
    B --> C["Gather the assigned gains"]
    D["Now: one cluster mask"] --> E["Gather and use the resulting length"]
    C --> F["Average a nonempty cluster"]
    E --> F
```

Block norms are computed in tiles of whole blocks using up to 16 MiB of
float64 weight scratch, including for rows wider than that budget. The fit
keeps one gain per block for filtering and sorting.

The rank repair is a two-stage batched local search: single-coordinate moves
of up to two ranks and pairs of unit moves, then the same singles with pairs
of two-rank moves. Every candidate of a stage is evaluated in one tensor, so
the repair costs a handful of kernels instead of one per candidate. A rank
vector that neither stage resolves falls back to the canonical table row for
its class. At the cutoff cost, the lexicographic rank order determines table
membership. The encoder keeps word zero when it gives the smallest
reconstruction error.

The encoder evaluates the search grid in batches without changing the chosen
word:

| Mechanism | Before | After |
| --- | --- | --- |
| Section costs | Nearest-rank search repeated for every pattern byte | Nearest-rank search for the two offsets each coordinate can take, then a gather by pattern bit |
| Search configurations | One trellis pass per scale, shrink and parity | Scale, shrink and parity configurations evaluated together in bounded row chunks, with the first-best tie rule preserved |
| Independent block fallback | One encode/decode dispatch per 24-column block | Independent blocks flattened into bounded chunks when no Hessian feedback is used; the Hessian feedback loop stays sequential |

The chunk budget bounds the temporary row count rather than the output: every
configuration still compares its exact reconstruction error against the
current best, and the Hessian path still processes blocks in order so each
block sees the compensated tail.

The codec remains bit-exact against the per-configuration path: the
nearest-rank search is evaluated for the two coordinate offsets and gathered
by pattern bit, and the search configurations are processed in their original
scale, shrink and parity order so the strict `<` tie rule keeps the first-best
word. The section sums keep the same coordinate order.

### Solver and rotation scratch

`Tetra.quantize` keeps the layer weight in its native dtype until
`quantize_weight` creates the single owned FP32 working copy. It converts the
calibration Hessian to FP32 once, releases the FP64 buffer, rotates the Hessian
in place in bounded row chunks, and drops the rotated Hessian once the damped
inverse-Cholesky factor is available. The factor is released before final
replay. The compensated tail is copied before the working weights are
unrotated in place, so the final replay does not allocate a second full FP32
weight plane. The independent-block fallback and the LLVQ subclass share the
same path; LLVQ scales into its own owned buffer before the in-place rotation.

```mermaid
flowchart TD
    A["Before: Tetra.quantize"] --> B["_layer_weight().float()<br/>full FP32 cast"]
    B --> C["quantize_weight: to float32 copy<br/>second full FP32 plane"]
    C --> D["hessian.to(float32)<br/>then clone when borrowed"]
    D --> E["_hessian_is_usable: full-matrix isfinite"]
    E --> F["_prepare_rotation: full copy and stack butterfly"]
    F --> G["rotate_hessian: full first plane, result plane"]
    G --> H["factor plus rotated Hessian live"]
    H --> I["unrotate_rows: full output beside working plane"]
```

```mermaid
flowchart TD
    A["Now: Tetra.quantize"] --> B["_layer_weight(): native dtype view"]
    B --> C["quantize: Hessian widened once, FP64 released"]
    C --> D["quantize_weight: one contiguous FP32 working copy"]
    D --> E["_hessian_is_usable: 4 MiB row slices"]
    E --> F["_prepare_rotation(inplace): 16 MiB row chunks"]
    F --> G["rotate_hessian_: rows then columns in place"]
    G --> H["factor computed, rotated Hessian released"]
    H --> I["block loop, factor released before replay"]
    I --> J["tail copied, unrotate_rows_ in place"]
```

The two butterfly passes write into a second owned ping-pong plane instead of
`torch.stack` intermediates, and the odd-factor batched matrix multiply stays
over the full row batch so its reduction order and bits match the unchunked
call. The finite scan and rotation budgets are 4 MiB and 16 MiB; measured peaks
and diagrams are in
[Tetra solver and rotation scratch](kernel-scratch-lifecycle.md#tetra-solver-and-rotation-scratch).

## Inference flow

`TetraLinear` is the portable Torch decoder. `TetraCudaLinear` fuses
activation rotation, weight decoding and multiplication on NVIDIA GPUs. On Apple silicon, `MlxTetraLinear` (`BACKEND.MLX`) decodes the same
packed words with Metal trellis/rank tables and fuses the block dot product for
short token batches. The fused GEMV accumulates in FP32, so it is the exact
path and carries eight tokens on any shape and sixteen on a layer at least
twice as wide as it is deep; wider batches decode the weight and use MLX's
matrix multiply, which is 1.8x faster at 32 tokens on a square layer. Layers up
to 72 Mi values (288 MB FP32) decode their weight in one call for prefill
instead of looping over output tiles, and wider layers decode 2048 output rows
per tile instead of 512. A 4096 x 14336 MLP layer runs at 1.33 ms and 2.09 ms
at 128 and 512 tokens, 5.3x and 3.8x faster than before.


### Portable decoder

```mermaid
flowchart TD
    A["x in activation dtype"] --> B["FP32 sign multiply and rotate: Q x"]
    B --> C{"codes present?"}
    C -- no --> E["Zero block contribution"]
    C -- yes --> D{"CPU with more than 8 threads?"}
    D -- yes --> F["Decode the whole layer once"]
    F --> G["F.linear over full layer"]
    D -- no --> H["Decode bounded row tile"]
    H --> I["F.linear over tile"]
    I --> J{"more rows?"}
    J -- yes --> H
    J -- no --> K["Concatenate tile outputs and release tiles"]
    E --> L["Add rotated tail columns"]
    G --> L
    K --> L
    L --> M["Add bias once in FP32 in place"]
    M --> N["Release rotated activation and cast to input dtype"]
```

`forward` decodes bounded row tiles on CPU and on accelerators rather than
the whole layer. `DECODE_TILE_VALUES` bounds a CPU tile to about one million
FP32 values (4 MiB), so a 4,096-wide layer decodes 257 rows per tile;
`DECODE_TILE_VALUES_ACCEL` bounds an accelerator tile to about four million
values. The full-layer decode remains only for CPU thread pools wider than
`DECODE_TILE_MAX_THREADS` (8), where per-tile parallel setup measured slower
than one wide decode, and for layers whose budget already covers every output
row. CPU tiles use `tetra_decode_weights`, which builds the 24-wide lattice
points once and fuses the gain and row scale into one multiply; accelerator
tiles use the vectorized `tetra_decode_words` gather, which matches the
full-layer decode and avoids the blockwise decoder's per-block launch
overhead. Each tile is released after its `F.linear`, so no dense weight
outlives the operation. `rotation_signs` is FP32, so its elementwise multiply
promotes FP16/BF16 activations without a separate full-width FP32 cast; dtypes
wider than FP32 still narrow to FP32. The concatenated tile list is released
before the tail and bias epilogue, which updates the FP32 output in place, and
the rotated activation is released before the final dtype cast. The transient
scratch measurements and before/after diagrams are in
[Tetra and LLVQ portable forward scratch](kernel-scratch-lifecycle.md#tetra-and-llvq-portable-forward-scratch).
The portable word decoder and trellis encoder also bound their word-field,
coordinate and candidate-path scratch; see
[Tetra, LLVQ and SqueezeLLM codec scratch](kernel-scratch-lifecycle.md#tetra-llvq-and-squeezellm-codec-scratch).

The portable `_wht` rotation checks each block row's peak before the
unnormalized butterfly. Ordinary rows keep the existing arithmetic bit for
bit; rows whose peak could overflow the unnormalized sum use an exact
power-of-two pre-scale and the matching post-scale, including on the
functional autograd path. Backward chooses the scale from each incoming
gradient row.

| Aspect (4,096 x 4,096 layer) | Before | After |
| --- | ---: | ---: |
| Decoded FP32 scratch per forward | 63.7 MiB | 4.0 MiB |
| Decode passes per forward | 1 full layer | 16 bounded tiles |
| batch=1 forward, 8 torch threads | 396.6 ms | 198.6 ms |
| prefill 512 rows, 8 torch threads | 395.9 ms | 225.1 ms |

Timings are medians of three interleaved runs on a shared CPU host with
synthetic packed codes; absolute values vary with host load.

### Fused CUDA decoder

Select `BACKEND.TETRA_CUDA` for the native NVIDIA path. The retired
`tetra_triton` backend and generic Triton requests for Tetra raise a
migration error. Use `BACKEND.TETRA_TORCH` for ROCm and CPU.

```mermaid
flowchart TD
    A[Input rows] --> B{Supported width and layout?}
    B -->|No| C[Portable Torch decoder]
    B -->|Yes| D[One CUDA block per row tile and 32 outputs]
    D --> E[Apply signs and Walsh-Hadamard butterflies]
    E --> F[Mix chunks in shared memory]
    F --> G[Decode 48-bit words in registers]
    G --> H[Accumulate FP32 partial products]
    H --> I[Add tail and bias and cast once]
```

The previous implementation padded each 24-coordinate word to 32 lanes
and gathered activations from a register tile. CUDA uses the 24 coordinates
directly. Four warps partition the packed words, sharing the same rotated
activation tile. The first warp combines the partial sums in a fixed order.
A one-dimensional launch grid spans the row and output tiles so batches
can exceed 65,535 rows.

| Contract | Behavior |
| --- | --- |
| Selection | Explicit NVIDIA backend with CUDA Python bindings and NVRTC. AUTO stays on the portable kernel. |
| Layout | Contiguous, row-strided and non-viewable FP16, BF16 or FP32 activation rows. Row-strided views pass row and column strides. Non-viewable leading layouts drop size-one dimensions, merge contiguous runs, and pass up to sixteen effective leading sizes and strides in a compact struct; the kernel resolves each row's storage offset from them. Byte-packed codes and FP32 checkpoint metadata. Bias can have an arbitrary stride. |
| Rotation | Up to 8192 input columns and 128 odd chunks. For multiple chunks the power-of-two chunk width must be at most 1024. |
| Resources | One row per tile below 16 rows. Prefill shares a decoded tile across up to four rows while keeping the FP32 rotation buffer at or below 32 KiB. The activation is read in place, with no full staging copy for supported non-contiguous layouts. |
| Numerics | FP32 rotation, dot product, tail and bias. One final cast to the input dtype. No atomics. |
| Execution | Current CUDA device and stream of the input. Eager execution only. Unsupported widths and noncanonical metadata layouts use Torch. Small non-viewable batches are read in place; only a layout with more than sixteen effective leading dimensions stages a contiguous copy. |
| Verification | [Decoder tests](../tests/kernels/test_tetra_cuda_linear.py) compare with independent Torch decoding, including partial tiles, strided bias, oversized widths, large batches and non-contiguous row layouts. |


On NVIDIA GB10, the CUDA launcher beat the previous Triton launcher for 1,
16 and 128 rows in all three cases below. CUDA events timed 20 calls per
implementation after five warmups, alternating launch order. These are
synthetic packed weights, so the medians describe this operation alone.

| Width × outputs | Input | 1 row, Triton → CUDA | 128 rows, Triton → CUDA |
| --- | --- | ---: | ---: |
| 1024 × 1024 | FP16 | 421.30 → 54.43 µs | 903.66 → 221.73 µs |
| 1024 × 1024 | BF16 | 422.80 → 53.92 µs | 905.68 → 227.20 µs |
| 4096 × 4096 | FP32 | 31942.90 → 139.36 µs | 33384.80 → 6118.34 µs |

Non-contiguous activations are no longer flattened through a full contiguous
staging copy.  The launcher classifies contiguous rows, row-strided views and
non-viewable leading layouts, passing the strides or a compressed layout of up
to sixteen leading sizes and strides to the same kernel.  Small non-viewable
batches no longer stage a copy; only a layout with more than sixteen effective
leading dimensions keeps the defensive contiguous copy.  The packed buffers,
launch geometry, arithmetic order and output dtype are unchanged.  See
[Tetra CUDA strided-row staging scratch](kernel-scratch-lifecycle.md#tetra-cuda-strided-row-staging-scratch)
and
[Tetra CUDA deep-rank and small-batch staging scratch](kernel-scratch-lifecycle.md#tetra-cuda-deep-rank-and-small-batch-staging-scratch).

| Aspect (4096 × 4096 FP16, row-strided) | Before | After |
| --- | ---: | ---: |
| Staging copy per 512-row forward | 4.0 MiB | 0.0 MiB |
| Peak above resident inputs, 512 rows | 8.0 MiB | 4.0 MiB |
| Peak above resident inputs, 2048 rows | 32.0 MiB | 16.0 MiB |
| 2048-row median latency | 46.304 ms | 46.407 ms |

| Aspect (4096 × 4096 FP16, residual layouts) | Before | After |
| --- | ---: | ---: |
| Peak above inputs, 16-row non-viewable batch | 0.250 MiB | 0.125 MiB |
| Peak above inputs, 32-row five-leading-dim layout | 0.500 MiB | 0.250 MiB |
| Peak above inputs, 2048-row five-leading-dim layout | 32.0 MiB | 16.0 MiB |
| 2048-row five-leading-dim median latency | 44.917 ms | 44.886 ms |

`TetraLinear` and `TetraCudaLinear` keep only the packed payload: `codes`
(`uint8` `[out, nblocks, 6]`, little-endian words), `row_scales`,
`gain_centroids`, `rotation_signs`, `rotation_small` and the optional `tail`.
No module attribute, cache or compiled constant retains a dense weight.

Both kernels follow the
[forward-dtype contract](../contracts/kernel/forward-dtype.md): the first
forward fixes the activation dtype, every later forward must use it, and the
output dtype equals the input dtype. The rotation and reductions run in FP32
under autocast and round once after the bias add.

### Calibration-coverage fallback

`Tetra.quantize_weight` checks the module's configured `Fallback.threshold`
against the calibration tokens it actually saw (`nsamples`) and the run's
total (`expected_nsamples`) before it converts, rotates or factors the
Hessian. A module below the threshold takes the data-independent path: the
weight is still rotated and encoded with the same 24-column codec, but the
Hessian is neither rotated nor factored and a block's error is not fed into
later blocks. Tetra has no separate scalar grid, so this per-block path is
its RTN strategy; other `FallbackStrategy` values do not change the codec.
The decision is recorded in `fallback_used` and
`TetraQuantResult.stats["fallback"]`; `stats["damp"]` is `0.0`.

```mermaid
flowchart TD
    A["Tetra.quantize_weight(W, H)"] --> B{"should_use_fallback(fallback, nsamples, expected_nsamples)?"}
    B -- yes --> C["Rotate W; fit row scales and gain centroids"]
    C --> D["Encode each 24-column block independently"]
    D --> E["fallback_used = True; stats.fallback = True; damp = 0.0"]
    B -- no --> F{"H usable?"}
    F -- no --> G["H = identity; fallback_used = True"]
    F -- yes --> H["Rotate H; fallback_used = False"]
    G --> I["Damped inverse-Cholesky factor"]
    H --> I
    I --> J["Encode blocks with error feedback"]
    J --> K["stats.fallback = fallback_used"]
```

| Aspect | Before | After |
| --- | --- | --- |
| Threshold | Read into `self.fallback`, never evaluated by `quantize_weight` | Evaluated before the Hessian path with `should_use_fallback` |
| Low-coverage module | Identity Hessian, Hessian rotation, damped factor and block error feedback still ran | No Hessian rotation, factor or error feedback; blocks encoded independently |
| Zero-coverage module | Same Hessian work on an identity Hessian | Threshold path applies with the default `0.5%` threshold |
| Reporting | `fallback_used` set only for an unusable Hessian | `fallback_used` and `stats["fallback"]` cover both threshold and unusable-Hessian cases |

## Checkpoint lifecycle

On little-endian CPU and CUDA devices the serializer copies the low six
bytes from each int64 packed word into an owned tensor. The checkpoint keeps
the same byte order as the explicit shift-and-mask path.

```mermaid
flowchart LR
    A["Before: int64 packed word"] --> B["Shift, mask, and write each byte"]
    C["Now: little-endian int64 packed word"] --> D["Copy the low six bytes"]
    B --> E["Owned checkpoint payload"]
    D --> E
```

```mermaid
stateDiagram-v2
    [*] --> Packed: TetraLinear.pack
    Packed --> Saved: save
    Saved --> Loaded: GPTQModel.load
    Loaded --> Locked: first forward
    Locked --> Locked: same-dtype forward
    Locked --> Error: different activation dtype
```

The writer publishes safetensors only. `codes`, `row_scales`,
`gain_centroids`, `rotation_signs` and `rotation_small` are required. The
checkpoint also includes `tail` when `in_features % 24 != 0` and `bias` for
biased projections. The loader restores the rotation from the checkpoint's
sign vector and small orthogonal block.

## Configuration

```python
from gptqmodel.quantization.config import TetraConfig

config = TetraConfig(
    bits=2,              # fixed
    search_effort="balanced",
    rotation_seed=1234,
    percdamp=0.01,
)
```

Tetra is a fixed 2-bit, 24-weight-block format. `bits != 2`, `group_size != -1`,
`desc_act=True` and `sym=False` are rejected at construction instead of being
silently ignored. Set Tetra options globally and use `dynamic` rules to
exclude projections. The quantizer uses the calibration Hessian for block
error feedback. Modules below `fallback.threshold` (the default `Fallback()`
uses `0.5%`) skip the Hessian rotation, factor and feedback and encode each
block independently; a module with no usable Hessian instead substitutes the
identity Hessian. Both cases record `fallback_used`.

## Failure contracts

The diagnostic reports squared reconstruction error relative to the original
source projection. Calibration-dead columns are zeroed only in the private
solver weights.

```mermaid
flowchart LR
    A["Before: neutralized solver weights"] --> B["Fit and score the reconstruction"]
    C["Now: neutralized solver weights"] --> D["Fit the reconstruction"]
    E["Original source weights"] --> F["Score the reconstruction"]
    D --> F
```

- The encoder only emits rank vectors that are members of the shared table;
  a word that fails that check raises instead of producing a checkpoint.
- A block whose target is zero encodes to word zero and reconstructs to zero.
- Tail columns are never quantized: the encoder stops at the last full
  24-wide block and lets the remaining columns absorb the earlier blocks'
  error feedback. They are stored verbatim, so the rotated reconstruction
  reproduces them exactly.
- The fused kernel decodes each word into a register tile and keeps no dense
  weight. It preserves the same output-dtype rule; a row wider than the fused
  coverage limit falls back to the portable decoder, which also retains no
  dense weight after the forward.

## Measured behavior

The reconstruction diagnostic evaluates FP64 error and energy in
256-output-row panels. The packed checkpoint is independent of this
reporting calculation.

```mermaid
flowchart LR
    A["Before: source and reconstructed weights"] --> B["Widen both full projections for the diagnostic"]
    C["Now: source and reconstructed weights"] --> D["Widen and reduce one output panel at a time"]
    D --> E["Accumulate FP64 error and energy"]
```

The e2e model is `unsloth/Llama-3.2-1B-Instruct` (1.24B parameters). At this
scale 2 bits is a realistic operating point rather than a toy rate, and its
2,048- and 8,192-wide projections are `24k + 8`, so every layer exercises the
unquantized-tail path. WikiText-2 perplexity with 128 x 512 calibration tokens
and 32,768 evaluation tokens (`scripts/benchmark_tetra_ppl.py`):

| Row | Bits | Group | PPL | Quantize time | Checkpoint |
| --- | --- | --- | --- | --- |
| Dense FP16 | 16 | - | 13.78 | - | - |
| GPTQ | 4 | 128 | 16.43 | 50 s | 985 MiB |
| GPTQ | 3 | 128 | 23.03 | 45 s | 868 MiB |
| GPTQ | 2 | 128 | 3.6e4 | 54 s | 751 MiB |
| RTN | 2 | 128 | 2.6e5 | 7 s | 751 MiB |
| Tetra (`balanced`) | 2.0 | 24-weight blocks | 30.27 | 1856 s | 747 MiB |

At 2 bits the scalar baselines collapse: GPTQ with 128-wide groups (2.27 bpw
effective) reaches PPL 3.6e4 and RTN 2.6e5, while Tetra at 2.0 bpw stays
within 2.2x of FP16 and within 1.4x of GPTQ at 3 bits (3.27 bpw).

`Qwen/Qwen2.5-0.5B-Instruct` under the same protocol is a scaling check:

| Row | Bits | Group | PPL | Quantize time | Checkpoint |
| --- | --- | --- | --- |
| Dense FP16 | 16 | - | 13.77 | - | - |
| GPTQ | 4 | 128 | 14.97 | 39 s | 438 MiB |
| GPTQ | 3 | 128 | 23.02 | 40 s | 395 MiB |
| Tetra (`balanced`) | 2.0 | 24-weight blocks | 27.58 | 600 s | 357 MiB |

The checkpoint column counts the whole file, including the embeddings, which
Tetra leaves unquantized. Quantize time is wall-clock for the whole
`quantize()` call: load, calibration capture, encoding and save. Wall-clock
varies with host and device load; the per-block rates below are the throughput
reference.

At the layer level, error feedback onto the unquantized tail matters: on
Qwen2.5-0.5B layer 0 the held-out output error is 0.0384 relative with the
feedback and 0.0493 without it.

On an otherwise idle device, a 4,096 x 4,096 projection with the full
quantizer, including the GPTQ block pass, runs at about 21 us per 24-weight
block for `balanced` and about 10 us for `fast`; a shared device can be two to
three times slower. Extrapolated to a 4B-parameter model (about 167M blocks)
that is roughly one hour single-GPU for `balanced` and about half an hour when
the looper splits layers across two GPUs; `fast` is about half that. These are
extrapolations from measured per-block rates, not a full 4B run.

## Extension points

- `gptqmodel/quantization/tetra_codec.py` owns the tables, the trellis, the
  rank repair and the encode/decode primitives.
- `gptqmodel/quantization/tetra.py` owns the rotation, the gain fit and the
  GPTQ-style block loop.
- `gptqmodel/nn_modules/qlinear/tetra_torch.py` owns the runtime and the
  checkpoint buffer set.
- `gptqmodel/quantization/tetra_cuda_kernel.py` launches the native kernel in
  `gptqmodel_ext/tetra/forward.cu`.
- `gptqmodel/nn_modules/qlinear/tetra_cuda.py` owns the fused runtime and
  the wide-row fallback.
- `gptqmodel/looper/tetra_processor.py` wires the quantizer into the looper.

A native kernel belongs in a new `Tetra*Linear` subclass with its own
`CONSTRAINTS.devices` declaration, and must keep the same checkpoint buffers so a
portable and a native module can read one file.
