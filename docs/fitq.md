# FITQ trellis quantization

FITQ ("Fewest-Instruction Trellis Quantization",
[github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq), `FORMAT.md`
v1.0, Copyright 2026 Morrowmake, CC BY 4.0) stores every linear as 16 x 16
tiles of a tail-biting trellis code in a Hadamard-rotated basis, with one fp16
scale per output row. Each decode step turns a 32-bit window of the bit stream
into four unsigned 8-bit values with one or two 32-bit multiplies, masks and
adds: no lookup table, no shared memory, and the result is already an integer
that tensor cores or `dp4a`-class units can consume.

FITQ publishes its decoder only. Everything on the encode side here (the beam
search, the Hessian solve and the scale choice) is GPT-QModel's own, written
from the specification. The 19 normative vectors of `FORMAT.md` §6.8 are
checked in as `tests/fixtures/fitq_spec_vectors.json` and decoded bit for bit
by `tests/test_fitq_codec.py`.

## Usage

```python
from gptqmodel import CalibrationConfig, FITQConfig, Quantize

job = Quantize(
    FITQConfig(bits=3),
    model="ibm-granite/granite-3.1-1b-a400m-instruct",
    data=CalibrationConfig(dataset=calibration, batch_size=4),
)
artifact = job.Run().save("granite-fitq-t3")

model = artifact.load()  # AUTO: native kernels on CUDA/ROCm, native CPU decoder
```

| `bits` | Code type | Family | Default beam (`keep`) |
| --- | --- | --- | --- |
| 2 | `t2` | SyAv (monolithic trellis) | 2048 |
| 2.5 | `t2p5` | SyAv | 512 |
| 3 | `t3` | SyAv | 128 |
| 3.5 | `t3p5` | split trellis Q2 + 2 fine bits | 1024 |
| 4 | `t4` | split trellis Q3 + 2 fine bits | 1024 |
| 5 | `t5` | split trellis Q3 + 3 fine bits | 1024 |
| 6 | `t6` | split trellis Q3 + 4 fine bits | 1024 |

`dynamic` may give a module its own `bits` (for example
`{r"+:.*down_proj.*": {"bits": 3.5}}`); every other FITQ option is global.
Matrix dimensions must be multiples of 16.

## Quantization flow

```mermaid
flowchart TD
    A["FITQProcessor: H = mean x^T x per module, shared-input dedup"] --> B{"should_use_fallback(fallback, nsamples, expected_nsamples)?"}
    B -- yes --> C["Rotate W only: W~ = V W U^T"]
    C --> D["s_row = RMS of each W~ row"]
    D --> E["Encode each 16-column block independently (compensate=False)"]
    E --> M
    B -- no --> F["Rotate W and H: W~ = V W U^T, H~ = U H U^T"]
    F --> G["s_row = RMS of each W~ row"]
    G --> H["Damped inverse-Cholesky factor of H~"]
    H --> J{"16-column block loop"}
    J --> K["Encode the block's tiles: tail-biting beam search, native kernel"]
    K --> L["Feed the block error into the remaining columns"]
    L --> J
    J --> I["Optional: closed-form row-scale refit for the chosen codes"]
    I --> M["FITQLinear.pack"]
```

* **Rotation** follows the format's converter rule (§7.2): `rot_in` is the
  largest power of two dividing K (capped at 4096) and `rot_out` is
  min(128, largest power of two dividing N). Input signs depend only on the
  seed and the width, so modules that read the same activation share one sign
  vector, as §7.3 requires. The output rotation does not change
  `tr(E H E^T)`.
* **Encoder.** Each ring is encoded twice. Pass 1 warms the beam up on the
  ring's last 16 steps, runs the whole ring and reads the final `L - kS`
  bits. Pass 2 starts from those bits and forces the last steps to write them
  again, so the stored stream is tail-biting-consistent. Survivors expand
  every branch; each keeps its best `4096 / keep` children and a bitonic sort
  selects the next `keep`. Split-trellis codes choose their fine bits per
  value in closed form. The native kernel matches the Torch reference
  (`encode_rings_reference`) to within 1-3% MSE (the per-parent child cap is
  the only approximation) and encodes 6,000-9,000 tiles/s on an RTX 4090 and
  2,000-3,000 tiles/s on a Radeon AI PRO R9700.
* **CPU encoder.** CPU tensors go to `torch.ops.gptqmodel_fitq_cpu.encode`
  (`gptqmodel_ext/fitq_cpu/`, JIT-built like the other CPU extensions; the
  extension name is `fitq_cpu`), so FITQ quantizes without a GPU. It takes
  the native encoder's arguments and returns the same `(words int32 [R, W],
  q uint8 [R, 256])`. Rings run in parallel on the intra-op thread pool; each
  thread owns one `O(keep x 64)` workspace plus one reusable step context, so
  memory does not grow with the number of rings or the ring length. A beam
  step evaluates 16 (AVX-512) or 8 (AVX2) branches
  per vector, with a scalar path elsewhere; `torch.ops.gptqmodel_fitq_cpu.isa()`
  reports the best available path. Set
  `FITQConfig(runtime=RuntimeConfig(fitq_cpu_isa=...))` to cap encoding at scalar
  (0), AVX2 (1), or AVX-512 (2). The default (`None`) uses the best available
  path. Direct `encode_tiles` calls accept the cap as `isa=`. Once `keep`
  candidates exist, a branch that cannot beat the current `keep`-th
  total is rejected by one vector compare, and the per-parent best-k uses an
  insertion list or, on AVX-512 with caps up to 4, a branch-free min/max
  network. Output is bit-identical across ISA paths and thread counts. On
  N(0,1) rings at default beams its MSE is within 0.4% of the native kernel
  (identical for t2-t3). On 106 threads of an AVX-512 AMD EPYC it encodes
  2,800 (t2) to 6,100 (t3) tiles/s, and 460-1,080 tiles/s on 16 threads.
  Qwen2.5-0.5B-Instruct quantizes to t3 on that CPU alone in 11 minutes
  (128 C4 samples; 7 minutes with an RTX 4090), and the two checkpoints are
  equally close to BF16 (KL 0.134 vs 0.135, top-1 agreement 80.9% vs
  80.8%). If the extension cannot be built, `encode_tiles` falls back to
  `encode_rings_reference`, which is 500-2,000x slower on CPU. The reference
  encoder chunks rings under a 128 MiB scratch budget; see
  [CPTC and FITQ CPU and Python residual scratch](kernel-scratch-lifecycle.md#cptc-and-fitq-cpu-and-python-residual-scratch).
* **Row-scale refit.** With the codes fixed, a row's Hessian error depends
  only on its own scale, so `s* = (w H c^T) / (c H c^T)` is exact per row.
  `refit_scales=True` keeps the refit only when it lowers the error. It is
  off by default: on Granite-3.1-1B-A400M t3 it lowered the layer proxy error
  about 4% but left the model's KL to BF16 unchanged and scored lower on
  GSM8K Platinum (17.2% vs 20.7%).
* **Scale search.** `scale_grid` multiplies each row's RMS before the encode.
  `scale_search="two-stage"` (the default) ranks the grid with a reduced-beam
  encode (`keep=4`) scored by the Hessian-diagonal weighted weight error, then
  fully scores only the `scale_topk` best points. If the proxy's first pick
  loses its full score by more than 2%, the remaining points are scored too,
  so the result matches the full grid in that case. `scale_search="full"`
  always scores every point. A closed-form codebook proxy is not used: it
  cannot see the block LDLQ error feedback and can rank a worse row scale
  first.

```mermaid
flowchart TD
    A["quantize_weight: candidates = scale_grid x row RMS"] --> B{"scale_search"}
    B -- full --> C["full encode and score every candidate"]
    B -- two-stage --> D{"candidates > scale_topk and keep > 4"}
    D -- no --> C
    D -- yes --> E["proxy: keep=4 encode, Hessian-diagonal score"]
    E --> F["full encode and score the top scale_topk"]
    F --> G{"proxy first pick won or within 2%"}
    G -- yes --> H["keep the best of the top-k"]
    G -- no --> I["full encode and score the remaining candidates"]
    I --> H
    C --> H
    H --> J["optional row-scale refit, then pack"]
```

| Aspect | Before | After |
| --- | --- | --- |
| Grid cost | Every candidate ran the full beam and the full Hessian quadratic form | A reduced-beam proxy ranks all candidates; only `scale_topk` run the full beam and score |
| Proxy score | None | Hessian-diagonal weighted weight error, so no per-candidate `rows * columns^2` term |
| Fallback | None | Remaining candidates are fully scored when the proxy's first pick loses by more than 2% |
| Single-candidate grid | Full encode | Unchanged; the proxy is skipped |

* **Scale floor.** `s_row` is fp16, so its smallest normal value is `2^-14`.
  An all-zero weight is stored as an exact zero record instead of decoding
  floor-amplified noise. A non-zero record whose final relative weight error
  exceeds `max_weight_relative_error` (default `0.3`) is rejected: the fp16
  scale floor (or a bad Hessian) made the quantization useless, and writing
  it would amplify the weight. Random weights land near `0.15` at 2 bits and
  below `0.05` from 3 bits up, so the default leaves room for the lowest rate
  while rejecting a layer that lost most of its signal. Raise the field only
  for a layer that is known to need the room. The final error is recorded per
  module as `stats["weight_relative_error"]`.

### Calibration-coverage fallback

`FITQ.quantize_weight` evaluates `Fallback.threshold` against the module's
captured tokens (`nsamples`) and the run total (`expected_nsamples`) before it
touches the Hessian. A module below the threshold still rotates the weight and
uses the same tile encoder, but it skips the Hessian rotation, the damped
factor and block error feedback: `fitq_ldlq` runs with `compensate=False`, so
each 16-column block is encoded independently. Row-scale refit is skipped on
this path. FITQ has no separate scalar grid, so this per-block path is its RTN
strategy; other `FallbackStrategy` values do not change the codec. The
decision is recorded in `fallback_used` and `FITQQuantResult.stats["fallback"]`;
`stats["damp"]` is `0.0`.

```mermaid
flowchart TD
    A["FITQ.quantize_weight(W, H)"] --> B{"should_use_fallback(fallback, nsamples, expected_nsamples)?"}
    B -- yes --> C["Rotate W; s_row = RMS of each W~ row"]
    C --> D["fitq_ldlq(compensate=False): encode each 16-column block independently"]
    D --> E["fallback_used = True; stats.fallback = True; damp = 0.0"]
    B -- no --> F{"H usable?"}
    F -- no --> G["H = identity; fallback_used = True"]
    F -- yes --> H["Rotate H; fallback_used = False"]
    G --> I["Damped inverse-Cholesky factor"]
    H --> I
    I --> J["fitq_ldlq(compensate=True): encode blocks with error feedback"]
    J --> K["Optional row-scale refit"]
    K --> L["stats.fallback = fallback_used"]
```

| Aspect | Before | After |
| --- | --- | --- |
| Threshold | Read into `self.fallback`, never evaluated by `quantize_weight` | Evaluated before the Hessian path with `should_use_fallback` |
| Low-coverage module | Identity Hessian, Hessian rotation, damped factor, error feedback and refit still ran | No Hessian rotation, factor, feedback or refit; blocks encoded independently |
| Zero-coverage module | Same Hessian work on an identity Hessian | Threshold path applies with the default `0.5%` threshold |
| Reporting | `fallback_used` set only for an unusable Hessian | `fallback_used` and `stats["fallback"]` cover both threshold and unusable-Hessian cases |

## Inference

| Kernel | Backend | Tokens | Path |
| --- | --- | --- | --- |
| `FITQLinear` | `fitq_torch` | any | Rotate x, decode one bounded row tile of W~ at a time, `F.linear` per tile, unrotate. No decoded weight is retained. CPU, CUDA, ROCm, MPS. |
| `FITQCpuLinear` | `fitq_cpu` | any | Rotate x, decode one bounded row tile of W~ with the native CPU op, `F.linear` per tile, unrotate. No decoded weight is retained; falls back to the Torch decode when the extension cannot be built. |
| `FITQCudaLinear` | `fitq_cuda` | 1-8 | GEMV: each warp decodes a tile row in registers; fp32 FMA with x~ staged in shared memory. |
| | | 9-64 (fp16/bf16) | Fused tile decode into shared memory as exact integers, then `mma.sync.m16n8k16` (SM80+) or `v_wmma_f32_16x16x16_f16`/`v_wmma_f32_16x16x16_bf16` (gfx1200/gfx1201) in the activation dtype. On GB10 the accumulator block is specialized to `ceil(M / 8)` token tiles instead of a fixed 64 tokens. |
| | | 9-64 (fp32) | Decode `W~` to an fp32 workspace and run one fp32 vendor GEMM; no tensor-core rounding. |
| | | > 64 (fp16/bf16) | Decode exact integer codes into the activation dtype, run one vendor GEMM with FP32 output, then apply the centre correction and scales. |
| | | > 64 (fp32) | Decode `W~` to an FP32 workspace and run one FP32 vendor GEMM. |

GEMV accumulates in FP32. From 9 tokens onward, FP16 and BF16 activations use
their corresponding tensor-core operands and FP32 accumulators. FP32
activations use FP32 vendor GEMM. The 16-bit GEMM paths leave centre
correction and weight scaling to the common epilogue, which also applies
the inverse rotation and bias before the final cast.

### Torch path weight lifetime

`FITQLinear` never keeps a decoded weight matrix. Its forward rotates the
activation, then decodes `W~` one row tile at a time, multiplies the tile, and
releases it before decoding the next. A tile holds at most 2^22 FP32 values
(~16 MiB), so the transient decode is bounded by the tile budget instead of
`out_features x in_features`.

The decode itself no longer materializes every ring's int64 bit window and
weighted product at once: `decode_rings` decodes in chunks under a 256 MiB
scratch budget and keeps the bit windows and gathers in int32. The Torch
forward owns one FP32 activation copy, folds the input-sign multiply and
Hadamard butterfly into it, and writes each rounded tile into a single output
buffer when multiple tiles are needed. On an RTX 4090 at 4096 x 4096, BF16
M=64/512/2048 peaks fell from 620.8/633.0/675.0 MiB to 209.0/223.0/271.0 MiB
with lower latency and bit-identical outputs. See
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#cptc-and-fitq-inference-scratch).

| State | Before | After |
| --- | --- | --- |
| First forward | Decodes the full `W~` and stores it in `_weight_cache` | Decodes row tiles inside the call |
| Repeated forward | Reuses the dense cache (8-16x the packed size at 2-4 bits) | Decodes row tiles again; no cache |
| Device move / load / pack | `_apply` and `pack` clear the dense cache | `clear_weight_cache` drops only metadata and sign caches |
| `iter_runtime_weight_tensors()` | Empty while a dense cache is resident | Empty and correct: the packed buffers are registered |

```mermaid
flowchart TD
    A["FITQLinear.forward(x)"] --> B["rotate x to the FITQ basis"]
    B --> C["row = 0"]
    C --> D{"row < out_features?"}
    D -- yes --> E["decode W~[row:row+tile] from fitq_streams"]
    E --> F["F.linear(xr, tile)"]
    F --> G["release tile"]
    G --> H["row += tile"]
    H --> D
    D -- no --> I["unrotate + bias + cast"]
    I --> J["output"]
```

The packed `fitq_streams`, `fitq_s_row` and sign buffers remain the only
resident weight representation. `dequantize_weight()` still returns a dense
matrix for explicit export, but the module never installs it as a cache.

### CPU native decode

`FITQCpuLinear` replaces the Torch tile decode with
`torch.ops.gptqmodel_fitq_cpu.dequant_rows`, a C++ port of the CUDA
`dequant_kernel`/`step_word` helpers
(`gptqmodel_ext/fitq_cpu/fitq_cpu_decode.cpp`). The op decodes only the
requested `[row_start, row_end)` tile-row range into FP32; `_linear_rotated`
multiplies that tile, releases it, and decodes the next one. It is bit-exact
with `fitq_codec.dequantize_rotated_rows` on all seven codes, so the CPU path
and the Torch path produce identical outputs. The op parallelizes over tiles
with `at::parallel_for` and allocates no workspace beyond the returned tile.

The extension is JIT-built on first use like the CPU encoder. If it cannot be
built, `_rotated_rows` falls back to the Torch decode, so a checkpoint still
loads and runs.

| Tokens | `FITQLinear` (Torch decode) | `FITQCpuLinear` (native decode) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 1371 ms | 22.5 ms | 61x |
| 8 | 1431 ms | 66.1 ms | 22x |
| 64 | 1826 ms | 493 ms | 3.7x |
| 512 | 1791 ms | 498 ms | 3.6x |

Single 4096 x 4096 t3 layer, FP32 activations, 24 intra-op threads, best of
11 interleaved runs on a shared 24-core x86-64 host. These are layer timings,
not end-to-end decode. The Torch path is decode-bound; at 512 tokens the
native path is dominated by the FP32 GEMM.

```mermaid
flowchart TD
    A["GPTQModel.load: METHOD.FITQ"] --> B{"device family"}
    B -- "CUDA / ROCm" --> C["FITQCudaLinear"]
    B -- CPU --> D["FITQCpuLinear"]
    B -- other --> E["FITQLinear"]
    D --> F{"gptqmodel_fitq_cpu.dequant_rows available?"}
    F -- yes --> G["decode one bounded row tile with the native op"]
    F -- no --> H["decode the tile with fitq_codec.dequantize_rotated_rows"]
    G --> I["F.linear(xr, tile)"]
    H --> I
    I --> J["release tile; advance to the next row tile"]
    J --> K["unrotate + bias + cast"]
```

The decoded tile is the only FP32 weight storage: the packed buffers remain
the resident weight representation, and no dense matrix survives the forward.

All `FITQCudaLinear` paths run as one `torch.ops.gptqmodel_fitq.forward` call:
input rotation (register/shuffle/shared-memory FWHT), the matmul, and one
epilogue that removes the centre through `sum(x~)`, applies `unit * s_row`,
the inverse output rotation and the bias. The integer GEMV/MMA paths keep
`q - floor(c)` in the inner loop and remove the fractional centre in the
epilogue, which is the integer form of `FORMAT.md` §9.3.

The native workspace above 64 tokens is the decoded `N x K` weight operand for
the vendor GEMM and one `[M, N]` FP32 partial. Both were audited: bounding them
by output-column tiling or fewer split-K partials regressed decode and prefill
latency on RTX 4090, so that path is unchanged. See
[the native audit note](kernel-scratch-lifecycle.md#cptc-native-mma-split-k-partial).

### Native kernel contract

| Field | Contract |
| --- | --- |
| Operation | Rotate activations by signed block Hadamard, decode FITQ trellis weights in the rotated basis, multiply, apply `unit * s_row`, inverse-rotate outputs, add optional bias and cast to the activation dtype. |
| Regimes | `M=1..8` GEMV. FP16/BF16 use tensor-core MMA at `M=9..64` and vendor GEMM with exact integer codes at `M>64`. FP32 uses vendor GEMM with FP32 weights at `M>8`. `N` and `K` are multiples of 16. |
| Dispatch domain | `FITQCudaLinear` is selected by `AUTO` on CUDA/ROCm when the JIT extension builds; missing extension falls back to `FITQLinear`. Explicit `backend="fitq_torch"` or `"fitq_cpu"` selects the reference decoders. Dtypes are FP16, BF16 and FP32; bits are 2, 2.5, 3, 3.5, 4, 5 and 6. |
| Layouts | Packed int32 tile streams, FP16 `s_row`, packed int32 signs and optional FP32 bias. No auto padding; input and output widths must be multiples of 16. Input may be non-contiguous and is staged when required; output follows the input leading shape. |
| Numerics | FP32 GEMV or FP16/BF16 tensor-core operands with FP32 accumulation, followed by centre subtraction, scales, inverse rotation, bias and one final cast. Ordinary chunks keep the unscaled Hadamard arithmetic. Chunks at risk of butterfly overflow use an exact power-of-two pre-scale and matching post-scale. The raw epilogue applies the pre-scale in FP64 when its output would overflow FP32 before the butterfly. |
| Determinism | Fixed reduction and split order, no atomics; repeated calls at the same shape are bitwise identical. |
| Arch coverage | CUDA SM80+ and ROCm gfx1200/gfx1201. Validated on SM89 and gfx1201; other declared targets are compiled but not run here. |
| Resources | Rotated activation copy plus a bounded partial buffer; the `M>64` prefill paths allocate a transient decoded-weight workspace and release it after the GEMM. Shared memory is `chunk * 4` bytes (up to 16 KiB) plus a small reduction array. |
| Runtime contract | Eager `torch.ops` call on the current stream; the class declares graph capture and compilation unsupported. |
| Selectability | `backend="fitq_torch"` forces the portable Torch decoder, `backend="fitq_cpu"` the native CPU decoder, and `backend="fitq_cuda"` the native GPU kernel; `AUTO` selects the native kernel when available. |

### GB10 (SM 12.1)

GB10 is consumer Blackwell: it has no `tcgen05`, so FITQ keeps the warp-level
`mma.sync` path. Two GB10-specific choices matter:

* The JIT build adds `-gencode=arch=compute_121,code=sm_121` beside Torch's
  sm_120 target (CUDA 13+), so a GB10 runs a native cubin instead of the
  sm_120 binary through minor-version compatibility.
* The fused MMA path instantiates only `ceil(M / 8)` token tiles per block.
  The generic kernel always issued eight `mma.sync` tiles, so a 9-token batch
  did eight tiles of work for two. Split-K is tuned separately for GEMV and
  MMA because the finish reduction is `M`-proportional.

```mermaid
flowchart TD
    A["fitq_forward: M tokens, activation dtype"] --> B{"M <= gemv_max (8)?"}
    B -- yes --> C["fitq_gemv: fp32 FMA"]
    B -- no --> D{"dtype != fp32 and M <= mma_max (64)?"}
    D -- yes --> E["fitq_mma: fp16/bf16 tensor cores"]
    D -- no --> F["fitq_dequant to activation dtype + at::mm"]
    C --> G{"SM 12.1 (GB10)?"}
    G -- yes --> H["_splits: 32 K tiles/split (rows <= 2)<br/>16 K tiles/split (rows >= 4)<br/>>= 8 blocks/SM"]
    G -- no --> I["_splits: 2 blocks/SM"]
    E --> J{"SM 12.1 (GB10)?"}
    J -- yes --> K["mma_kernel(FAMILY, MT, dtype): MT = ceil(M/8)<br/>target 48/64/128 K tiles/split"]
    J -- no --> L["mma_kernel(FAMILY, 8, dtype): 2 blocks/SM"]
    F --> M["fp32: fp32 GEMM<br/>fp16/bf16: dtype GEMM"]
```

| Aspect | Before | After |
| --- | --- | --- |
| 9-64 tokens | `x~` and exact integer weights always bf16 | fp16 tensor cores for fp16, bf16 for bf16, fp32 GEMM for fp32 |
| More than 64 tokens | bf16 workspace for every activation dtype | activation-dtype workspace; fp32 keeps fp32 |
| FP32 result | silently bf16 arithmetic | fp32 arithmetic |

Synthetic t3 matrices, `FITQCudaLinear` forward replayed from a CUDA graph on
a 48-SM GB10 (24 MiB L2, 273 GB/s):

| Shape | Tokens | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 1 | 44.4 us | 25.2 us | 1.76x |
| 8192 x 8192 | 1 | 349.3 us | 76.4 us | 4.57x |
| 4096 x 4096 | 9 | 85.8 us | 38.8 us | 2.21x |
| 4096 x 4096 | 64 | 199.8 us | 104.5 us | 1.91x |
| 8192 x 8192 | 9 | 430.7 us | 160.1 us | 2.69x |
| 8192 x 8192 | 64 | 884.9 us | 468.1 us | 1.89x |

"Before" is the generic kernel with the SM80-era two-blocks-per-SM split
formula. These are matrix-level numbers, not full-model decode.

AUTO selects `FITQCudaLinear` on CUDA and ROCm, `FITQCpuLinear` on CPU, and
`FITQLinear` elsewhere. `backend="fitq_torch"` forces the portable path and
`backend="fitq_cpu"` forces the native CPU decoder. When the native extension
cannot be built, both native classes fall back to the Torch path.

### Apple Silicon (MLX Metal)

`backend=BACKEND.MLX` transfers the packed streams, fp16 row scales and
rotation signs unchanged into `MlxFITQLinear` (`mlx_fitq.py`). The Metal
kernels target Apple M5 Ultra and M6:

| Tokens | Path |
| --- | --- |
| 1-8 | Fused GEMV: each SIMD group decodes two trellis steps per lane in threadgroup memory and accumulates eight values per token row. The packed weight is never materialized. |
| 9 or more | One tile-decode dispatch writes the rotated-basis integers to a dense workspace, then MLX's Metal matmul and the fused output epilogue run. |

Both paths share one input-rotation kernel and one output kernel that applies
the row scale, inverse Hadamard rotation, packed signs and bias before the
activation-dtype cast. The MLX runtime adds no Xcode dependency: the shaders
compile through `mx.fast.metal_kernel` at load time.

The GEMV split target is device-aware: M6 keeps 64 threadgroups, while M5
Ultra targets two threadgroups per GPU core (160). On a synthetic 4096 x 4096
t3 layer with BF16 activations, that cut one- and eight-token decode by about
1.4x and 1.5x on the M5 Ultra test host:

| Tokens | 64-threadgroup target | 160-threadgroup target |
| ---: | ---: | ---: |
| 1 | 0.410 ms | 0.291 ms |
| 8 | 0.500 ms | 0.325 ms |

On an Apple M6 (12-core GPU, 32 GB) a 4096 x 4096 t3 layer measured:

| Tokens | `MlxFITQLinear` | `FITQLinear` on MPS |
| ---: | ---: | ---: |
| 1 | 0.034 ms | 0.644 ms |
| 8 | 0.052 ms | 0.707 ms |
| 64 | 0.103 ms | 1.330 ms |
| 512 | 0.159 ms | 9.655 ms |

These are single-layer timings with BF16 activations (FP32 on the Torch MPS
control), not end-to-end serving throughput. The GEMV path reads the packed
stream once per output tile and stays within the unified-memory bandwidth
budget; the prefill path amortizes one decode over the whole token block.

## Checkpoint layout

One FITQ `packed` record (§5.1) per module, stored as integer buffers so no
loader dtype cast can round them:

| Buffer | Shape | Content |
| --- | --- | --- |
| `fitq_streams` | `[(N/16)*(K/16), W]` int32 | Tile streams, row-major tile order (§5.1) |
| `fitq_s_row` | `[N]` int16 | fp16 bit patterns of the row scales |
| `fitq_sign_in`, `fitq_sign_out` | `[ceil(K/32)]`, `[ceil(N/32)]` int32 | Sign bits (§5.5) |
| `fitq_meta` | `[4]` int32 | Code index, `rot_in`, `rot_out`, fp32 bits of `unit` |

`rot_in` must be a power of two dividing `K` and at most `4096`; `rot_out`
must be a power of two dividing `N` and at most `128`. Metadata outside those
bounds is rejected before the first forward.

The buffers carry every field a `.fitq` `packed` record needs; a `.fitq`
container writer is not part of this change.

Positive row scales include FP16 subnormals down to `2^-24`. Scale-grid
candidates and row refits use that storage range. The reconstruction-error
guard still rejects a layer when its packed values cannot match the source
weight closely enough.

## Measured results

<!-- results:begin -->
Model: `ibm-granite/granite-3.1-1b-a400m-instruct` (24 layers, 32 experts,
top-8). Every recipe is calibrated on the same 256 C4 train documents
(`batch_size=4`); embeddings and the output head stay BF16. Checkpoints are
the same size: FITQ t3 593 MB, EXL3 3.0 597-598 MB, BF16 2674 MB.

**Accuracy.** KL is the mean forward KL(BF16 || quantized) per token over
65k WikiText-2 test and 65k C4 validation tokens (1024-token windows).
GSM8K Platinum is Evalution 0.0.21 `gsm8k_platinum` (CoT, 1,209 problems,
standard error about 1.2 points).

| Recipe | KL | Top-1 agree | WikiText-2 PPL | C4 PPL | GSM8K Platinum |
| --- | --- | --- | --- | --- | --- |
| BF16 | - | - | 9.793 | 11.452 | 34.1% |
| EXL3 3.0 `mul1` | **0.0996** | **85.0%** | **10.794** | **12.291** | 21.1% |
| EXL3 3.0 `3inst` | 0.1045 | 84.7% | 10.849 | 12.327 | 22.3% |
| EXL3 3.0 `mcg` | 0.1080 | 84.5% | 11.209 | 12.389 | **23.2%** |
| FITQ t3 + YAQA codes (see below) | 0.1235 | 84.1% | 11.138 | 12.594 | 16.1% |
| FITQ t3 (default) | 0.1284 | 83.2% | 11.149 | 12.598 | 20.7% |
| FITQ t3, `refit_scales=True` | 0.1285 | 83.0% | 11.085 | 12.618 | 17.2% |
| EXL3 3.0 `q4nx` | 0.1291 | 83.1% | 11.387 | 12.676 | 17.6% |

At a uniform 3 bits per weight on this model, FITQ t3's KL is level with
EXL3 `q4nx` and 19-29% higher than `mcg`, `3inst` and `mul1`. On GSM8K
Platinum it is within noise of `mul1` and `3inst`, 2.5 points behind `mcg`
and 3 points ahead of `q4nx`. The code itself explains most of
it: on iid Gaussian tiles the t3 trellis reaches 16.9 dB SNR against 17.6 dB
for EXL3's 3-bit `mcg` codebook (the 3-bit rate-distortion bound is 18.1 dB),
and widening the beam from 128 to 2048 survivors does not close the gap.
Per matrix, FITQ has 37% lower Hessian error than EXL3 `mcg` on the attention
projections but 19% higher on the expert matrices, which hold almost all of
this model's weights. The specification's own published results use
per-tensor mixed code types and two-sided rounding, neither of which this
uniform comparison exercises.

**Speed.** Decode is greedy batch-1 generation of 128 tokens; prefill is one
2048-token forward. Both formats run their native kernels; this MoE's decode
is dominated by the per-expert module loop both share.

| GPU | Format | Decode tok/s | Prefill 2048 | Peak memory |
| --- | --- | --- | --- | --- |
| RTX 4090 | FITQ t3 (`FITQCudaLinear`) | **21.7** | **170 ms** | 1.02 GiB |
| RTX 4090 | EXL3 3.0 `mcg` | 15.7 | 286 ms | 1.02 GiB |
| RTX 4090 | FITQ t3 (`FITQLinear`, Torch) | 3.4 | 1036 ms | 5.81 GiB |
| Radeon AI PRO R9700 | FITQ t3 (`FITQCudaLinear`) | **11.8** | **304 ms** | 1.02 GiB |
| Radeon AI PRO R9700 | EXL3 3.0 `mcg` | 6.8 | 486 ms | 1.06 GiB |

Single-matrix t3 GEMV at one token reaches about 1.1 TB/s of packed-weight
bandwidth on an RTX 4090 (14336 x 4096) and about 490 GB/s on an R9700.

**Solvers.** Layer-level study on 18 matrices (q/o projections and the two
busiest experts of layers 0, 12 and 23) with real calibration Hessians.
Numbers are the geometric mean of `tr(E H E^T) / tr(W H W^T)`:

| Solver driving the FITQ t3 encoder | Proxy error | vs EXL3 `mcg` |
| --- | --- | --- |
| No error feedback (RTN-like, identity H) | 0.00901 | 3.90x |
| Block LDLQ (default) | 0.00222 | 0.96x |
| Block LDLQ, damping 0.025 | 0.00224 | 0.97x |
| Block LDLQ + 7-point row-scale grid | 0.00222 | 0.96x |
| Block LDLQ, beam 512 | 0.00217 | 0.94x |
| Block LDLQ + row-scale refit | 0.00213 | 0.92x |

GPTQ-style error feedback is essential; damping, scale grids and wider
beams barely move it. GPT-QModel's two-sided YAQA solve (`cptc_yaqa`,
built for CPTC) drives the FITQ encoder unchanged when its feedback is
computed in FITQ's rotated basis, because both work on 16 x 16 tiles. On
held-out data it lowers the two-sided proxy (the YAQA estimate of a matrix's
KL contribution) by 28% against LDLQ. Applied to every projection of the
model it lowers KL from 0.1277 to 0.1235 but scores 16.1% on GSM8K
Platinum against 21.4% for the same-pipeline LDLQ control (the control's KL
0.1277 and GSM8K 21.4% match the real checkpoint's 0.1284 and 20.7%). The
two-sided sketches fit the BF16 distribution on general text at the cost of
multi-step reasoning, so YAQA is not offered for FITQ; block LDLQ stays the
solver.
<!-- results:end -->

## Limitations

* `packedrow`, `plain8` and `int8row` storage kinds and the `.fitq`
  container itself are not implemented; embeddings and the output head stay
  unquantized.
* The A8 activation route (`FORMAT.md` §9.2) is not implemented; inference is
  A16 (fp16/bf16/fp32 activations).

### Finite extreme activations

The unnormalized Walsh-Hadamard butterfly can grow by the block width before
the final `1 / sqrt(block)` normalization. A finite activation row whose
normalized projection is representable can therefore exceed the FP32 range
inside the butterfly. The portable `hadamard_blocks` and
`_hadamard_blocks_owned` helpers scale only rows whose peak can overflow; the
native input rotation checks the result and retries overflowing chunks with an
exact power-of-two pre-scale. The native output rotation checks each chunk's
peak after the epilogue and uses the unscaled butterfly for safe chunks.
Multi-warp chunks combine the range vote with the shared-memory staging
barrier. At-risk raw chunks repeat the epilogue with the pre-scale applied
in FP64 before converting to FP32. The backward pass applies the same
transform to the incoming gradient and selects its scale from the gradient
itself.

| Case | Previous behavior | Current behavior |
| --- | --- | --- |
| Ordinary finite row or chunk | Unscaled butterfly | Same unscaled butterfly, bitwise unchanged |
| Extreme finite row whose normalized projection fits | Intermediate sum overflows to `inf`/`nan` | Scale by the block's exact power-of-two inverse, then restore after normalization |
| Native input rotation | FP32 butterfly without a range guard | Per-block finite check after the butterfly; overflowing chunks rerun with an exact power-of-two pre-scale |
| Native output rotation | FP32 butterfly without a range guard | Check the chunk peak and pre-scale only when needed. Apply the raw pre-scale before converting to FP32. |
| Torch backward | Differentiate through the forward arithmetic | Apply the range-safe Hadamard to the incoming gradient using its own peak |

### Activation range before the native output rotation

Fused MMA and vendor GEMM read the FP32 input rotation through FP16 or BF16
operands. A rotated coefficient in the subnormal range can round to zero or
lose much of its precision. `narrow_rotated_kernel` writes zero for these
coefficients and records their positions in a per-row bit mask.
`recover_subnormal_terms` decodes only the packed entries needed to add those
terms to the projection. Non-finite operands or projections still take
`recover_rotated_product` for full packed recovery.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Input to MMA and prefill | Narrow every coefficient and recover rows for overflow or a nonzero-to-zero cast. | Mask coefficients in the subnormal range in `narrow_rotated_kernel` and recover their contributions in `finish_kernel`. |
| Prefill weights | Decode scaled weights directly into FP16 or BF16, where weights could underflow or overflow. | Decode exact `q - floor(c)` into the 16-bit workspace. `finish_kernel` applies the centre correction and checkpoint scales after accumulation. |
| Prefill output | ROCm rounded the vendor GEMM output to the activation dtype. | `fitq_forward` requests FP32 GEMM output on both platforms and leaves the final cast to `finish_kernel`. |

```mermaid
flowchart TD
    A["fitq_rotate_in produces FP32 activations"] --> B{"16-bit MMA or prefill?"}
    B -->|yes| C["narrow_rotated_kernel tracks subnormal positions and overflow"]
    B -->|no| D["Use the existing projection operands"]
    C --> E["Fused MMA or vendor GEMM with exact centered codes"]
    D --> F["Packed GEMV or FP32 vendor GEMM"]
    E --> G{"finish_kernel checks the projection and row flags"}
    F --> G
    G -->|non-finite packed projection| H["recover_rotated_product recomputes the packed dot product"]
    G -->|subnormal| I["recover_subnormal_terms adds omitted contributions"]
    G -->|ordinary| K["Apply centre correction and scales to code products"]
    I --> K
    K --> J["Inverse output rotation, bias and cast"]
    H --> J
```

GEMV consumes the FP32 rotation directly. The bit masks are temporary and
use one bit per input coefficient and one summary bit per mask word,
with each row padded to full 32-bit words.

## Memory and scratch

`FITQProcessor` builds the EoRA `w - wq` difference in one preallocated FP32
plane with bounded row chunks instead of widening both operands into separate
full planes.  The replay weight shares its device storage with the processor
state and is moved to CPU once by EoRA or `submodule_finalize`, after the
EoRA difference is released.  The task's packed payload (`streams`, `s_row`,
`sign_in`, `sign_out`) already arrives on CPU and is not copied again.

| Mechanism | Before | After |
| --- | --- | --- |
| EoRA difference | Two full FP32 casts plus a full FP32 result | One preallocated FP32 plane filled in row chunks |
| Replay staging | Full CPU copy beside the device replay | Shared device storage; one CPU move at finalize or in EoRA |
| Finalize order | Difference still live during the CPU copy | Difference popped first, then replay storage moves |

At 2048 x 2048 FP16 on an RTX 4090 the processor peak drops from 48.0 MiB to
16.0 MiB and the staging pass from 884.8 us to 34.6 us (6 alternating rounds,
3.0% noise floor); the same shape on an RTX 5090 moves 898.7 us to 33.9 us
with the same 16.0 MiB peak.  See
[FITQ processor replay and EoRA diff scratch](kernel-scratch-lifecycle.md#fitq-processor-replay-and-eora-diff-scratch)
for the diagrams, CPU row and limitations.

### Solver scratch

`FITQ.quantize_weight` bounds every temporary beside its owned weight, decoded
and Hessian planes: rotations use 8 MiB row/column chunks, row RMS uses
2M-element row tiles, candidate scoring widens 1M-element FP32 difference
blocks to FP64, refit uses 256K-element FP64 row tiles and scales the winning
decoded plane in place, and the final relative-error check accumulates FP64
row tiles.  The Hessian rotation writes its second butterfly back over the
output plane, non-winning candidates are released immediately, and the
Hessian, factor, metric and rotated weight are released before the inverse
rotation and loss.  All row-independent reductions keep the legacy arithmetic,
so streams, row scales, signs and weights are bitwise identical.

On an RTX 4090 at 2048 x 2048 the solver peak drops from 242.1 MiB to
134.2 MiB; at 4096 x 4096 it drops from 968.1 MiB to 428.2 MiB.  The full
table, per-stage numbers and CPU rows are in
[FITQ quantization solver scratch](kernel-scratch-lifecycle.md#fitq-quantization-solver-scratch).
