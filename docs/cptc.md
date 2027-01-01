<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Computed Permutation Trellis Coding

CPTC, introduced by Muhammed Fatih Balın, quantizes blocks of weights
jointly. A two-pass Viterbi search picks a tail-biting bitstream for each
block. During inference, the decoder multiplies each overlapping state by
two fixed coefficients and adds the top bits of their 16-bit products to
index a small codebook. [CPTC paper](https://arxiv.org/abs/2611.22019)

The encoder uses the tail-biting bitshift trellis construction from QTIP by
Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa. [QTIP paper](https://arxiv.org/abs/2406.11235)

## Quantize and load

```python
from gptqmodel import PlacementConfig
from gptqmodel import CPTCConfig, Quantize

qcfg = CPTCConfig(bits=4, trellis_depth=16, block_size=128, device="cuda:0")
artifact = Quantize(qcfg, model="path/to/dense-model").Run().save("path/to/cptc-checkpoint")

model = artifact.load(placement=PlacementConfig(device="cuda:0"))
```

`bits` accepts 1–6. `trellis_depth` ranges from `bits` to 16, and `table_q`
ranges from `bits` to 6. The block size is 128 or 256 values. Dynamic rules
can change the bit rate or exclude layers. For the installed PyTorch runtime,
`cuda:0` is the execution device on both NVIDIA and AMD. Use `device="cpu"`
for CPU quantization. A shallower trellis reduces the encoder's state count.

On CPU the encoder runs the same two-pass search in a native C++ kernel.
Blocks are independent and run in parallel; the branch loop uses AVX2 or
AVX-512 when the host provides it and a portable scalar path otherwise. The
FP32 Torch search remains the fallback when the extension cannot build.

Load CPTC safetensors checkpoints with `GPTQModel.load`.

## Codebook and scale storage

`CPTCConfig` defaults to `codebook=CPTCodebookConfig()`, which selects
`format="fitted_bf16"`. GPT-QModel fits
one absolute BF16 codebook per projection. It starts with the Gaussian table
at the projection's RMS, then alternates tail-biting Viterbi assignments
with centroid updates on sampled weight blocks. A separate subset of weight
blocks selects the final table. The packer encodes the projection using
those exact BF16 levels and saves no scale tensor.

The fitted BF16 Lloyd update counts and sums assignments by cell. When the
training samples fit exactly in the FP64 accumulator in any addition order,
the fit uses fixed-size indexed accumulators.

```mermaid
flowchart LR
    A["Before: each sample's cell"] --> B["Expand into a sample-by-cell assignment matrix"]
    C["Now: each sample's cell"] --> D{"FP64 cell sums are exact in any order?"}
    D -->|Yes| E["Add to a fixed-size cell accumulator"]
    D -->|No| F["Keep the original dense reduction order"]
```

Import `CPTCodebookConfig` from `gptqmodel` and set
`codebook=CPTCodebookConfig(format="e2m5")` to use the Gaussian E2M5 lookup and
FP32 block scales for a new quantization. Older checkpoints without a
codebook marker load with the E2M5 layout.

### In-stream scales

Set `codebook=CPTCodebookConfig(format="instream_log8")` to keep the E2M5
codebook and encode one 8-bit scale per 64 weights using trellis parity.
Each consecutive group of eight emitted symbols carries one bit of the
scale byte, least-significant bit first. The stream retains its configured
bits per weight. A single FP32 RMS-derived anchor per projection sets the
units for the scale bytes. Code zero means zero scale. Codes 1 through 255
decode to `anchor * 2**((code - 128) / 32)`.

Appendix A.4 specifies the parity construction. GPT-QModel uses the
logarithmic scale representation above and fits the codes to the
64-weight groups during packing. CUDA and HIP use the single-parity
heuristic for 3- and 4-bit, depth-16 encoding and retry with both parities
when a path fails validation. The portable encoder keeps both parities.
Native CUDA and HIP inference decodes weight tiles before multiplication
for this format. [CPTC paper, Appendix A.4](https://arxiv.org/pdf/2611.22019#page=21)

| Stage | FP32 block scales | In-stream scales |
| --- | --- | --- |
| Pack | `_encode_block_batch` normalizes each block and runs Viterbi. | `encode_scaled_parity` normalizes each 64-weight group and runs parity-constrained Viterbi. |
| Save | Store FP32 scale bits for each block. | Store parity in the existing stream and one FP32 anchor per projection. |
| Decode | Read each scale from its tensor. | `packed_scale_codes` recovers the scale bytes and `decode_scale_codes` converts them to FP32. |

```mermaid
flowchart TD
    A["encode_scaled_parity chooses 8-bit scale codes"] --> B["encode_parity runs Viterbi with parity constraints"]
    B --> C{"Closed path and matching scale bytes?"}
    C -->|Yes| D["pack_states writes the trellis"]
    C -->|Heuristic path failed| E["Retry with both parities"]
    E -->|Valid| D
    E -->|Invalid| F["Raise RuntimeError"]
    D --> G["packed_scale_codes recovers the scale bytes"]
    G --> H["decode_scale_codes applies the projection anchor"]
    classDef error fill:#ffdddd,color:#411,stroke:#a22
    class F error
```

## YAQA calibration

The calibrated path uses Sketch B and two-sided adaptive rounding from Yet
Another Quantization Algorithm (YAQA), introduced by Albert Tseng, Zhaofeng
Sun, and Christopher De Sa. [YAQA paper](https://arxiv.org/abs/2505.22988) · [YAQA reference implementation](https://github.com/Cornell-RelaxML/yaqa-quantization)

```python
from gptqmodel import CPTCConfig, CalibrationConfig, Quantize

qcfg = CPTCConfig(bits=3, block_size=256, yaqa=True, yaqa_seed=2718, device="cuda:0")
data = CalibrationConfig(dataset=calibration_samples, batch_size=8)
Quantize(qcfg, model="path/to/dense-model", data=data).Run().save("path/to/calibrated-cptc")
```

`yaqa=True` gathers input and output partial-trace Fisher sketches from the
dense model, using next-token samples drawn from its own distribution.
It rotates the weights and sketches with signed Hadamard transforms, damps
each sketch by 0.01 of its mean diagonal, and uses two-sided block LDL error
feedback to form the tile targets for Viterbi. The tiles are 8 × 16 with
128-weight blocks and 16 × 16 with 256-weight blocks. The default codebook
fit uses the rotated projection before the two-sided feedback pass.
The legacy E2M5 path uses 0.9 loading and applies a range bound per tile.
It uses the same decoded tile for validation and two-sided feedback.

```mermaid
flowchart LR
    A["Before: select E2M5 trellis path"] --> B["Decode and check the tile"]
    A --> C["Decode the tile again for feedback"]
    D["Now: select E2M5 trellis path"] --> E["Decode and check the tile"]
    E --> F["Reuse the checked tile for feedback"]
```

Calibration holds the complete teacher and its FP32 sketch pairs on the
quantization device. Both projection dimensions need a supported Hadamard
width and must be divisible by their tile dimensions. The [CUDA/HIP
triangular solver](gpu-triangular-solve.md) reads the Cholesky views
directly for the measured FP64 block-feedback shapes.

For a short token sequence, `HessianSketch.add` usually contracts the
token Gram matrices in FP32. It checks the retained gradient energy for
each input and output feature before updating the sketches. If either
side shows cancellation, it contracts the token axis in FP64 before
squaring and accumulates one 256-row gradient panel at a time. The
previous short path always used the token Gram formulation.

Every transient contraction plane is bounded: the long-token branch
accumulates `G = gradients.T @ inputs` and its squared operand norms in
48 MiB token chunks, the short-token branch evaluates each
`_retains_column_energy` check in an 8 MiB reusable feature chunk, and the
FP64 fallback contracts 16 MiB token chunks inside each 256-column panel.
The remaining projections, grams and weight gradient are smaller than the
persistent sketches they update. The short branch keeps the previous
arithmetic bit for bit; the long branch changes only the FP32 token
accumulation grouping. See
[CPTC YAQA Hessian sketch scratch](kernel-scratch-lifecycle.md#cptc-yaqa-hessian-sketch-scratch)
for the lifecycle, measurements and regression tests.

A layer whose MLP is conditional (dense or routed experts, such as Qwen3-MoE)
lists both layouts in its module tree. Only one exists on a given layer, so
the sketch collector skips the branch the layer does not have and quantizes
the routed experts.

The CPTC paper's LLM experiment uses these transforms and two-sided rounding
with a larger Sketch B corpus. GPT-QModel traverses each tile in row-major
order. Both codebook formats use the same packed trellis layout. [CPTC paper](https://arxiv.org/abs/2611.22019)

```mermaid
flowchart LR
    A["Before: finite positive projection RMS"] --> B["Use direct norm"]
    C["Now: finite projection RMS"] --> D{"RMS stays above the square-underflow boundary?"}
    D -->|Yes| E["Use direct norm"]
    D -->|No| F["Normalize by the peak and accumulate energy"]
```

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B{"CPTCConfig.yaqa"}
    B -->|False| C["Choose codebook and encode source rows"]
    B -->|True| D["collect_hessian_sketches"]
    D --> J{"HessianSketch.add uses a short token axis?"}
    J -->|Yes| L["_add_gram_gradient token grams and projections"]
    L --> M["_add_gram_gradient; _retains_column_energy bounded chunks"]
    J -->|No| K["_add_direct_gradient token-chunk gradient and norms"]
    K --> N["_add_direct_gradient; _retains_direct_energy bounded slices"]
    M -->|Retained| E["Rotate weights and both sketches"]
    N -->|Retained| E
    M -->|Cancelled| O["_add_weight_gradient_panels bounded FP64 panels"]
    N -->|Cancelled| O
    O --> E
    E --> F["Choose codebook and encode tiles with two-sided LDL feedback"]
    C --> G["Save packed CPTC checkpoint"]
    F --> G
```

### Preserving small YAQA weight-gradient directions

Previously, the direct long-sequence contraction accumulated an FP32
weight gradient into both partial-trace sketches without checking whether
cancellation erased a feature.

```mermaid
flowchart TD
    A["Calibration input rows and output gradients"] --> B{"short token axis?"}
    B -->|Yes| C["_add_gram_gradient token grams and projections"]
    C --> D{"_retains_column_energy retained?"}
    B -->|No| E["_add_direct_gradient token-chunk gradient and norms"]
    E --> F{"_retains_direct_energy retained?"}
    D -->|Yes| G["Accumulate both partial traces"]
    F -->|Yes| G
    D -->|No| H["_add_weight_gradient_panels bounded FP64 panels"]
    F -->|No| H
    H --> G
```

Both branches evaluate their energy checks before updating any sketch and
share the bounded FP64 fallback. The short branch keeps the existing
projection factorization; the long branch contracts tokens in bounded
chunks. The short path remains bitwise identical, and the long path's
FP32 grouping stays within the same FP64-oracle error as the previous
full GEMM.

## E2M5 rounding grid

Offline Gaussian table fitting accumulates each Lloyd round by codebook cell.
When PyTorch enables deterministic algorithms on CUDA or ROCm, the fit uses
deterministic scatter-add for the weighted cell sums.

```mermaid
flowchart LR
    A["Before: weighted cell sums"] --> B["Weighted bincount"]
    C["Now: weighted cell sums"] --> D{"Accelerator fit with deterministic algorithms?"}
    D -->|Yes| E["Scatter-add into a zeroed table"]
    D -->|No| F["Weighted bincount"]
```

Each call to `fit_gaussian_table` builds one FP32 grid on the calling device
and reuses it to round every candidate. A standalone `snap_e2m5` call builds
a grid in its own execution context. CPU calls materialize the grid from
immutable scalar levels. Accelerator calls build it on the current stream.

| Entry point | Before grid reuse | With grid reuse |
| --- | --- | --- |
| `fit_gaussian_table` | Decode the grid per candidate. | Build one grid per fit and use it for all candidates. |
| `snap_e2m5` | Decode the grid on the input device. | Use a scalar table on CPU and decode on the input device elsewhere. |

```mermaid
flowchart TD
    A["fit_gaussian_table"] -->|Once per fit| C["_e2m5_grid"]
    B["snap_e2m5"] -->|Once per call| C
    C -->|CPU| D["Materialize FP32 grid from scalar levels"]
    C -->|Accelerator| E["Decode FP32 grid on the current stream"]
    D --> F["_snap_e2m5 rounds using the local grid"]
    E --> F
```

## Quantization and checkpoint flow

```mermaid
flowchart TD
    A["CPTCConfig validates bits, depth, taps and block size"] -->|Valid| B["WeightOnlyProcessor.submodule_finalize"]
    A -->|Invalid| E["Raise ValueError"]
    B --> C["CPTCLinear.pack_original on assigned quantization device"]
    C --> D["Fit a BF16 codebook or compute E2M5 block scales, then run Viterbi"]
    D -->|Finite weights| Q{"Decoded block values finite?"}
    D -->|Nonfinite weights| E
    Q -->|Yes| P["pack_states and _save_quantized write the CPTC payload"]
    Q -->|No| E
    P --> L["GPTQModel.load creates CPTCLinear"]
    L -->|Complete payload| F["CPTCLinear.post_init checks layout"]
    L -->|Missing packed fields| E
    F -->|Malformed layout| E
    F -->|Valid layout| R["CPTCLinear.forward"]
    classDef error fill:#ffdddd,color:#411,stroke:#a22
    class E error
```

| Stage | Base `46e5539e5` | CPTC |
| --- | --- | --- |
| Format resolution | `gptqmodel/quantization/config.py:10013` resolves supported checkpoint methods. | `METHOD.CPTC` resolves to `CPTCConfig` and `FORMAT.CPTC`. |
| Weight-only packing | `gptqmodel/looper/weight_only_processor.py:110` selects direct pack for GGUF, BitsAndBytes, and NF12. | CPTC joins direct pack and encodes on the selected worker device. |
| Checkpoint load | The native loader verifies the buffers declared by each quantized kernel. | CPTC requires the packed stream, table and coefficients. E2M5 also requires `.cptc_scale_bits`. |

For each output row, the input axis is divided into contiguous blocks and
the last block is padded with zeros. Each block stores `block_size * bits / 8`
bytes, little-endian, with its final windows wrapping to its own first bytes.
The two Viterbi passes search in FP32 and pin the shared boundary bits in
the second pass.
The default depth and tap width initialize from fitted Gaussian E2M5 tables.
Other geometries initialize from Gaussian conditional means. Legacy E2M5
encoding starts from a per-block RMS scale and raises it to bring the block's
positive and negative extremes into the reachable codebook range. If the RMS
scale would make a decoded code overflow FP32, the block is rejected instead of
silently clamping the scale below the codebook range. Both the non-finite-source
and decoded-overflow tests stay as device-side flags across the encoder's waves;
the owner observes them once after the last wave and rejects the weight before
any packed output is published, so a tile wave never drains an accelerator stream.

| Tensor | Checkpoint representation |
| --- | --- |
| `cptc_packed` | `uint8`, `[out_features, blocks, block_bytes]` |
| `cptc_table` | `2**table_q` entries. The default stores BF16 bit patterns in `int16`. E2M5 stores codes in `uint8`. Upper indices use a mirrored lookup and sign flip. |
| `cptc_coeffs` | `int32`, two 16-bit multiplication constants |
| `cptc_scale_bits` | E2M5 only. `int32` IEEE FP32 scale bits, `[out_features, blocks]`. |
| `cptc_scale_anchor_bits` | In-stream only. One scalar FP32 anchor stored as its `int32` bit pattern. |
| `bias` | Optional stored bias in its original FP16, BF16 or FP32 dtype |

With YAQA calibration, `cptc_packed` and `cptc_scale_bits` are indexed by
tile row and tile column. The checkpoint also carries two `int8` Hadamard
sign vectors, `cptc_input_signs` and `cptc_output_signs`. Inference applies
the input transform before the packed multiplication and inverts the
output transform before bias and final rounding.

Integer storage preserves the table and scale bit patterns during model dtype
conversion. A Q6 BF16 table takes 128 bytes per projection. Legacy FP32 scales
add 0.25 bits per weight for 128-value blocks or 0.125 for 256-value blocks,
before padding and per-layer metadata. See the [forward dtype contract](../contracts/kernel/forward-dtype.md)
for the module's activation dtype policy.

## Storage device contract

`quantize_weight` separates the device that runs the trellis search from the
device that owns the returned checkpoint payload. `device` selects the
encoder; `storage_device` selects the returned packed blocks, table,
coefficients and scales. The default is `weight.device`, which keeps the model
path's CPU checkpoint storage while the encoder runs on an accelerator.
An explicit `meta` storage target raises `ValueError` before encoding.
When a caller supplies a codebook, the payload keeps its own copy so the
caller can refit the table without changing previously encoded weights.

Before this contract, `quantize_weight` allocated `coeffs`, `packed` and
`scales` on `weight.device` and returned `table` there, even when `device`
was another accelerator. Each row batch was copied to `device` for encoding
and then copied back, so a cross-accelerator call silently paid a
device-to-device copy per batch and returned the payload on the weight's
device.

```mermaid
flowchart TD
    A["quantize_weight(weight, spec, device)"] --> B["Allocate coeffs, packed, scales on weight.device"]
    B --> C["Copy each row batch to device"]
    C --> D["Encode and pack on device"]
    D --> E["Copy packed and scales back to weight.device"]
    E --> F["Return table on weight.device"]
    G["weight.device != device"] -.->|"implicit per-batch copy"| C
    classDef removed fill:#ffdddd,color:#411,stroke:#a22
    class B,E,G removed
```

The encoder resolves the storage device before allocation. It rejects a
`meta` target or an implicit cross-accelerator placement.

```mermaid
flowchart TD
    A["quantize_weight(weight, spec, device, storage_device)"] --> B["as_torch_device normalizes device"]
    B --> C{"storage_device given?"}
    C -->|Yes| D{"storage_device is meta?"}
    D -->|Yes| F["Raise ValueError"]
    D -->|No| M["Resolve storage_device"]
    C -->|No| E{"weight.device and device are distinct accelerators?"}
    E -->|Yes| F
    E -->|No| G["storage_device = weight.device"]
    M --> H["Allocate coeffs, packed, scales on storage_device"]
    G --> H
    H --> I["Copy each row batch to device"]
    I --> J["Encode and pack on device"]
    J --> K["Copy packed and scales to storage_device"]
    K --> L["Return packed blocks, table, coefficients and scales on storage_device"]
    classDef error fill:#ffdddd,color:#411,stroke:#a22
    class F error
```

| Caller | Before | After |
| --- | --- | --- |
| CPU weight, accelerator encoder | Payload stayed on CPU | Payload stays on CPU by default; `storage_device=device` can place it on the encoder |
| Accelerator weight, same encoder device | Payload stayed on that accelerator | Unchanged |
| Accelerator weight, different encoder device | Payload returned on the weight's accelerator after implicit copies | `ValueError` unless `storage_device` is explicit |
| `CPTCLinear.pack_original` (direct) | Payload allocated on `weight.device`, then moved to the layer target | Allocates regular tensors on the resolved layer target for direct registration, including when called inside inference mode |

## Finalize packing pipeline

Weight-only finalization encodes each projection once. That encode is Python
plus the native encoder, and both hold the GIL, so a serial finalize loop
leaves every core but one idle while it packs. The encode now runs in the
CPU packing process pool that the GGUF and BnB packers already use; buffer
registration and module installation stay in the quantizing process.

Before, `WeightOnlyProcessor.submodule_finalize` built the kernel, encoded it,
and registered the payload in one call per module:

```mermaid
flowchart TD
    A["WeightOnlyLooper._finalize_subset_modules"] --> B["for each module in subset"]
    B --> C["_finalize_quantized_module"]
    C --> D["build_quant_module"]
    D --> E["CPTCLinear.pack_original"]
    E --> F["quantize_weight or quantize_calibrated_weight"]
    F --> G["register buffers and publish"]
    G --> B
```

After, the layer loop asks the processor to encode the whole layer first
(`WeightOnlyProcessor.parallel_prepack_layer`), then installs the returned
payloads in the same order the serial loop used. A layer that falls back still
gets the per-subset batch, and the serial path is the same three steps
in-process, so a host without the pool is unaffected.

```mermaid
flowchart TD
    A["WeightOnlyLooper layer loop"] --> L["_prepack_layer_modules"]
    L --> M{"processor.parallel_prepack_layer prepared modules?"}
    M -->|"more than 0"| N["one CpuProcessPool.map for the whole layer"]
    M -->|"0: not CPTC, GPU weight, or pool disabled"| P["_prepack_finalize_tasks per subset"]
    N --> B["for each subset"]
    P --> Q{"processor.parallel_prepack prepared modules?"}
    Q -->|"more than 0"| R["CpuProcessPool.map of encode_cptc_pack"]
    Q -->|"0"| T["serial pack path"]
    R --> B
    T --> B
    B --> C["_finalize_quantized_module"]
    C --> U{"named.state has a prepacked payload?"}
    U -->|"yes"| V["install_pack_tensors"]
    U -->|"no"| E["CPTCLinear.pack_original"]
    E --> G["register buffers and publish"]
    V --> G
    classDef fallback fill:#fff1d6,color:#431,stroke:#b70
    class T,E fallback
```

The layer-wide batch matters because subsets are small and unequal. On the
fixture below the layer's subsets hold 3, 1, 8 and 4 modules; finalizing them
one at a time dispatches four batches that leave most workers idle, and the
single-module subset runs entirely in the parent. One layer-wide batch keeps
every worker busy and lets the large projections overlap the small ones.

`CPTCLinear` splits the old `pack_original` into a picklable `pack_job`, a
module-level `encode_cptc_pack` worker entry point, and `install_pack_tensors`.
`CPTCLinear.pack_original` is now those three steps back to back.

`BaseQModel._quantize_weight_only` prewarms workers before calibration. The
parent loads the CPTC CPU extension so the workers can reuse the cached
binary. `shutdown_cpu_process_pool` runs when quantization returns or raises,
including a rejection before packing. Shutdown clears the prewarm owner
under the publication lock and terminates an already-published pool. A
prewarm that finishes loading the extension later observes its expired owner
and exits without publishing.

```mermaid
flowchart TD
    Start["_quantize_weight_only"] --> Warm["prewarm_cpu_process_pool"]
    Warm --> Calibrate["Validate calibration and capture sketches"]
    Calibrate -->|valid| Pack["Run WeightOnlyLooper"]
    Calibrate -->|raises| Exit["shutdown_cpu_process_pool"]
    Pack -->|returns or raises| Exit
    Exit --> Revoke["Revoke publication and terminate an existing pool"]
```

| Situation | Before | After |
| --- | --- | --- |
| CPTC, CPU weights, pool enabled | One encode at a time on the calling thread | Whole layer encoded in worker processes, installed serially |
| Layer batch unavailable | n/a | Per-subset `parallel_prepack`, then the serial path |
| CPTC, weight on a GPU | Encode on the module's device | Unchanged: both prepack entry points return `0` before encoding |
| Any non-CPTC direct packer | `pack_module` / `pack_original` | Unchanged: both prepack entry points return `0` |
| Pool disabled (`KernelConfig.cpu_pack_workers<=1`) or free-threaded build | Serial encode | Unchanged: `cpu_pack_workers()` gate returns `0` |
| Worker failure | n/a | The batch falls back to the serial path with a warning |

Each worker gets its own intra-op team (`cpu_pack_threads`). A CPTC encode
scales about 2x from 1 to 4 threads while an extra worker costs a full
interpreter, so a smaller pool of multi-threaded workers beats one
single-threaded process per core. On a 36-core host the pool is 8 workers x 5
threads.

On the q3-MoE YAQA fixture (hidden 2048, `moe_intermediate_size` 768, 4
experts, CPU), three interleaved runs of `scripts/`-style timing:

| Run | Serial | Per-subset batches | Layer-wide batch |
| --- | ---: | ---: | ---: |
| 1 | 9.462 s | 6.540 s | 4.760 s |
| 2 | 9.542 s | 6.532 s | 4.779 s |
| 3 | 9.484 s | 6.513 s | 4.813 s |
| Mean | 9.496 s | 6.528 s | 4.784 s |

That is 1.985x end to end, and 2.16x against the 10.354 s this fixture
measured before any of the worker work. Packing falls from 7.54 s serial to
2.17 s, and the remaining finalize/install step drops from 1.18 s to 2.5 ms
because nothing is encoded in the parent any more. Worker count alone is not
the win: the same 8 workers with one thread each measure 8.42 s, so the
per-worker team is what moves a large module (a 2048x2048 encode takes 2.37 s
on one thread and 1.17 s on sixteen).

The saved checkpoint is bit-identical to the serial path: 88 of 88 state-dict
tensors compare equal with `torch.equal` (dtype and shape pinned separately),
and identical again to the checkpoint saved before the worker path existed.
`tests/test_cptc_parallel_pack.py` pins the worker/serial payload equality,
the layer-wide batching and the fallback decisions;
`tests/test_threadx_cpu_pack_pool.py` pins the pool and thread-budget policy.

The win grows with depth, because each layer contributes a full batch while
calibration is paid once per layer either way. On a 4-layer, 8-expert fixture
(same hidden 2048, `moe_intermediate_size` 768, CPU) the same comparison is
56.099 s serial versus 22.191 s with the layer-wide batch, 2.53x, with 583 of
583 state-dict tensors identical. `tests/test_cptc_layer_prepack.py` pins the
end-to-end equality on a two-layer fixture by quantizing once serially and
once with four workers, then comparing every published tensor.

## Encoder dispatch

For a CPU trellis with carry bits, the quantizer can load the
`gptqmodel_cptc_cpu` JIT kernel from the packaged sources. CUDA and ROCm resolve
`gptqmodel_cptc` for the selected device. When `trellis_depth == bits`, each
symbol is independent and `viterbi_encode` selects the nearest codebook entry
in Torch. CPU quantization skips the extension load for that geometry.

The cached L16 FP16 encoder uses a transposed table layout. Quantization now
prepares that layout once while a codebook is live. The ordinary, parity,
and exact parity retry calls can all consume the prepared table.

```mermaid
flowchart LR
    A["Before: one fixed codebook"] --> B["Each wave copies the native table layout"]
    C["Now: one fixed codebook"] --> D["Prepare native layout once"]
    D --> E["Encode waves and parity retries"]
```

```mermaid
flowchart TD
    A["quantize_weight / fit_gaussian_table / quantize_calibrated_weight"] --> B["encoder_ops(device, bits, trellis_depth)"]
    B -->|CPU, depth equals bits| S["Return None before JIT"]
    B -->|CPU, depth exceeds bits| C["cptc_cpu.cpu_ops()"]
    B -->|CUDA or ROCm| E["native_ops(device)"]
    S --> V{"viterbi_encode"}
    C -->|JIT ready or build failed| V
    E -->|JIT ready or unavailable| V
    V -->|depth equals bits| I["Torch nearest codebook entries"]
    V -->|carry bits and native ops| N["native.encode"]
    V -->|carry bits and no native ops| T["_viterbi_reference"]
    classDef fallback fill:#fff1d6,color:#431,stroke:#b70
    class T fallback
```

Inside the CPU kernel, blocks run in parallel and each branch step is selected
once from the host ISA. Requesting an ISA the host lacks falls back to its best
available path, and all paths return the same discrete windows.

```mermaid
flowchart LR
    A["cptc_cpu.encode with isa"] --> B["resolve_isa"]
    B -->|AVX-512 available| C["AVX-512 branch step"]
    B -->|AVX2 available| D["AVX2 branch step"]
    B -->|neither| E["scalar branch step"]
    C --> F["same path bits"]
    D --> F
    E --> F
```

| Encoder caller | Before | After |
| --- | --- | --- |
| CPU `quantize_weight` with carry bits | `native_ops(cpu)` returned `None` before the CPU encoder was added | `encoder_ops` can load the CPU JIT kernel and falls back to the FP32 Torch search on build failure |
| CPU `trellis_depth == bits` | `encoder_ops` attempted a JIT load before Torch selected each symbol independently | `encoder_ops` returns before the JIT load and Torch selects each symbol independently |
| CPU `fit_gaussian_table` | Torch reference on CPU | CPU native kernel when available |
| CPU YAQA `quantize_calibrated_weight` | Torch reference on CPU | CPU native kernel when available |
| CUDA and ROCm | `native_ops(device)` selected the accelerator kernel | Unchanged |

## Inference dispatch

```mermaid
flowchart TD
    A["CPTCLinear.forward"] --> B{"native_ops supports this device ordinal and JIT loads?"}
    B -->|Yes| C{"Resident packed weights and eligible inference rows?"}
    C -->|1 to 16 eligible FP16 or BF16 rows| Y{"YAQA rotation requires a wide path?"}
    C -->|17 rows with the qualified Ada geometry| D
    Y -->|No| D["cptc_mma decodes into CUDA MMA or RDNA4 WMMA fragments"]
    Y -->|Yes| E
    C -->|No| E["cptc_decode builds one FP32 weight tile at a time"]
    B -->|CPU or unsupported GPU| F["decode_weight builds a Torch FP32 weight tile"]
    B -->|JIT build fails| W["Log the extension error"] --> F
    E --> G["linear_wide_bias uses a wide reduction and bias"]
    F --> G
    D --> H["FP32 split reduction and bias"]
    H --> R["Round once to the input dtype"]
    G --> R
    classDef fallback fill:#fff1d6,color:#431,stroke:#b70
    class W fallback
```

| Path | Device contract | Runtime evidence |
| --- | --- | --- |
| Fused FP16 and BF16 | NVIDIA SM80+ | RTX 4090 (`sm_89`) and RTX 5090 (`sm_120`) |
| Fused FP16 and BF16 | ROCm RDNA4 wave32, `gfx1200` and `gfx1201` | Built both targets, ran on Radeon AI PRO R9700 (`gfx1201`) |
| Tiled native decode with FP32 matmul | Same GPU families, prefill or FP32 input | RTX 4090, RTX 5090, R9700 |
| Tiled Torch decode with FP32 matmul | CPU and fallback on other CUDA or ROCm architectures | CPU validated |

At 17 rows, NVIDIA Ada uses one native launch for 4096-wide BF16 projections
with 4096 or 11008 outputs, the 4-bit depth-16 BF16 codebook, 128-value blocks,
table Q6, and no YAQA. This case previously decoded FP32 weight tiles. The
native launch covers the extra row with a third input tile.

The fused path multiplies the exact E2M5 values on the matrix units and
applies the per-block scales in FP32. Bias joins the complete FP32 result.
YAQA rotates the input in FP32. The eager matrix-unit path tests the FP16
or BF16 cast for non-finite values and checks whether it changed any component
below the target dtype's smallest normal magnitude. Such calls use tiled decode
with the FP32 rotations. Exactly representable subnormals remain eligible for
MMA. Compiled or graph-captured YAQA FP16/BF16 calls also use tiled decode.
Prefill holds a decoded tile only for its matmul. Every path retains the
four packed checkpoint tensors and optional bias between forwards. The
projection-fusion inventory classifies CPTC as a separate format.

The Torch fallback also bounds its activation scratch. YAQA creates one owned
FP32 activation copy, folds the input-sign multiply and Hadamard butterfly into
it, and releases the FP32 output buffer after the final cast. When the visible
output is larger than a decoded weight tile, each output tile is written into
one FP32 buffer instead of retaining every tile and a concatenated copy;
smaller outputs keep the tiled list so the preallocated buffer cannot overlap
the weight-tile peak. The CPU Hadamard uses a ping-pong buffer rather than
three full-size intermediates and consumes the owned activation and output
planes without an extra clone. On a 2048 x 2048 CPU YAQA layer the live peak
falls from 90.1 MiB to 50.1 MiB, and on an RTX 4090 4096 x 4096 BF16 prefill
the M=2048 peak falls from 160.0 MiB to 96.1 MiB with bit-identical output.
See [CPTC and FITQ CPU and Python residual scratch](kernel-scratch-lifecycle.md#cptc-and-fitq-cpu-and-python-residual-scratch)
and [kernel scratch lifecycle](kernel-scratch-lifecycle.md#cptc-and-fitq-inference-scratch).

The native MMA path (`rows <= 17`) writes one FP32 partial per K-block split
and reduces them with `sum(0)`. Its split count is capped by an 8 MiB partial
budget, so a wide 11008-output projection keeps at most 8.06 MiB of split
scratch instead of 11.42 MiB; the 4096-wide case stays at 16 splits and
unchanged peak. See
[CPTC native MMA split-K partial](kernel-scratch-lifecycle.md#cptc-native-mma-split-k-partial).

### Apple Silicon MLX/Metal

`MlxCPTCLinear` transfers the four packed checkpoint tensors unchanged and
decodes them with `mx.fast.metal_kernel`. The fused GEMV is the exact path:
four lanes cooperate on each output row, decode a 128- or 256-value window per
lane and reduce the partial dot products in FP32 SIMD. It covers eight tokens
on any shape and sixteen on a layer at least twice as wide as it is deep;
wider batches use the decoded weight. Each decoded value goes straight into the
dot product, so a 128- or 256-value block never occupies registers. A layer up
to 72 Mi values
(288 MB FP32) decodes its weight in one call for prefill; larger layers decode
2048 output rows at a time. Both paths guard columns past `in_features` when
the block width does not divide it. The one-shot prefill measured 0.40 ms and
0.52 ms at 128 and 512 tokens against 2.16 ms and 2.19 ms for the 512-row tile
loop, with unchanged prefill accuracy. On a 4096 x 14336 MLP layer the shipped
path runs at 1.01 ms and 1.26 ms, against 7.16 ms and 7.29 ms before.

Both CPTC layouts are transferable. A YAQA checkpoint keeps its tile-packed
weights and the input/output sign vectors; the forward applies the normalized
Hadamard input rotation, decodes the tile layout, multiplies on Metal, then
applies the inverse output rotation and bias. The Hadamard port uses the same
`get_hadK` factorization as the Torch path, including non-power-of-two widths
such as 3072.

On an M5 Ultra with a synthetic `K=N=4096`, 4-bit, block-128 layer, MLX
measured 0.45 ms, 0.65 ms, 0.45 ms, 0.69 ms and 0.39 ms at 1, 8, 16, 32 and 64
tokens for the direct layout; the portable Torch MPS fallback measured 21.1 ms
to 22.8 ms across that range. The first two are the exact GEMV at relative L2
`1.2e-6`; the rest use the decoded weight at `7.7e-4` and are 1.8-4.7x faster
than the GEMV would be.
For YAQA the same geometry measured 0.85 ms, 0.82 ms and 0.99 ms against
6.67 ms, 7.46 ms and 7.43 ms on Torch MPS. The fused GEMV matches the Torch CPU
reference at FP32 rounding scale, and prefill stays at relative L2 `7.6e-4`.
See [MLX runtime](mlx-runtime.md#tetra-and-cptc-linear-dispatch).

## Measurements

The fitted 4-bit, depth-16, 256-value codebook reached 3.934 effective bits
on 524,288 held-out standard-normal values. The decoder matched the
independent bitstream oracle exactly for all six rates. The two native
Viterbi schedules produced the same packed codes as the FP32 Torch reference
in the tested blocks. Native FP16 and BF16 outputs met `rtol=atol=2e-3`
against the independently decoded FP64 result rounded to the output dtype.
A small Llama checkpoint produced identical BF16 logits through the native
and Transformers loaders.

The 4-bit, 4096 × 4096 fixture with FP32 bias retains 8,929,352 bytes on
each device. The table shows FP16 warm-input medians from seven CUDA event
timing batches of 40 calls at 1 and 16 rows and 10 calls at 128 rows.
The allocation column measures peak live bytes above the pre-call baseline,
including temporary outputs and BLAS workspace.

| Device | Rows | Latency | Peak extra allocation |
| --- | ---: | ---: | ---: |
| RTX 4090 | 1 | 50 µs | 0.27 MiB |
| RTX 4090 | 16 | 104 µs | 4.25 MiB |
| RTX 4090 | 128 | 260 µs | 27.38 MiB |
| Radeon AI PRO R9700 | 1 | 177 µs | 0.27 MiB |
| Radeon AI PRO R9700 | 16 | 201 µs | 4.25 MiB |
| Radeon AI PRO R9700 | 128 | 1,158 µs | 99.25 MiB |

For 512 resident blocks of 128 values at 4 bits and depth 16, Viterbi reached
18.65 million values/s on the RTX 4090 and 1.53 million values/s on the R9700
with the register-cached E2M5 codebook. The generic FP32-codebook search
reached 0.31 and 0.13 million values/s on the same devices. The timings cover
the two passes and the backtrace. Test runtimes were PyTorch `2.15.0+cu132`
and `2.16.0.dev20261025+rocm10.1` respectively.

The CPU encoder keeps the same discrete outputs as the Torch search. An
8-thread run of the 4-bit, depth-16, 128-value fixture measured medians of
5 native and 1 Torch sample:

| Weight shape | Blocks | Torch reference | Native CPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 128 × 128 | 128 | 2.78 s | 87 ms | 32× |
| 512 × 512 | 2,048 | 48.6 s | 1.52 s | 32× |

Reproduce with `python scripts/benchmark_cptc_cpu.py --threads 8`.

The no-carry Torch fallback (`trellis_depth == bits`) batches its argmin error
plane under the same 128 MiB scratch budget instead of materializing every
block at once; see
[CPTC and FITQ CPU and Python residual scratch](kernel-scratch-lifecycle.md#cptc-and-fitq-cpu-and-python-residual-scratch).

Run `python -m pytest tests/test_cptc.py` on each GPU runtime and on CPU.
GPU cases skip on other architectures and fail when a supported device
cannot build or run the native extension.

[Implementation PR #5959](https://github.com/ModelCloud/GPTQModel/pull/5959) · [Tracking issue #5954](https://github.com/ModelCloud/GPTQModel/issues/5954)
