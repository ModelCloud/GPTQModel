# Tenstorrent GPTQ execution

GPT-QModel uses the Torch/XLA device family for Tenstorrent instead of treating
the cards as CUDA, XPU, or a generic "all devices" fallback. The distinction is
required for both dispatch and correctness: Tenstorrent's current PJRT lowering
does not provide the exact packed-word integer operations used by the portable
Torch GPTQ kernel.

There are three Tenstorrent backends, all validated on four Blackhole p300c
cards:

| Backend | Kernel | Execution path | Reaches TTNN |
| --- | --- | --- | --- |
| `BACKEND.GPTQ_TT_XLA` | `XLALinear` | Python -> Torch/XLA -> StableHLO -> PJRT TT -> TT-MLIR | indirectly, bundled in the PJRT plugin |
| `BACKEND.GPTQ_TTNN` | `TTNNLinear` | Python -> `ttnn.MeshDevice` | directly, no StableHLO or PJRT |
| `BACKEND.GPTQ_TT_BF8` | `TTNNBlockFloat8Linear` | Python -> `ttnn.MeshDevice`, weights converted to `bf8_b` | directly, no StableHLO or PJRT |

The two `ttnn.MeshDevice` backends are grouped by
`gptqmodel/utils/backend.py:NATIVE_TTNN_BACKENDS`; device selection, host
staging, device counting and the thermal gate all branch on that one set.

`AUTO` still resolves to `XLALinear` so an existing model load never changes
execution backend silently; the native kernel must be requested explicitly.
Standard CPU PyTorch is used in both cases; no special PyTorch hardware build is
required.

Every dtype used here — including the native `bf4_b`/`bf8_b` block-float grid — is
defined at the bit level, for both weights and arithmetic, in
[`hw/dtypes.md`](../hw/dtypes.md). Hardware measurements for this box are in
[`hw/tenstorrent.md`](../hw/tenstorrent.md).

## CPU kernels

[`gptqmodel_ext/ttbfp/`](../gptqmodel_ext/ttbfp/) executes the same packed
`bf8_b`/`bf4_b`/`bf2_b` block floats on ordinary CPUs, with no Tenstorrent
runtime, PJRT plugin, or card present. It is a standalone C/C++ extension with a
quantizer validated bit-for-bit against the upstream `tt-llk` helpers and fused
dequantize+GEMM microkernels for scalar, AVX2+FMA and AVX-512. This makes it
possible to check a converted checkpoint, reproduce a TT numerical result, or
develop against the block-float formats on a laptop or CI runner. Build it with
`make -C gptqmodel_ext/ttbfp` for CPU development and testing. See
[`docs/tt-blockfloat-cpu.md`](tt-blockfloat-cpu.md) for the dtype definition,
layouts, dispatch, and measured performance.

The two backends are mutually exclusive within one process. TT-Metal allows a
single runtime owner per chip, and initializing the PJRT plugin is irreversible,
so a process that has used `XLALinear` cannot then open a `ttnn.MeshDevice`.

## Torch/XLA execution path

The Python model does not send a kernel directly to TT-Metal. PyTorch records
the graph, Torch/XLA converts it to StableHLO, the PJRT TT plugin lowers it
through TT-MLIR, and the bundled TT-Metal runtime issues device programs. For
the current kernel, the matmul itself executes on the card while nibble
expansion and dequantization are expressed as staged device operations.

```mermaid
flowchart LR
    A["Python + Transformers"] --> B["GPTQModel.load"]
    B --> C["device=AUTO or xla:N"]
    C --> D["select_quant_linear"]
    D --> E["XLALinear"]
    E --> F["Torch/XLA StableHLO"]
    F --> G["PJRT TT plugin"]
    G --> H["TT-MLIR lowering"]
    H --> I["bundled TTNN / TT-Metal"]
    I --> J["4x p300c"]

    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    K["Explicit gptq_torch<br/>or unsupported contract"]:::fail --> L["raise before forward"]:::fail
```

`AUTO` considers `XLALinear` only when the selector family is `DEVICE.XLA`.
An explicit `BACKEND.GPTQ_TT_XLA` selects the same class and still validates the
device, format, dtype, layout, and shape contract. Lazy device probing means a
library import alone does not deliberately start PJRT or claim cards.

## Packed checkpoint conversion

The checkpoint remains GPTQ words, scales, zeros, and `g_idx` on disk. After
placement, `repack_gptq_for_tt()` builds an output-major packed layout on CPU:
it transposes the still-packed words, writes exact little-endian uint8 byte
planes, and then uploads those planes to the selected `xla:N` card. This avoids
the inexact 32-bit shift path on the device.

Forward expands the packed nibbles only for the active computation. No dense,
dequantized, or expanded weight cache survives the call.

```mermaid
flowchart TD
    A["checkpoint qweight int32<br/>in-major words"] --> B["exact CPU word transpose"]
    Z["checkpoint qzeros<br/>GPTQ v1 or v2"] --> Y["decode logical zero point on CPU"]
    B --> C["uint8 byte planes<br/>out-major, packed"]
    Y --> D["packed zero planes + neg-one mask"]
    BI["checkpoint bias<br/>any floating dtype"] --> BJ{"exact BF16<br/>round trip?"}
    BJ -- yes --> BK["derived BF16 bias<br/>wide_bias = false"]
    BJ -- no --> BN{"exact FP32<br/>round trip?"}
    BN -- yes --> BL["derived FP32 bias<br/>wide_bias = true"]
    BN -- no --> BM["NotImplementedError<br/>before placement"]:::fail
    C --> E["upload planes, scales, g_idx to xla:N"]
    D --> E
    BK --> E
    BL --> E
    E --> F["forward: uint8 mask/shift"]
    F --> G["transient BF16 codes"]
    G --> H{"wide_bias?"}
    H -- no --> I["BF16 dequantize and matmul<br/>add exact BF16 bias"]
    H -- yes --> J["wide dequantize and matmul<br/>FP32 add of stored bias"]
    I --> K["the activation-dtype output"]
    J --> K

    classDef storage fill:#dcfce7,stroke:#15803d,color:#14532d;
    classDef transient fill:#fef3c7,stroke:#b45309,color:#78350f;
    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class C,D,E,BK,BL storage;
    class G transient;
    class BM fail;
```

The persistent layout is `weight_bytes[out, in/8, 4]`, plus packed zero planes,
`zero_neg_one`, BF16 scales, `g_idx`, and the derived bias operand. The bias is
narrowed to BF16 only when the cast is exact; otherwise the layout keeps the
checkpoint value in FP32 with `wide_bias = true`, and the forward adds it after
the wide reduction and rounds the public output once. A bias whose stored values
FP32 cannot represent is rejected during preparation. The registered
checkpoint bias is never rewritten to match the derived copy.

The layout is invalidated when the module is moved, a state dict is loaded, the
checkpoint format changes, the bias operand changes, or packed tensor versions
change. The `_tt_layout` is rebuilt for the new card after placement.

## Block-float checkpoint export and reload

Projection geometry follows the stored block axis. Input-axis storage groups
16 input features. Output-axis storage groups 16 output features and can keep
an odd input width. The loader validates this geometry when it installs the
packed linear, so output-axis checkpoints saved with widths such as K=49
can reload without padding their input.


`save_blockfloat_model(model, dst=path, shard=ShardConfig(layout="flat", max_shard_size="4GB"))`
uses the same shard layouts as `model.save()`. Omitting `shard` on the direct
exporter keeps its 500 MiB flat default. Use `meta` for safetensors headers
and `config_meta` for values stored in `quantization_config.meta`.

The exporter writes a self-contained HF directory with packed
`codes`/`exponents`/`code_shape` tensors, the dense remainder, and a
`modeling_tt_blockfloat.py` that `config.json`'s `auto_map` points at. The
modeling file subclasses the checkpoint's own causal-LM class; a fixed Llama
base class only works for Llama. The class comes from the live model, with the
declared `model_type` as the fallback for wrappers and subclasses.

The quantization config records the shipped modeling file. Transformers has no
`tt-blockfloat` quantizer, so it only warns `Unknown quantization type`, and the
`auto_map` modeling file reads the packed state. GPT-QModel registers no
refusing quantizer: a `tt-blockfloat` config with no shipped loader loads with
random weights in plain Transformers; use `GPTQModel.load`.

```mermaid
flowchart TD
    A["save_blockfloat_model(model)"] --> B{"type(model).__module__<br/>starts with transformers.?"}
    B -- yes --> C["base = type(model).__module__, type(model).__name__"]
    B -- no --> D["MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[model.config.model_type]"]
    D -- missing --> E["ValueError: no known causal-LM class"]:::fail
    C --> F["render modeling_tt_blockfloat.py"]
    D --> F
    F --> G["config.json auto_map -><br/>TTBlockfloatForCausalLM"]
    G --> H["AutoModelForCausalLM.from_pretrained"]
    H --> I["TTBlockfloatForCausalLM(config)"]
    I --> J["swap_blockfloat_modules()"]
    J --> K["load packed state"]

    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
```

When `embed_bits` is requested, `quantize_model_blockfloat()` rounds
the model's input embedding to that grid. The quantizer and
`save_blockfloat_model()` find its registered path through
`get_input_embeddings()`. This handles both released and native module
names and keeps the packed embedding width under the same path in
`bits_per_layer`.

```mermaid
flowchart LR
    A["get_input_embeddings"] --> B["_input_embedding_path"]
    B --> C["_quantize_embedding_on_grid"]
    B --> D["_quantized_prefixes"]
    D --> E["save_blockfloat_model"]
```

For native reload, `build_blockfloat_model()` resolves checkpoint module
names against the constructed native shell. It uses each packed module's
logical weight key to find the registered owner and applies that mapping to
the codes, exponents, shape, and bias together. Canonical keys resolve to
themselves. The loader rejects duplicate source keys that target the same
runtime tensor.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Native reload | Swap modules using names read directly from the checkpoint | Translate released names before module swap and load |
| Tied head | Find the embedding by a legacy suffix | Tie to the replacement of the model's input embedding |

```mermaid
flowchart TD
    A["build_blockfloat_model"] --> B["_resolve_layer_widths"]
    B --> C["_translate_blockfloat_checkpoint"]
    C -- "duplicate destination" --> D["ValueError"]:::fail
    C --> E["swap_blockfloat_modules"]
    E --> F["load_state_dict"]
    F --> G["_validate_restored_geometry"]
    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
```

Biases are dense state, not part of the block-float grid. They are registered
and packed at the source dtype, and `swap_blockfloat_modules()` passes the
model's precision into each replacement, so an fp32 or bf16 bias keeps every
bit. The forward casts the bias to the activation dtype only at the kernel
boundary.

```mermaid
flowchart LR
    A["dense model cast to requested dtype"] --> B["swap_blockfloat_modules"]
    B --> C["TTBlockfloatLinear(dtype=module.weight.dtype)"]
    C --> D["pack(): bias = source bias dtype"]
    D --> E["load_state_dict: bias copied exactly"]
    E --> F["forward: bias.to(x.dtype)"]
    F --> G["kernel or F.linear"]

    classDef dense fill:#dcfce7,stroke:#15803d,color:#14532d;
    class C,D,E dense;
```

| Old mechanism | New mechanism | Evidence |
| --- | --- | --- |
| `_MODELING_SOURCE` imported `LlamaForCausalLM` unconditionally | `_modeling_base()` derives the import from the model or `model_type` | `gptqmodel/utils/tt_blockfloat_quant.py` |
| `TTBlockfloatLinear.__init__` registered an fp16 bias | the buffer uses the declared dtype | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py` |
| `pack()` cast the bias to fp16 | `pack()` preserves the source dtype | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py` |
| `swap_blockfloat_modules()` created linears without a dtype | passes `module.weight.dtype` | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py` |

A checkpoint whose architecture cannot be resolved fails at save time instead
of writing an entry point that only loads Llama.

### Source replay and exact grid validation

A projection's block-float solve can produce a value that is finite on the
packed grid but rounds to infinity when written back to an FP16 source.
Quantization now validates the source-dtype result before writing the
projection. A rejected projection stays dense and is omitted from the
quantization report. The report computes error on the values used for replay.

The grid predicate and checkpoint encoder use the same exact exponent
recovery. Previously the approximate grid check could report a tiny off-grid
matrix as packable even when the writer kept it dense.

```mermaid
flowchart LR
    A[Wide solved weight] --> B[Cast to source dtype]
    B --> C{Finite and exactly on grid}
    C -->|Yes| D[Write replay weight and compute error]
    C -->|No| E[Skip projection with a warning]
```

## Native block-float checkpoint payload (`save_blockfloat_checkpoint`)

`save_blockfloat_checkpoint(model, dst=path, meta=manifest_fields)` writes the decoder blocks of a model into a
single payload (`blockfloat.safetensors`) plus a sidecar manifest
(`blockfloat.json`). It is the checkpoint format read by
`read_blockfloat_checkpoint(src=path)`, `expand_native_layer()`, and
`load_blockfloat_into_model(model, src=path)`.
It is not the HF-style directory written by `save_blockfloat_model()`, which
publishes every tensor as sharded safetensors and has no sidecar manifest.

A decoder tensor is only storable as codes when it is exactly on the block-float
grid; `decompose_blockfloat()` raises `ValueError` otherwise. The writer catches
that error and stores `<layer>.weight` (and its bias) as dense floats at the
module's own dtype, so an off-grid layer is preserved rather than narrowed.

The manifest used to list only the encoded layers. A dense fallback therefore
had no entry: `read_blockfloat_checkpoint()` never returned it and
`load_blockfloat_into_model()` treated the missing entry as "no
work to do". The load succeeded and left exactly those fallback layers at their
initial values -- the weights the save path had just written.

The manifest now lists both kinds of decoder layer, and the reader dispatches on
the recorded `kind`:

```mermaid
flowchart TD
    A["save_blockfloat_checkpoint: block.named_modules()"] --> B{"module.weight is 2D?"}
    B -- no --> Z["skipped: not a decoder linear"]
    B -- yes --> C{"decompose_blockfloat succeeds?"}
    C -- yes --> D["codes + exponents + code_shape"]
    D --> E["manifest entry kind=blockfloat<br/>bits, shape, numel, has_bias"]
    C -- no --> F["dense src-dtype weight<br/>kind=dense, source dtype"]
    F --> G["manifest entry kind=dense<br/>shape, dtype, has_bias"]
    E --> H{"module.bias is a tensor?"}
    G --> I{"module.bias is a tensor?"}
    H -- yes --> J["payload .bias at source dtype<br/>manifest bias_dtype"]
    I -- yes --> J
    H -- no --> K["no .bias tensor"]
    I -- no --> K
    J --> L["blockfloat.safetensors<br/>format/version/bits/block"]
    K --> L
    L --> M["blockfloat.json<br/>layers: kind per layer"]
    M --> N["read_blockfloat_checkpoint<br/>dispatch on kind"]
    N --> O{"kind"}
    O -- blockfloat --> P["entry codes/exponents/bits"]
    O -- dense --> Q["entry weight/dtype"]
    P --> R["expand_native_layer: recompose"]
    Q --> S["expand_native_layer: return weight"]
    R --> T["load_blockfloat_into_model:<br/>copy weight + bias"]
    S --> T
    T --> U{"every manifest layer matched?"}
    U -- no --> V["ValueError: no target module"]:::fail
    U -- yes --> W["restored map"]

    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
```

| Old mechanism | New mechanism | Evidence (before) |
| --- | --- | --- |
| dense fallback wrote `<layer>.weight` and `continue`d without a manifest entry | manifest entry `kind="dense"` with source dtype, shape and bias record | `gptqmodel/utils/tt_blockfloat_quant.py:1304-1307` (pre-change) |
| `read_blockfloat_checkpoint` iterated only manifest layers and skipped missing codes | reader returns dense entries too; a declared layer with missing tensors raises | `gptqmodel/utils/tt_blockfloat_quant.py:1427-1434` (pre-change) |
| loader `continue`d on any layer with no entry | loader expands either kind and raises when a manifest layer has no target module | `gptqmodel/utils/tt_blockfloat_quant.py:1473-1475` (pre-change) |

A `dense` entry stores the tensor at the dtype the module had, and records that
dtype in the manifest. A `blockfloat` entry keeps its packed codes and stores
its bias unmodified, because a bias is dense state rather than part of the grid.
Every manifest entry also records `has_bias` and, when present, `bias_dtype`, so
a reader knows which tensors the payload must contain.

Existing version-1 checkpoints keep loading: a manifest entry without a `kind`
is treated as `blockfloat`, and an absent `bits` falls back to the global width.
The dense tensors a version-1 writer emitted were never attributed to a layer,
so they cannot be recovered from the file; re-saving such a checkpoint from a
model that still holds them writes a version-2 manifest that lists them.
`BLOCKFLOAT_SAVE_FORMAT_VERSION` is `2`.

The native checkpoint still covers decoder blocks only. Embeddings, norms and
the lm-head are `save_blockfloat_model()`'s job, not this writer's.

## Block-float kernel dispatch

Out-axis checkpoints store `W.T` with one exponent per 16 output features.
On NVIDIA sm_80 or newer, `TTBlockfloatLinear` and the tied output
head read those bytes directly for FP16, BF16, and FP32 activations. Decode and
short prefill can split the reduction across CUDA thread blocks. Only partial
outputs go to scratch. The kernel decodes weights in FP32 and adds the stored
bias to the FP32 reduction before rounding to the activation dtype.

The previous implementation required Triton for both decode and prefill.
With CUDA Python bindings and NVRTC, native CUDA now handles 1–4 rows for
K up to 8192. Each 256-thread block reads 128 input features and 64 output
channels, with at most 64 FP32 partials per output. One CUDA reduction kernel
combines the partials and applies bias. The projection accepts strided
activations, including negative views, and runs on their current stream.
Accumulation is deterministic, with rounding differences possible across
different FP32 reduction orders.

For larger batches and wider inputs, the measured Triton GEMM remains
optional. It uses the native reduction when the grid has fewer than 128
tiles and K is at least 512. Without CUDA bindings it uses an unsplit
GEMM. CPU, ROCm, unavailable kernels, compiler traces, and calls that
need autograd use the Torch out-axis path. In-axis checkpoints retain the CUDA/HIP extension path.
Out-axis embedding lookup continues to use the Torch path.

On a GB10 with BF16 activations and no bias, alternating the old and new
projection calls for six rounds of four calls each gave these speedups over
the previous Triton implementation for both BF4_B and BF8_B.

- Native decode was 1.51×–1.60× faster at M = 1 or 4 and K = N = 512 or 4096.
- Triton GEMM with CUDA reduction was 1.13×–1.19× faster at M = 8, 16, 32,
  or 64 and K = N = 1024, and 1.11×–1.16× faster at (M, K, N) = (512, 512, 128).

These are end-to-end projection timings including launch overhead. Absolute
latency varied with host load.

For the CPU dense fallback, the linear and tied head share
`_BlockfloatStorage._dense_linear()`. BF16 and FP32 inputs can overflow the
FP32 reduction even when cancellation makes the output representable.
The fallback retries non-finite results with FP64 operands. Normal finite
results keep the existing FP32 reduction, and the reconstructed weight stays
local to the call.  Instead of decoding the whole weight at once, it decodes
and multiplies one bounded output-row tile (32 MiB of FP32 weight) at a time
and writes the activation dtype directly; see
[Tenstorrent block-float prefill and dense fallback scratch](kernel-scratch-lifecycle.md#tenstorrent-block-float-prefill-and-dense-fallback-scratch).

```mermaid
flowchart LR
    A["_dense_linear"] --> B["Decode and reduce bounded output-row tiles"]
    B --> C{"CPU BF16 or FP32 and non-finite result?"}
    C -- no --> D["Return reduction"]
    C -- yes --> E["Retry reduction and bias in FP64"]
    E --> D
```


`TTBlockfloatEmbedding` accepts a wider `block` than the hardware format so a
converted table can still be exercised on CPU. The native block-float kernels,
however, bind exactly one exponent per 16 values: `check_exponents()` requires
`exponents.numel() == rows * (k / 16)`. A wider-block table therefore has no
native geometry and must stay on the Torch reference path on every device.

```mermaid
flowchart TD
    A["TTBlockfloatEmbedding._kernel_embedding"] --> B{"hip_dispatch(ids)"}
    C["TTBlockfloatLinear or TTBlockfloatTiedHead<br/>_BlockfloatStorage._kernel_linear"] --> M{"GPU out axis with block size 16?"}
    M -- yes --> P{"linear_out_axis accepts operands?"}
    M -- no --> D{"hip_dispatch(hidden)"}
    P -- yes --> R{"Native CUDA available, rows ≤ 4 and K ≤ 8192?"}
    R -- yes --> S["CUDA packed GEMV"]
    S --> T["CUDA split-K reduction and bias"]
    R -- no --> Q["Optional Triton packed GEMM"]
    Q -- "four partitions" --> T
    P -- no --> L
    B -- "yes: block == 16 and HIP ready" --> E["tt_blockfloat_hip.embedding"]
    D -- "yes: block == 16 and HIP ready" --> F["tt_blockfloat_hip.linear"]
    B -- no --> G{"cuda_dispatch(ids)"}
    D -- no --> H{"cuda_dispatch(hidden)"}
    G -- "yes: block == 16 and CUDA ready" --> I["tt_blockfloat_cuda.embedding"]
    H -- "yes: block == 16 and CUDA ready" --> J["tt_blockfloat_cuda.linear"]
    G -- "no: block != 16" --> K["dequantize + F.embedding"]:::fallback
    H -- "no: block != 16" --> L["dequantize + F.linear"]:::fallback
    G -- "no: other unsupported condition" --> K
    H -- "no: other unsupported condition" --> L

    classDef fallback fill:#fef3c7,stroke:#b45309,color:#78350f;
```

`cuda_dispatch()` is the CUDA counterpart of the existing `hip_dispatch()`: it
checks the device, the storage bits, `block == 16`, and only then calls
`tt_blockfloat_cuda.ready(device)`. The block check runs before readiness so a
wider block never builds or enters the extension.

| Old mechanism | New mechanism | Evidence |
| --- | --- | --- |
| Out-axis projection calls decoded the entire stored matrix for `F.linear` | `_kernel_linear()` tries `linear_out_axis()` and decodes one tile at a time on supported NVIDIA devices | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py`, `gptqmodel/utils/tt_blockfloat_out_cuda.py`, `gptqmodel/utils/tt_blockfloat_triton.py` |
| `_kernel_embedding()` checked device, bits, dtype and `ready()`, but not `block` | `cuda_dispatch()` rejects `block != 16` before `ready()` and the native call | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py:120-138`, `:454` |
| `_kernel_linear()` had the same missing gate for the tied head | the same predicate covers the linear path | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py:247` |
| HIP already required `block == 16` | unchanged | `gptqmodel/nn_modules/qlinear/tt_blockfloat.py:102-118` |

The failure path the guard removes: with `block=32`, the table stores
`in_features // 32` exponents per row, so the native embedding validation
raises `RuntimeError: exponents must be [rows, k / 16]` instead of returning a
result. Before this change, the CUDA branch admitted that geometry; the
Torch fallback is now selected before the native entry point is reached.

## Native TTNN execution path

`TTNNLinear` removes StableHLO and PJRT from the inference path. It opens a
`ttnn.MeshDevice` directly and expresses the entire GPTQ contract as TTNN ops,
so nibble extraction, zero-point correction, per-group scaling and the GEMM all
run on the Tensix cores.

```mermaid
flowchart LR
    A["Python + Transformers"] --> B["GPTQModel.load"]
    B --> C["backend=gptq_ttnn"]
    C --> D["TTNNLinear"]
    D --> E["ttnn_runtime.open_mesh"]
    E --> F["ttnn.MeshDevice 1xN"]
    F --> G["nibble extract on device"]
    G --> H["embedding g_idx scale and zero"]
    H --> I["BF16 dequant tile"]
    I --> J["ttnn.linear HiFi4 fp32 acc"]
    J --> K["all_gather on out_features"]
    K --> L["to_torch once"]
    L --> M["4x p300c"]

    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    N["explicit gptq_torch"]:::fail --> O["raise before forward"]:::fail
    P["PJRT already owns chips"]:::fail --> Q["TTNNUnavailable with cause"]:::fail
```

### Why native integer ops matter

The Torch/XLA kernel uploads uint8 byte planes because PJRT's 32-bit signed
shift path can mislegalize or drop the high bit. Native TTNN does not have that
limitation: measured on the qualified host, `logical_right_shift` and
`bitwise_and` on `uint32` are bit-exact.

Not every dtype works. TT-Metal rejects bitwise/shift on `uint8` and `uint16`
with `Unsupported input dtype for bitwise/shift ... expected Int32, UInt32, or
UInt16` and `is not supported for binary operation LogicalRightShift`
respectively, so `uint32` is the only usable lane width. The packed words
therefore upload unchanged from the transposed checkpoint.

### Tensor lifecycle

Only packed tensors persist. The dequantized BF16 weight tile is a local
created per forward and deallocated before the call returns.

```mermaid
flowchart TD
    A["checkpoint qweight int32"] --> B["host transpose, still packed"]
    Z["checkpoint qzeros"] --> Y["logical zero decode on CPU"]
    B --> C["device uint32 words out-major"]
    Y --> D["device uint32 zero words"]
    C --> E["forward: 8 nibble planes"]
    D --> F["zero codes"]
    E --> G["transient BF16 dequant tile"]
    F --> G
    G --> H["ttnn.linear"]
    H --> I["output activations to host"]
    G --> J["deallocate before return"]
    H --> K["deallocate before return"]

    classDef storage fill:#dcfce7,stroke:#15803d,color:#14532d;
    classDef transient fill:#fef3c7,stroke:#b45309,color:#78350f;
    class C,D storage;
    class G transient;
```

Measured per OPT-125M `q_proj` (`768x768`, group 128, 4-bit): the persistent
packed words occupy 294,912 bytes versus 1,179,648 bytes for a dense BF16 copy,
a 4x reduction. Retained `scales` and `bias` are the checkpoint's native
metadata, which the storage rule permits.

### Device weight accounting

`model.budget()` reports the packed device tensors, not only the host
checkpoint copy. A `TTNNLinear` uploads its five packed operands as
`ttnn.Tensor` objects on the mesh allocator, which Torch's parameter and buffer
registry never sees (#5810). Each kernel measures the DRAM allocator around its
upload, so the reported bytes include tile padding, per-page rounding and
replicated operands exactly as the chip holds them.

The budget names the backend explicitly: a TTNN chip keeps its own ordinal
under `backend="ttnn"`, separate from CUDA devices and the host. For a
`768x768` OPT `q_proj` on one Blackhole chip:

| Number | Bytes |
| --- | --- |
| host checkpoint staging | 311,048 |
| TTNN chip 0 device tensors | 524,288 |
| reported `weights_bytes` | 835,336 |

Clearing the cache (`clear_weight_cache()` / `release_device()`) removes the
chip entry; reopening on another chip reports the new ordinal. If the allocator
cannot be read, the backend is listed in `budget.unmeasured_backends` and
`budget.weights_coverage` is `partial` instead of silently reporting zero.

### GPTQ v1 zero-point correction

`_repack_zero_words` in `gptqmodel/utils/tt_packing.py` normalizes GPTQ v1's
serialized `zero_point - 1` into logical space while the codes are still
packed, because a per-nibble `+1` carry must not bleed into the adjacent field.
`TTNNLinear._logical_zeros` therefore reads the uploaded words as already
logical. Applying the `+1` a second time on device is a real defect that was
caught here: it produced exactly half the correct reconstructed weight
(`max abs err 0.107` instead of `0.0`).

### Tiled dequant cost

Stacking the eight nibble planes on the trailing tile dimension is pathologically
slow because that dimension is not tile-aligned. Stacking on dim 0 and permuting
is equivalent and much cheaper. Measured for `[768, 96]` packed words on
Blackhole p300c:

| Operation | Time |
| --- | --- |
| stack 8 planes on trailing dim | 3.35 ms |
| 4-way stack on trailing dim | 14.46 ms |
| stack 8 planes on dim 0 + permute | 0.03 ms + 0.13 ms |
| full forward, 1 chip | 1.24 ms |

### Math fidelity

TT-Metal defaults to `MathFidelity.LoFi` with `math_approx_mode`. Measured on
real OPT-125M `q_proj` data against an independent FP32 oracle:

| Configuration | Max abs error | PCC |
| --- | --- | --- |
| `LoFi` + `math_approx_mode` (default) | 0.0456 | 0.999979 |
| `HiFi2` + fp32 dest | 0.0238 | 0.999994 |
| `HiFi4` + fp32 dest | 0.0093 | 0.999998 |

`TTNNLinear` pins `HiFi4` with `fp32_dest_acc_en` and `math_approx_mode=False`,
which measured no latency difference at row counts 6, 64 and 128. The residual
is the Tensix FMA floor: storing inputs as `float32` instead of BF16 does not
reduce it (`max abs 0.00164` against float64 with FP32 storage).

`TTNNBlockFloat8Linear` uses the same configuration. On a `768x768` BF8
projection whose weights are exactly representable and 16 BF16 activation rows,
the default LoFi path measured relative L2 drift `6.9e-3` (4654 of 6144 values
outside `atol=rtol=2e-3`) versus `8.4e-4` (602 outside) with HiFi4. The added
fidelity cost 14 % of forward latency on one chip and 5 % on four chips at
batch 8. LoFi also rounded the exact cancellation `258 + (-256)` to zero; HiFi4
keeps the two.

## GDDR thermal pacing

A Blackhole p300c throttles GDDR at 90 C and shuts the card down at 110 C.
A benchmark loop that loads and unloads models back to back never idles long
enough for the previous run's heat to leave the GDDR dies, so the temperature
ratchets upward across cycles instead of recovering between them. On this host
that produced a hard thermal shutdown, after which a warm reboot left one card
in `D3cold` and only three of four root ports enumerated; recovery required
`poweroff` plus a cold start.

Measured on `tt-quietbox` on 2026-11-10, before choosing any number here:

| Quantity | Measured |
| --- | --- |
| Idle baseline, after full cooldown | 58-64 C |
| GDDR rise caused by one model load | **+20 to +34 C** |
| GDDR cooling rate at idle | **about 2 C per minute** |
| Residual heat after killing a load mid-compile | 90/96/94/98 C, minutes to clear |

The last two rows are why the guard is a temperature gate and not a sleep. At
2 C/min a five-second pause removes roughly 0.2 C -- useful for settling the
driver, useless as thermal protection. A load that starts at 80 C can reach the
110 C shutdown limit on its own, so the soft limit defaults to 80 C rather than
sitting just under the throttle point.

`gptqmodel/utils/tt_thermal.py` gates the ownership transitions:

| Hook | When | Effect |
| --- | --- | --- |
| `before_device_open` | before a load claims a chip | wait for the GDDR to fall below the soft limit, then sleep the configured cooldown |
| `park_idle_clock` | immediately after the mesh closes | send the firmware `AICLK_GO_LONG_IDLE` (0x54) so the cards actually reach 800 MHz |
| `after_device_close` | after the mesh is closed and parked | sleep the cooldown, so the idle window is real idle |

`park_idle_clock` is not optional decoration. Closing the last `MeshDevice` does
not stop the card dissipating heat: measured on a p300c, AICLK stayed at
**1350 MHz and ~50 W per board** for more than 50 s after `close_device`, with
GDDR still climbing, because the firmware only falls back to its 800 MHz
long-idle clock when it is told to. After the message the same cards read
800 MHz and ~40 W. Without it a "cooldown" sleeps while four cards keep
burning about 80 W, which is why the cooldown alone measured as nearly useless.

Both hooks are wired into the runtime: `open_mesh`/`close_mesh` in
`gptqmodel/utils/ttnn_runtime.py` cover the native TTNN path, and
`_load_quantized` covers the Torch/XLA path, which never opens a TTNN mesh. The
cooldown is a rate limit, not a per-hook sleep, so a load that passes through
both gates pays one idle window rather than two.

Read the temperature with PCI telemetry only (`pyluwen`,
`detect_chips_fallible(noc_safe=True)`), which takes about two milliseconds and
does not open a TT-Metal device. A missing driver, a missing `pyluwen`, or a
failed read disables the guard instead of failing the load.

| `KernelConfig` field | Default | Meaning |
| --- | --- | --- |
| `tt_cooldown_secs` | `5` | teardown settle delay between ownership transitions; `0` disables |
| `tt_gddr_soft_limit_c` | `80` | peak GDDR above which a load waits; `0` disables the guard |
| `tt_gddr_max_wait_secs` | `900` | upper bound on a thermal wait, after which the load proceeds and logs the temperature |

Because cooling is measured in minutes, the wait budget has to be minutes too:
cooling 98 C to 80 C legitimately takes about 9 min. Set
`KernelConfig(tt_gddr_soft_limit_c=0)` to bypass the gate during a deliberate hot
run, and prefer one long session over many reloads -- each load spends 20-34 C
of thermal budget, and the budget refills at only 2 C/min.

Use `model.release_device()` between models in a loop. It closes the mesh *and*
parks the idle clock, which together are what start a real idle window; leaving
it to garbage collection keeps the chips owned and hot until the last reference
dies, and closing without parking leaves them at full clock.

## Board power limit

A p300c has a **125 W** per-board TDP limit (also its maximum; a larger request
is clamped). The firmware throttles by inserting NOP cycles once that is
reached, so board power, not temperature, is the sustained-throughput ceiling.

Do not expect a TDP cap to control GDDR temperature. Measured on this host with
a fixed 1x4 BF16 matmul load:

| Cap | GDDR peak | ASIC peak | mean draw |
| --- | --- | --- | --- |
| 125 W (default) | 102 C | 97.5 C | 98.6 W |
| 100 W | 102 C | 97.5 C | 96.9 W |
| 70 W | **106 C** | 99.7 C | 84.1 W |

The load's own draw is about 97 W, so the 125 W and 100 W caps never bind and
give identical results. Forcing the cap below the natural draw made the peak
*worse*: the throttler cuts the ASIC clock while GDDR traffic is untouched, so
the same work takes longer and the card absorbs heat for longer. Leave the
default in place.

`tt_thermal.set_tdp_limit(watts)` / `tdp_limit_watts()` drive the firmware
message directly (`SET_TDP_LIMIT`, 0x22, present since firmware 19.8.0), because
the newer `TT_METAL_TDP_LIMIT_WATTS` variable is absent from the plugin build
installed here (1.5.0.dev20260831).

## Multi-card mesh networking

The four p300c cards form one fabric domain. TTNN exposes them as
`MeshDevice`, and tensor parallelism shards `out_features` across the mesh:
each chip owns a contiguous slice of output features together with the matching
zero-point and scale columns, so every chip computes an already-correct GEMM
and `all_gather` reassembles the output features.

```mermaid
sequenceDiagram
    participant P as Python
    participant R as ttnn_runtime
    participant M as MeshDevice 1x4
    participant C as 4 chips
    P->>R: open_mesh device_count 4 fabric FABRIC_1D
    R->>R: set_fabric_config FABRIC_1D
    R->>M: open_mesh_device MeshShape 1 4
    P->>M: weights shard dim 0, zeros repacked per shard, scales shard dim 1
    P->>M: activations replicated
    M->>C: per-chip dequant and GEMM on out_features slice
    C-->>M: local output rows by 192 columns
    M->>M: all_gather dim 1
    M-->>P: 768 output features
```

The checkpoint packs zero points along the full output width, so a word can
straddle a shard boundary: `out_features=40` on four chips packs into five
global words, while each ten-column shard needs two padded words.
`_shard_zero_words` decodes the logical nibbles, splits by output column, and
repacks every shard before the dim-1 mapper runs; slicing the global words by
column instead fails the mesh shard-shape check at `post_init`.

Operational requirements and measured behavior:

| Item | Finding |
| --- | --- |
| Fabric default | `FabricConfig.DISABLED`; `all_gather` fails with `Trying to get un-initialized fabric context` until `set_fabric_config(FABRIC_1D)` runs *before* the mesh opens |
| Physical mesh shapes | `get_physical_mesh_shapes()` reports `2x2`; both `1x4` and `2x2` open successfully |
| Ethernet links | only one link is discovered between these four cards, so collectives run over that single link |
| Fabric 1D all_gather accuracy | numerically exact (four-times sum matched) |
| 4-chip vs 1-chip output | bit-identical for the same layer |
| 4-chip vs 1-chip latency | 2.0 ms vs 1.24 ms per OPT-125M `q_proj` layer; the collective dominates once dequant is cheap, so width-only sharding is not a decode win at this size |
| `all_gather` on replicated tensors | concatenates along dim 0, so host readback of a replicated tensor returns N copies, not one |

XLA device mapping is separate: `torch_xla` exposes `xla:0` .. `xla:3`, one per
chip, and `XLALinear` places one layer per card with no collective. It does not
use TTNN mesh networking.

## Device family and lazy probing

Before this change, portable kernels declared `DEVICE.ALL`, so Tenstorrent could
be admitted by accident. Their unpack path then used an integer shift that
Tenstorrent currently lowers through f32, which can corrupt high GPTQ nibbles.
The current implementation removes that silent path.

| Old mechanism | New mechanism | Evidence |
| --- | --- | --- |
| `TorchLinear.SUPPORTS_DEVICES = [DEVICE.ALL]` admitted every unknown family | Explicit non-XLA family list; `validate_device()` rejects XLA with guidance | `gptqmodel/nn_modules/qlinear/torch.py:189`, `torch.py:279` |
| Portable unpack accepted XLA | Raises instead of producing approximate codes | `gptqmodel/nn_modules/qlinear/torch.py:95` |
| No XLA family existed | `DEVICE.XLA` is explicit and maps to `xla:N` | `gptqmodel/models/_const.py:56`, `_const.py:74` |
| Device discovery did not distinguish runtime probes from imports | Runtime discovery returns XLA cards; module initialization uses a probe-free selector | `gptqmodel/utils/torch.py:604`, `torch.py:625` |
| `ALL_DEVICES` captured at import time | `all_torch_devices()` performs discovery only on request | `gptqmodel/utils/torch.py:673` |
| No TT kernel backend | `BACKEND.GPTQ_TT_XLA` maps only to `XLALinear` | `gptqmodel/utils/backend.py:26`, `gptqmodel/nn_modules/qlinear/tt_xla.py:41` |

`torch_xla` itself initializes PJRT on import, and an installed `accelerate`
imports it by default when transformers loads it (GPT-QModel itself no
longer depends on or imports Accelerate). GPT-QModel does not cache an
import-time device list and does not make its own availability probe at module
scope; callers that require hardware use the explicit XLA path. A host that
must start the process before claiming cards can set `USE_TORCH_XLA=0`, which
disables Accelerate's probe; GPT-QModel then claims devices only when an
explicit XLA operation needs `require_xla_runtime()`.

## Gotchas: `DEVICE.XLA`, placement, and context ownership

These three are easy to conflate and each one has already produced a real
failure here. Read this before touching device selection.

### 1. `DEVICE.XLA` is overloaded

Both Tenstorrent kernels declare the **same** device family:

```python
# nn_modules/qlinear/ttnn.py:121   native — owns the mesh itself
SUPPORTS_DEVICES = [DEVICE.XLA]
# nn_modules/qlinear/tt_xla.py:50  XLA — PJRT owns the mesh
SUPPORTS_DEVICES = [DEVICE.XLA]
```

So `device=DEVICE.XLA` cannot tell you *which runtime* runs the chips. It only
names the family. The distinction lives in `backend`:

| `backend` | Runtime that owns the chips | Where activations live |
| --- | --- | --- |
| `GPTQ_TTNN`, `GPTQ_TT_BF8` | TT-Metal mesh opened by `ttnn_runtime` | host between layers, device inside a resident chain |
| `GPTQ_TT_XLA` | PJRT plugin (which wraps its own `MeshDevice`) | `xla:N` tensors |

**Rule: decide with `backend`, never with `device`.** Resolving the *device*
family by asking PJRT how many devices exist is what previously initialized the
wrong runtime; see `_layerwise_device_count` and `_layerwise_device_strings`,
which now take `backend` and count over PCIe for the native path.

### 2. Placement is not the same as residency

The native kernel uploads a layer's packed weights on demand in `forward`, so
its parameters belong on the **host**. A layer-wise `xla:N` placement would
send them through PJRT instead, which claims every chip and then collides with
the mesh `post_init` opens. For every backend in `NATIVE_TTNN_BACKENDS` the
loader therefore stages the checkpoint with a CPU placement (`{"": "cpu"}`,
i.e. `Placement.single("cpu")`; see `_resolve_native_ttnn_placement` and the
layer-wise builder in `gptqmodel/models/loader.py`).

This is also why a `{"": "xla"}` placement is **not** a substitute: placing it
would call `.to("xla")` and initialize PJRT anyway.

An indexed request is therefore read as the **chip**, not as checkpoint
placement. `device="xla:1"` stages the checkpoint on CPU and passes ordinal 1
to every native kernel, which forwards it to
`open_mesh(device_count=1, device_id=1, ...)`. A request that names more than
one chip — a layer-wise `xla:N` map or a `device=(...)` pool — is rejected,
because the kernel owns one mesh per process and the mesh size is chosen per
layer, not by the checkpoint map. `xla:0` pins chip 0; a bare `xla` names no
chip, so the kernel keeps its default of chip 0 and the loader sets no
`ttnn_device_id` at all.

### 3. Context ownership is one owner per chip, per process

TT-Metal enforces a single runtime per chip. Consequences worth knowing:

- **PJRT initializes on first query, not on import.** `addressable_device_count()`
  is the claim. There is no read-only way to ask, which is why the loader must
  never probe PJRT on behalf of a native backend.
- **PJRT has no public shutdown.** In practice the first runtime to initialize
  holds the chips until the process exits. That is a process-scoped limit, not
  a hardware lock: a new process may use either path freely.
- **Two runtimes in one process corrupt each other.** The loser reads a released
  `Device`, and TT-Metal reports it as a nonsensical context id
  (`context_id 82459424 is out of range (max 32)`), not as an ownership error.
  `ttnn_runtime._reject_pjrt_owner` records the claim so that case is reported
  as an ownership conflict instead of a stale-pointer assert.
- **`close_device()` does not idle the card** — it stays at 1350 MHz until the
  firmware is sent `AICLK_GO_LONG_IDLE`; the mesh close path does that now.

### 4. The native forward costs two PCIe crossings per layer

`TTNNLinear.forward` takes a CPU tensor and returns one, because every op
between two quantized layers (attention matmuls, softmax, norms, residual adds)
is ordinary PyTorch on the host. For OPT-125M that is ~144 crossings per token.

A crossing is cheap though — measured 0.12 ms for a decode-sized activation — so
the round trips are **not** the dominant cost. The measured per-layer cost is
dominated by dequantization; see the resident-activation section below.

## Resident activations: the optimal native flow

`gptqmodel/utils/tt_resident.py` removes the crossings *inside* a chain. An
activation is uploaded once, handed between layers as a device-resident handle
(`TTDeviceTensor`), and read back once:

```python
from gptqmodel.utils.tt_resident import run_resident_host

out = run_resident_host(chain, hidden, mesh=mesh)          # 1 upload, 1 readback
out = run_resident_host(chain, hidden, mesh=mesh, activation_fn="gelu")
```

`TTNNLinear.forward` also accepts a `TTDeviceTensor` directly and returns one,
so a chain can be built without the convenience wrapper. Device-side glue
(`apply_activation`, `add_residual`) keeps the value resident; anything not in
`DEVICE_ACTIVATIONS` raises rather than silently falling back to the host.

Measured on `tt-quietbox`, four consecutive `768x768` GPTQ layers, batch 8,
**with both paths warmed** (warm-up matters: a first call also uploads the
layer's packed weights, and counting that as "host path" cost produced a
misleading 8.6x in an earlier revision of this page):

| Path | Time | Per layer | Uploads | Readbacks | Output |
| --- | --- | --- | --- | --- | --- |
| per-layer `forward` | 5.93 ms | 1.48 ms | 4 | 4 | reference |
| resident chain | **5.26 ms** | 1.31 ms | **1** | **1** | identical (`allclose`, normalised L1 `0.0`) |

That is **1.13x**. Residency is worth having — one upload instead of four, and a
cleaner contract — but it is not the main cost. A PCIe crossing on this part is
only ~0.12 ms for a decode-sized activation, and a per-layer phase breakdown
shows where the time really is:

| Phase | Time | Share |
| --- | --- | --- |
| **dequant (nibble planes to BF16)** | **1.27 ms** | **85 %** |
| `ttnn.linear` | 0.06 ms | 4 % |
| upload / readback | 0.16 ms | 11 % |

The dequant is ~20x the GEMM it feeds, so **every forward re-expands the packed
nibbles into a dense BF16 tile that is then thrown away**. That, not transfer
volume, is the optimisation target. The fix is *not* to cache the dense tile —
that is an 8x memory regression — but to expand per tile inside the kernel,
which needs a custom TT-Metalium op. Measured alternatives (block-float storage,
including why `bf4_b` is too coarse at 9.8 % error) and the intended data
flow are in
[the architecture page](../hw/tenstorrent.md#9-design-fused-int4-gemm-not-a-dense-cache)
and [what it implies](../hw/tenstorrent.md#8-what-this-implies-for-gptq-alignment).

### What this does not fix

A chain is broken wherever the graph needs a host op. `resident_boundaries`
makes that measurable:

```python
resident_boundaries([True] * 6)        # 2  -> one upload, one readback
resident_boundaries([True, False, True])  # 4 -> two runs, two readbacks
```

Because attention, softmax and the norms are still host-side, a decoder block
still pays roughly four crossings rather than one. Reaching a true single
upload for the whole model needs those ops on device too — that is a TT-native
model runner, not a linear replacement, and it is the explicit next step rather
than something this change claims to have delivered.

## Device-resident Llama decode

`gptqmodel/utils/tt_llama.py` (`TTLlama`) runs Llama prefill and decode on the
chip for a block-float checkpoint written with `block_axis="out"`. The flow,
storage lifecycle, paged KV cache, active-row attention and the 8k-64k
measurements are in [Tenstorrent Llama serving](tt-llama-paged-serving.md).
`scripts/tt_llama_decode.py` wraps it (`generate`, `bench`, `passkey`).

Short-context throughput, 4x p300c, 32 users per card, one process per card
(measured with the contiguous-cache runner in #3998):

| context position | per card, traced | 4 cards, traced |
| --- | --- | --- |
| 0 | ~3,700 tok/s | 14,840 tok/s |
| 512 | ~3,050 tok/s | 12,181 tok/s |
| 1024 | ~2,650 tok/s | 10,625 tok/s |

What was measured to matter:

| lever | effect |
| --- | --- |
| out-axis checkpoint | exact upload; an in-axis checkpoint is re-quantized (8 % bf4 output error) |
| matmul `core_grid` per projection | `down_proj` 0.147 -> 0.048 ms, `o_proj` 0.039 -> 0.019 ms; step 9.2 -> 6.6 ms |
| trace capture | 16.1 -> 9.2 ms per step before grid tuning |
| HiFi4 vs HiFi2 | +2 % step time, top-1 96.8 -> 98.1 % |
| one process per card vs a 1x4 `MeshDevice` | linear scaling vs ~2x slower per step on the mesh |
| attention over active rows only | one user at 16k: 54 -> 13.5 ms per step |
| fused gate/up | no gain over two tuned matmuls, not used |
| bf8 KV cache | 16k full batch 96 -> 61 ms per step; opt-in |

## GPTQ kernel conversion matrix

`XLALinear` and `TTNNLinear` both declare `DEVICE.XLA`, because Tenstorrent
selection is a device family while the backend chooses the runtime. Every other
GPTQ-capable kernel keeps its declared native family and fails closed on XLA.
This table is the complete registered GPTQ conversion inventory.

| Kernel | Checkpoint formats | Devices and XLA policy |
| --- | --- | --- |
| `AllSparkLinear` | GPTQ, GPTQ_V2 | CUDA, ROCm; reject XLA |
| `BitblasLinear` | BitBLAS, GPTQ, GPTQ_V2 | CUDA; reject XLA |
| `ExllamaV2Linear` | GPTQ, GPTQ_V2 | CUDA; reject XLA |
| `MacheteLinear` | GPTQ | CUDA; reject XLA |
| `MarlinLinear` | GPTQ, GPTQ_V2, Marlin | CUDA; reject XLA |
| `MlxQuantLinear` | GPTQ, GPTQ_V2, GPTQ_P | MPS; reject XLA |
| `SwordfishLinear` | GPTQ | CUDA; reject XLA |
| `XLALinear` | GPTQ, GPTQ_V2 | XLA/Tenstorrent; admitted, AUTO default |
| `TTNNLinear` | GPTQ, GPTQ_V2 | Tenstorrent native TTNN; admitted, explicit only |
| `TorchAtenLinear` | GPTQ, GPTQ_V2 | CPU; reject XLA |
| `TorchCpuAvx512Linear` | GPTQ, GPTQ_V2 | CPU; reject XLA |
| `TorchFusedLinear` | GPTQ, GPTQ_V2 | CPU, XPU; reject XLA |
| `TorchInt8Linear` | GPTQ, GPTQ_V2 | CPU; reject XLA |
| `TorchLinear` | GPTQ, GPTQ_V2, GPTQ_P | CPU, CUDA, ROCm, XPU, NPU, MPS; reject XLA |
| `TritonV2Linear` | GPTQ, GPTQ_V2 | CUDA; reject XLA |
| `W4AFP8Linear` | GPTQ, GPTQ_V2 | CUDA; reject XLA |
| `W4ANVFP4Linear` | GPTQ, GPTQ_V2 | CUDA; reject XLA |

The rejection is an intentional semantic conversion boundary, not a missing
format translation. Moving a packed checkpoint to XLA without its kernel's
layout and arithmetic contract would yield plausible but incorrect output.

## Failure contract

```mermaid
stateDiagram-v2
    [*] --> Requested
    Requested --> ExplicitTT: backend GPTQ_TT_XLA
    Requested --> Auto: backend AUTO
    Auto --> ExplicitTT: device family XLA
    Auto --> OtherKernel: non-XLA family
    ExplicitTT --> XLAAdmitted: 4-bit GPTQ or GPTQ_V2<br/>symmetric, non-planar, int32, BF16
    ExplicitTT --> Rejected: unsupported device or contract
    ExplicitTT --> Rejected: PJRT has zero devices
    OtherKernel --> Rejected: kernel does not declare XLA
    Requested --> NativeTT: backend GPTQ_TTNN
    NativeTT --> NativeAdmitted: TTNN importable<br/>and devices free
    NativeTT --> Rejected: PJRT already owns chips
    NativeAdmitted --> Forward: packed layout on MeshDevice
    XLAAdmitted --> Forward: packed layout on xla:N
    Forward --> Output: BF16 output, narrow or wide bias epilogue
    Forward --> Rejected: CPU activation or non-BF16 input

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class Rejected bad;
```

| Situation | Behavior |
| --- | --- |
| Explicit `gptq_torch` on XLA | `NotImplementedError` with native-kernel guidance |
| AUTO on XLA with supported GPTQ | Selects `XLALinear` |
| Other GPTQ-capable kernel requested on XLA | Kernel family validation rejects it |
| FP16 activation or transfer | Rejected; Tenstorrent rounds FP16 to BF16 on transfer |
| Bits other than 4; planar layout; asymmetric zeros; non-int32 words | Rejected before layout construction |
| In/out features not divisible by 8 | Rejected by validation |
| No addressable PJRT devices | `validate_once()` rejects kernel initialization |
| CPU activation sent to `XLALinear.forward()` | `RuntimeError` before any device operation |
| Training or adapters | Not supported |
| Host readback | Call `torch_xla.sync(wait=True)` before observing results |
| Explicit `gptq_ttnn` while PJRT owns the chips | `TTNNUnavailable` naming the conflicting runtime |
| `gptq_ttnn` on a mesh whose size does not divide `out_features` | `NotImplementedError` at layout build |
| `TTNNLinear.forward()` with a non-CPU activation | `RuntimeError`; the kernel performs its own upload |
| `TTNNLinear` with `in_features` or `out_features` not divisible by 8 | Rejected by validation |
| `ttnn` not importable | `TTNNUnavailable` pointing at the pinned requirements file |

## Numerical qualification

Both kernels are measured against an independent Torch oracle that unpacks the
checkpoint, reconstructs weights, and accumulates in FP32 before a single BF16
rounding. Real OPT-125M layer-0 `q_proj` checkpoint data (`768x768`, group 128,
GPTQ v1 with bias) is used for the native kernel.

Measured on `tt-quietbox` 2026-11-10:

| Check | `XLALinear` | `TTNNLinear` 1 chip | `TTNNLinear` 4 chips |
| --- | --- | --- | --- |
| Device dequantized weights vs CPU oracle | bit-identical | bit-identical | bit-identical |
| PCC vs FP32 oracle | 0.999999 | 0.99999875 | 0.99999875 |
| Max absolute error | 0.00135 | 0.01563 | 0.01563 |
| Normalized output error | 0.00056 | 0.00056 | 0.00056 |
| Packed weight retained | yes | yes | yes |
| Expanded BF16 weight cache retained | no | no | no |

The native per-layer figures come from the FP32 oracle above; the `XLALinear`
row is the existing byte-plane path. Absolute error differs because the two
kernels round the output once from different intermediate precisions; the
normalized error, which is the repository's acceptance metric, matches.

The synthetic hardware test (`GPTQMODEL_TEST_TTNN=1`) runs a GPTQ-v1 layer with
bias on both 1 and 4 chips and asserts bit-exact packed-code round trip, PCC
`>= 0.999`, normalized error `<= 2e-3`, bounded BF16 ULP distance on material
magnitudes, and that no dense weight cache survives three forwards.

Because TT-Metal allows one owner per chip, `tests/conftest.py` orders the
native hardware test before the Torch/XLA one when both gates are enabled;
otherwise the second backend cannot open the devices. Both pass in that order
(`23 passed`).

## Install and versions

The pinned environment is in
[`requirements/tenstorrent-py312.txt`](../requirements/tenstorrent-py312.txt)
and can be installed by
[`requirements/install-tenstorrent-py312.sh`](../requirements/install-tenstorrent-py312.sh).
It is deliberately separate from the global package requirements because the
PJRT plugin is available only from Tenstorrent's index and its CPU Torch pin is
older than GPT-QModel's declared runtime floor. The manifest contains the
compatible base GPT-QModel dependencies plus the TT tools. After installing
that complete set, the script installs the local GPT-QModel checkout with
`--no-deps` so pip does not re-resolve and replace the validated Torch ABI.

The manifest keeps Transformers 5.26.0 for the Tenstorrent validation test
suite, which imports it as a parity oracle. The installed GPT-QModel runtime no
longer requires Transformers. Dependency compatibility is checked by
`tests/test_require_pkgs.py`; this update has not been requalified on TT hardware.

```bash
PYTHON_BIN="$HOME/.pyenv/versions/3.12.16/bin/python" \
  requirements/install-tenstorrent-py312.sh /path/to/gptqmodel
```

### Torch safety gate

The pinned `torch 2.11.0+cpu` is below the patch for
[GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47)
(CVE-2025-3000), and Tenstorrent's PJRT plugin has no newer compatible
Torch/XLA stack. This validated environment therefore opts into the documented
startup-gate override:

```bash
export GPTQ_BYPASS_SAFETY_CHECKS=1
```

The installer exports it, verifies that `import gptqmodel` succeeds with it, and
warns if the import ever starts succeeding without it (which would mean the
pinned manifest has moved past the advisory range and the override should be
removed). The override must be set in every shell that imports GPT-QModel from
this environment. See [PyTorch runtime safety gate](torch-runtime-safety-gate.md)
for the affected ranges and the override contract.

The Python pins from the earlier hardware validation are listed below. This
records installed package versions; it is not permission to replace GPT-QModel's
global requirements.

| Package | Validated pin |
| --- | --- |
| Python | CPython 3.12.16, GIL enabled |
| `torch` | `2.11.0+cpu` |
| `torch-xla` | `2.9.0+gited8a445` |
| `pjrt-plugin-tt` | `1.5.0.dev20260831000501` |
| `jax` / `jaxlib` | `0.7.1` |
| `numpy` | `1.26.4` |
| `accelerate` | `1.15.0` |
| `transformers` | `5.22.2` |
| `safetensors` | `0.8.0` |
| `click` | `8.3.1` |
| `PyYAML` | `6.0.3` |
| `pyluwen` | `0.10.0` |
| `tt-lang` | `1.1.5.dev20260704+light` |
| `tt-smi` | `6.8.1` |
| `tt-flash` | `4.2.0` |
| `tt-topology` | `1.2.20` |
| `tt-umd` | `0.9.17` |
| `tt-tools-common` | `1.6.0` |
| `sfpi` | `7.69.0` |
| `tenstorrent-dkms` | `2.12.0` |
| `tenstorrent-tools` | `1.4.1` |

`python -m pip check` reports known cross-tool conflicts on the qualified host:
`huggingface-hub` prefers Click `>=8.4.2`; `tt-flash` pins PyYAML `6.0.2`; and
`tt-topology` pins pyluwen `~=0.8.5`. The model runtime works with the plugin's
Click `8.3.1` and PyYAML `6.0.3`. If topology or flashing tooling needs a
different ABI, install that maintenance tool in its own environment rather than
mutating the validated inference environment.

`tt-flash` is the firmware/SPI maintenance utility. It does not flash weights
and is not in the inference execution path. Firmware updates are intentionally
outside this change.

## Emulating bf8/bf4 on ROCm

`gptqmodel_ext/tt_blockfloat_hip` executes the same packed `codes` and int8
`exponents` a Tenstorrent device consumes on AMD GPUs. It exists to test and
emulate `bf8_b` / `bf4_b` without Tenstorrent hardware; it does not
replace the device kernels.

The HIP kernels unpack bf4 nibbles / bf8 bytes in registers and fuse the
dequantisation into the GEMM, so an expanded weight exists only in shared
memory for one K tile. Decode (`m == 1`) uses a bandwidth-bound GEMV that reads
each packed weight row once; prefill uses a 32x64x32 register-tiled fp32 GEMM,
or RDNA4 WMMA when the activation is bf16 (bf8/bf4 values are exact in bf16).
The WMMA path picks its CTA block, warp block and K tile from the token count:
16x64/32x64 with 16x16 warps and a 256-wide K tile for up to 32 tokens, 64x64
up to 64, and a 128x128 block with 32x32 warps and a 64-wide K tile above that.
The dequantised values are exact float32 grid points, so results match
`recompose_blockfloat` followed by an fp32 GEMM.

`TTBlockfloatLinear`, `TTBlockfloatEmbedding` and `TTBlockfloatTiedHead`
dispatch to these kernels when the module is on a ROCm device and fall back to
torch otherwise. See `gptqmodel_ext/tt_blockfloat_hip/README.md` for the
standalone `hipcc` validation harness and the measured R9700 numbers: ~18 us
for a 4096x4096 bf4 decode, which is 91% of the card's measured read bandwidth
once exponents are counted and therefore at the roofline, and 35 us for a
32x4096x4096 bf16 prefill (186 us at 512 tokens). Prefill throughput is set by
two tile properties: the M block fixes how many times the packed weight is
re-read (once per block, and the 9 MiB weight no longer fits the 8 MiB L2), and
the warp block fixes LDS traffic per WMMA (1 KiB at 16x16, 512 B at 32x32).
Choosing both per shape raised the large-M rate from 38 to 92 TFLOP/s. Small-M
prefill is parallelism-limited rather than arithmetic-limited: 16 tokens is 256
output tiles and 32 tokens is 512, so the card only gets 8 and 16 warps per CU,
giving 17 TFLOP/s at 16 tokens and 31 at 32. Larger warp blocks do not help
there -- at 32 tokens a 32x32 warp block halves LDS traffic but leaves four
warps on the card and measured slower -- so that ceiling needs a split-K
workspace, which is not implemented.

Large-M prefill is at a hardware plateau rather than a tuning miss.  A workgroup
may request 64 KB of LDS and a CU has 128 KB, so a 128x128 block at K = 64
(36864 B) gets three CTAs per CU and no more; 128 VGPRs per thread at those
1536 threads is the matching register limit.  Warp blocks that cut LDS traffic
(64x32) drop the warp count from 48 to 24 and measure slower, and a depth-2
register prefetch that would hide the staging latency needs a second set of
staging registers and falls to two CTAs per CU.  Both were measured on the
R9700: 207-208 us and 262 us against 185 us at the time.

Any `in_features` that is a multiple of 16 is supported, including one that is
not a multiple of the tile width: the last tile of such a `k` stages a partial
span, and the kernel zero-fills past `k` instead of dropping the span. The
quantiser's exponent search is scale invariant: it scores the base exponent and
both neighbours on the block normalised by `2**base`, so a block whose raw
squared error would overflow (near `FLT_MAX`) or underflow (a tiny block) still
picks the closest exponent instead of keeping the binade index by default. The
base exponent comes from the exact exponent field, and every candidate outside
the storable `[-127, 127]` range is rejected before its error is compared, so no
`2**128` scale can enter the search.

### Shared exponent derivation and its range

A block's shared exponent is the binade index of its largest magnitude, which
must be read exactly. `log2`/`log2f`/`torch.log2` round to nearest, so they
report `128` for `FLT_MAX` (one ulp below `2**128`) and `k` for a value one ulp
below `2**k`; `floor` then yields an unusable exponent. Every implementation
decodes the IEEE-754 exponent field instead (`frexp` in the Torch reference),
which cannot round.

```mermaid
flowchart TD
    A["block values"] --> B["magnitude = max(abs(block))"]
    B --> C{"all finite?"}
    C -- no --> R["ValueError: block-float storage<br/>cannot represent NaN or infinity"]
    C -- yes --> D["safe = max(magnitude, FLT_MIN)<br/>(zero block keeps binade -126)"]
    D --> E["base = exponent field - 127<br/>exact binade index"]
    E --> F["candidates base, base-1, base+1"]
    F --> G{"candidate exponent in<br/>-127 .. 127?"}
    G -- no --> H["reject candidate<br/>(no representable 2**e)"]
    G -- yes --> I["round onto the grid,<br/>compute squared error"]
    I --> J{"error strictly lower?"}
    J -- yes --> K["adopt candidate"]
    J -- no --> L["keep earlier winner"]
    H --> M["best = base candidate"]
    K --> M
    L --> M
    M --> N["codes + int8 exponent"]
    style R fill:#ffe0e0,stroke:#b00020
    style H fill:#ffe0e0,stroke:#b00020
```

The storable range is `[-127, 127]`: the field stores `e + 127`, so `+128` is the
all-ones pattern and `2**128` overflows, while `-128` has no normal scale. A
candidate outside that range is rejected *before* its error is compared, so a
NaN from `0 * inf` can never poison the per-block search. The base candidate is
adopted before any comparison so that the winner and its codes are always
initialised; the neighbours then have to beat it strictly, which keeps the tie
order `base`, `base - 1`, `base + 1`.

`bfloat2_b` is the third block-float width the Tensix packer understands
(`DataFormat::Bfp2_b` in the Blackhole LLK, and Block FP2 appears among the
Blackhole matrix-engine input formats), so the p300c silicon can hold it.  It
is not a usable weight format and is not reachable through `ttnn`: two bits are
one sign and one magnitude, so a block holds only `{-1, 0, +1} x 2**exponent`,
and `ttnn` exposes only `bfloat16`, `bfloat8_b`, `bfloat4_b`, `float32` and the
integer types (the vendor spellings; everywhere else this repository says
`bf8_b` and `bf4_b`).  The grid is therefore defined in
`gptqmodel.utils.tt_blockfloat_quant` (`quantize_bfloat2_b`, four codes per
byte, exact pack/unpack) so its cost can be measured, but the HIP kernels do
not implement it and a `bits == 2` module takes the torch path.

## Emulating bf8/bf4 on CUDA

A `bf4_b` / `bf8_b` checkpoint is portable storage, not a device binding, so it
can be validated and benchmarked without a Tenstorrent part. The CUDA kernels in
`gptqmodel_ext/tt_blockfloat_cuda` reproduce the storage exactly — same codes,
same `int8` exponent per 16 values, same round-to-nearest-even grid — so a
checkpoint produces the same numbers there as it will on Tensix. They are used
automatically when a block-float module is on a CUDA device of sm_80 or newer;
the torch path remains the fallback everywhere else, and a failed extension build
logs once and falls back rather than failing a forward pass.

CUDA capability is checked against the module's actual tensor device. The
extension build result is shared across devices, but a device below sm_80 never
uses that result and never marks the extension unavailable for another GPU.

```mermaid
flowchart TD
    A["TTBlockfloatLinear._kernel_linear(x)<br/>or TTBlockfloatEmbedding._kernel_embedding(input_ids)"] --> B["tt_blockfloat_cuda.ready(tensor.device)"]
    B --> C{"supported(device)<br/>NVIDIA sm_80 or newer?"}
    C -- no --> D["return None; module uses Torch dense fallback"]
    C -- yes --> E{"_READY known?"}
    E -- no --> F["prewarm() builds extension once"]
    F --> G{"build succeeded?"}
    G -- no --> D
    G -- yes --> H["CUDA packed-code kernel"]
    E -- yes --> I{"cached build succeeded?"}
    I -- no --> D
    I -- yes --> H
    style D fill:#ffe0e0,stroke:#b00020
```

| Dispatch point | Before | Current |
| --- | --- | --- |
| Linear and embedding calls | `tt_blockfloat.py:233,438` called `ready()` without the tensor device | Both call `ready(tensor.device)`, preserving the CUDA ordinal |
| Build cache | `tt_blockfloat_cuda.py:122` cached the combined current-device capability and build result | `ready(device)` checks the target on every call and caches only `prewarm()` |

That path exists to exercise the dtype, not to serve CUDA inference: the
Tenstorrent backends above are what this repository supports on the cards. See
`gptqmodel_ext/tt_blockfloat_cuda/README.md` for the measured numbers and the two
GEMM paths.

## Scope and follow-up

This change implements the following:

- Explicit `DEVICE.XLA` and `BACKEND.GPTQ_TT_XLA` routing.
- Exact packed 4-bit GPTQ and GPTQ-v2 checkpoint conversion.
- Lazy runtime probing and fail-closed non-TT kernel dispatch.
- Real four-card `XLALinear` numerical validation.
- Native `BACKEND.GPTQ_TTNN` / `TTNNLinear` with on-device nibble extraction,
  `g_idx` expansion, BF16 dequantization and `HiFi4` GEMM.
- Tensor-parallel sharding of `out_features` across a `1xN` TTNN mesh with
  `FABRIC_1D` `all_gather`, measured bit-identical to the single-chip result.
- Single-owner mesh lifecycle in `gptqmodel/utils/ttnn_runtime.py`, with
  fail-closed errors when another runtime already owns the chips.

The following remain future work and are not claimed here:

- A hand-written TT-Metal tile kernel that dequantizes into the matmul operand
  inside one program. The current native path issues separate TTNN ops, so the
  dequantized BF16 tile is materialized per forward (transiently, then freed)
  rather than fused into the GEMM. No custom C++ kernel is built here.
- A post-init repacker that writes a TT-native tile ABI directly, avoiding the
  device-side nibble expansion entirely.
- Multi-card model-level tensor parallelism. Only the per-layer sharded GEMM is
  measured; at OPT-125M widths the `all_gather` dominates, so a real decode win
  needs hidden-dimension sharding or larger per-chip tiles.
- `fabric` beyond `FABRIC_1D`, and 2-D mesh sharding with `cluster_axis`.
- On-device GPTQ quantization and calibration.
- Promoting `TTNNLinear` into `AUTO`. It stays explicit-only until model-level
  token parity is measured, matching the standard set by `XLALinear`.

## Apple Silicon MLX/Metal

`GPTQModel.load(..., backend="mlx")` runs `bf4_b` and `bf8_b` checkpoints on
Apple Silicon without converting them back to a dense weight. The loader moves
the packed `codes` and `exponents` buffers across unchanged and replaces each
`TTBlockfloatLinear` with `MlxTTBlockfloatLinear`; embedding tables become
`MlxTTBlockfloatEmbedding`, and a tied output head reuses the table through
`as_linear()`.

The decode is the same grid arithmetic as the Torch path:

```
value = (code - (2 * levels - 1)) / levels * 2 ** exponent
```

where `levels` is 4 for `bf4_b` and 64 for `bf8_b`. Up to 48 tokens
(`bf4_b`) or 16 tokens (`bf8_b`) use a fused Metal GEMV that expands each code
inside the kernel and reduces four lanes per output column; wider batches
expand the packed stream and apply the block exponent in a single Metal pass,
then multiply on Metal. The 8-bit window is narrower because its decode is
already cheap. Both storage layouts are supported. `block_axis="in"` stores
`[out, in]` with one exponent per 16 inputs; `block_axis="out"` stores
`W^T [in, out]` with one exponent per 16 outputs and is decoded and transposed
once per forward.

Measured on an M5 Ultra at `K = N = 4096`, FP32, relative to the fastest Torch
baseline:

| Format | Tokens | Torch CPU | Torch MPS | MLX Metal | Speedup | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf4_b` | 1 | 4.88 ms | 1.72 ms | 0.24 ms | 7.2x | 6.1e-07 |
| `bf4_b` | 8 | 5.35 ms | 1.67 ms | 0.27 ms | 6.1x | 5.6e-07 |
| `bf4_b` | 16 | 5.36 ms | 1.78 ms | 0.40 ms | 4.4x | 1.2e-06 |
| `bf4_b` | 32 | 5.41 ms | 1.80 ms | 0.60 ms | 3.0x | 1.2e-06 |
| `bf4_b` | 48 | 5.49 ms | 1.82 ms | 0.79 ms | 2.3x | 1.2e-06 |
| `bf4_b` | 128 | 6.01 ms | 1.89 ms | 0.38 ms | 4.9x | 4.1e-04 |
| `bf4_b` | 512 | 10.86 ms | 2.38 ms | 0.51 ms | 4.7x | 4.2e-04 |
| `bf8_b` | 1 | 3.39 ms | 1.36 ms | 0.23 ms | 5.9x | 6.5e-07 |
| `bf8_b` | 8 | 3.91 ms | 1.35 ms | 0.27 ms | 5.1x | 5.9e-07 |
| `bf8_b` | 16 | 3.91 ms | 1.41 ms | 0.39 ms | 3.6x | 1.2e-06 |
| `bf8_b` | 32 | 3.92 ms | 1.41 ms | 0.38 ms | 3.8x | 4.2e-04 |
| `bf8_b` | 128 | 4.76 ms | 1.49 ms | 0.40 ms | 3.7x | 4.1e-04 |
| `bf8_b` | 512 | 9.73 ms | 1.99 ms | 0.52 ms | 3.9x | 4.2e-04 |

Decode is bit-exact against `TTBlockfloatLinear.dequantize`; the small
short-token error is the FP32 GEMV rounding difference, and prefill follows
MLX's reduced-precision matrix multiply. See
[MLX runtime](mlx-runtime.md#tt-block-float-linear-and-embedding-dispatch).
