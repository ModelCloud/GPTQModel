<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# ExLlamaV2 descriptor lifecycle

ExLlamaV2 GPTQ and AWQ matrix construction changes packed words in place. AWQ
first repacks checkpoint words, and both formats shuffle the result for the
native GEMM. A descriptor borrows those tensors; freeing the descriptor does
not restore checkpoint words. This applies to separate projections and fused
gate/up or QKV groups.

## Before

```mermaid
flowchart TD
    INIT["post_init: make_q_matrix shuffles qweight"] --> EVENT{"Next event"}
    EVENT -->|"_apply or clear_weight_cache"| FREE["Free q_handle; keep shuffled qweight"]
    FREE --> MAKE["_ensure_q_handle calls make_q_matrix again"]
    MAKE --> BAD["Shuffle the same words again; output changes"]
    EVENT -->|"FusionKernelSpec.combine"| CLONE["Clone live descriptor into fused layer"]
    CLONE --> DROP["clear_weight_cache frees fused descriptor"]
    DROP --> FAIL["rebind clones a missing descriptor"]
    style BAD fill:#fff1f0,stroke:#cf1322
    style FAIL fill:#fff1f0,stroke:#cf1322
```

## Current flow

```mermaid
flowchart TD
    RAW["Checkpoint qweight"] --> FINAL["post_init or AWQ _ensure_q_handle: repack AWQ once"]
    FINAL --> FIRST["make_q_matrix: shuffle once; set _native_shuffled"]
    FIRST --> EVENT{"Next event"}
    EVENT -->|"_apply or clear_weight_cache"| FREE["_release_q_handle: free descriptor, keep native words"]
    FREE --> BIND["_ensure_q_handle: already_shuffled=True; rebuild metadata without reshuffling"]
    EVENT -->|"load_state_dict with qweight"| LOAD["Detach fusion views; classify Torch runtime metadata or checkpoint words"]
    LOAD -->|"raw checkpoint"| FINAL
    LOAD -->|"already finalized"| BIND
    LOAD -->|"AWQ raw qweight or qzeros alone"| PARTIAL["Raise RuntimeError before copying mixed layouts"]
    EVENT -->|"AWQ qweight replaced directly"| SHAPE{"qweight still has native shape?"}
    SHAPE -->|"no: raw checkpoint shape"| FINAL
    SHAPE -->|"yes"| BIND
    EVENT -->|"_FusionGroup.install"| CLONE["FusionKernelSpec.combine: clone live descriptor into packed layer"]
    CLONE --> VIEWS["_share_operands: bind source views while descriptors stay live"]
    VIEWS --> SNAPSHOT["FusionKernelSpec.release_operand_snapshots:<br/>drop the pre-fusion _q_fast operand snapshots"]
    SNAPSHOT --> RUN["Packed and direct source forwards use native GEMM"]
    RUN -->|"inference tensor mutation"| INVALIDATE["Installed clear_weight_cache invalidates group; next call rebuilds views"]
    INVALIDATE --> CLONE
    RUN -->|"source storage or device changes"| MOVED["Installed clear_weight_cache frees source descriptor; direct forward rebinds on new storage"]
    MOVED --> BIND
    RUN -->|"_FusionGroup.remove"| REMOVE["Clone independent source operands; rebind before freeing packed descriptor"]
    VIEWS -->|"source descriptor missing"| ERROR["_ensure_q_handle raises RuntimeError"]
    style ERROR fill:#fff1f0,stroke:#cf1322
    style PARTIAL fill:#fff1f0,stroke:#cf1322
```

| Event | Previous behavior | Current behavior |
| --- | --- | --- |
| Same-device or cross-device move | `_ensure_q_handle` shuffled finalized words again | `_native_shuffled` selects the descriptor-only constructor path; act-order permutations are rebuilt from `g_idx` |
| Explicit cache clear | Freed the descriptor, then reshuffled on demand | Frees the descriptor; next bind leaves packed words intact |
| Checkpoint load | Could treat raw AWQ words as finalized or write into a fused view | Detaches fused operands, restores checkpoint shape, resets native flags; AWQ repacks before its next bind |
| Torch runtime `state_dict()` load | Reshuffled finalized GPTQ words | GPTQ stores layout in local state metadata; AWQ recognizes its distinct runtime shape and binds without reshuffling |
| Partial AWQ checkpoint load | Could mix raw and repacked zeros/weights | Rejects raw qweight or qzeros alone after AWQ finalization; accepts matching runtime metadata |
| Direct AWQ checkpoint-buffer replacement (`gptqmodel/nn_modules/qlinear/exllamav2_awq.py:195-210`) | `_awq_repacked` stayed true after raw words replaced native buffers; the next handle received raw layout | `_ensure_q_handle` detects the raw qweight shape, resets the native flags, and repacks before binding |
| Fusion install | `FusionKernelSpec.combine` freed its new descriptor before `rebind` | Keeps the cloned descriptor; source views clone from live descriptors |
| Fused source device or dtype move | A source descriptor still named the old GPU or scale buffer | Installed cache clear releases the changed source descriptor; direct execution rebinds before fusion resumes |
| Fusion removal | Source handles could be freed before restoring independent operands | Rebinds each source to its restored packed allocation |
| Fusion install (retained storage) | Sources and the copied executor kept a `_q_fast` snapshot of their standalone `qweight`/`qzeros`/`scales`, so the replaced allocations outlived every fused forward | `FusionKernelSpec.release_operand_snapshots` drops those snapshots after `_share_operands`; descriptors stay live and a direct source call rebuilds its snapshot on the fused views |
| Direct source forward on fused views | `exllamav2_clone_q_matrix(compact=True)` copied all three packed operands into contiguous tensors on every fallback forward | `clone_q_matrix` binds row-major aligned column slices through `q_weight_stride`, `qzeros_stride` and `scales_stride`; only non-row-major or misaligned layouts are compacted |
| Act-order descriptor build | `QMatrix::make_sequential` staged the full packed weight in a raw `cudaMalloc` buffer | Column-tiled staging is capped at 4 MiB in a Torch allocator tensor and released before the constructor returns |

Relevant code: `gptqmodel/nn_modules/qlinear/exllamav2.py`,
`gptqmodel/nn_modules/qlinear/exllamav2_awq.py`,
`gptqmodel_ext/exllamav2/cuda/q_matrix.cu`,
`gptqmodel_ext/exllamav2/cuda/q_matrix_awq.cu`, and
`gptqmodel/models/fusion_kernels.py`. Tests in
`tests/module_tree/test_fusion_kernel_backends.py` compare both activation
dtypes and multiple row counts with an independent Torch oracle. Native
descriptors own pointers only; inference retains packed INT4 words, scales,
zeros, and optional act-order indices, with no retained dense weights.

## Measured validation

On 2026-11-11, both RTX 4090 and RTX 5090 passed 20 focused native cases:
FP16 and BF16 gate/up, GQA QKV, MHA QKV, cache clear, checkpoint reload, and
act-order rebind. The maximum fused projection error against the independent
FP32 Torch oracle, rounded to the visible dtype, was `0.000244140625` for
FP16 and `0.001953125` for BF16 on both GPUs (acceptance: `rtol=atol=2e-3`).
The fused 512-by-2048 layer retains 512 KiB of INT4 `qweight`; source leaves
hold views into that allocation. Additional packed-weight cache and retained
dense-weight bytes are both zero. The existing large-row fallback allocates a
transient bounded FP16 column tile (the full 2 MiB reconstruction for that
shape) during its GEMM and releases it before returning; BF16 uses the bounded
FP32 column tile and activation cast.

RTX 4090, FP16 Llama MLP parent, 512 input channels, 1024 output channels per
projection; median of five CUDA-event measurements of 100 calls after 20
warmups (milliseconds per parent forward):

| Backend | Rows | Separate | Fused |
| --- | ---: | ---: | ---: |
| GPTQ ExLlamaV2 | 8 | 0.103 | 0.078 |
| GPTQ ExLlamaV2 | 257 | 0.118 | 0.088 |
| AWQ ExLlamaV2 | 8 | 0.113 | 0.075 |
| AWQ ExLlamaV2 | 257 | 0.109 | 0.085 |

## CUDA prefill coefficient range

The previous dense reconstruction used FP16 for every GPTQ-style coefficient
in both the GPTQ and AWQ extensions. The subsequent cuBLAS or FP32 matmul
could therefore read infinity for a finite packed coefficient. For example,
code 10, zero 8 and scale 32768 decode to 65536. With activation 0.25 the
result is exactly 16384.

```mermaid
flowchart TD
    A["gemm_half_q_half with a GPTQ or AWQ descriptor"] --> B{"FP16 activation"}
    B -->|no| C["QMatrix::reconstruct_gptq into a bounded FP32 column tile"]
    C --> D["FP32 matmul"]
    B -->|yes| E{"Native packed GEMM selected"}
    E -->|yes| F["gemm_half_q_half_cuda"]
    E -->|no| G["Existing FP16 column tile and cuBLAS product"]
    G --> H["QMatrix::repair_gptq_prefill checks nonfinite results"]
    H -->|wide packed coefficient| I["Recompute output from packed codes in FP64"]
    H -->|ordinary output| J["Keep cuBLAS result"]
    D --> K["Python linear epilogue adds optional bias before narrowing"]
    F --> K
    I --> K
    J --> K
```

`GptqDecodeView` shares the shuffled-nibble, zero and act-order indexing
between the two extensions. Reconstruction and repair use the current CUDA
stream. Any dense reconstruction belongs to the active operation. FP16
packed GEMM continues using the existing native path.

The dense fallback reconstructs one output-column tile at a time: FP16 tiles
are capped at 16 MiB and FP32 tiles at 64 MiB, with activation casts capped at
32 MiB and FP32 product tiles at 16 MiB. This replaces the full `K x N` weight
materialization that previously reached 86 MiB for FP16 and 172 MiB for FP32
on a `4096 x 11008` layer. Tiles are call-local and released before the next
column tile; the output copy and the post-tile nonfinite repair are unchanged.
See [ExLlamaV2 dense fallback column tiles](kernel-scratch-lifecycle.md#exllamav2-dense-fallback-column-tiles).

Fused source operands bind through their row strides instead of per-forward
compact copies, and act-order row staging is capped by column tiles. See
[ExLlamaV2 fused-view binding and act-order staging](kernel-scratch-lifecycle.md#exllamav2-fused-view-binding-and-act-order-staging).
