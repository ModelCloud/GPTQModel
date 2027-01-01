<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GPTQ CUDA decode and small-M dispatch

For single-iteration evaluation on NVIDIA SM80+, TorchLinear decodes contiguous 2-, 3-, 4- and 8-bit weights and zero points packed into INT32 with CUDA. Each thread handles one output column and unpacks one word for 2, 4 or 8 bits. For continuous INT3 it reads three INT32 words per 32 codes, including the two codes that span words. It respects the range-checked output dtype. Planar layouts, training and scale gradients bypass this kernel. When Triton is enabled, INT3 FP32 outputs above 16,777,216 elements keep the Triton path because the 4096 × 11008 benchmark showed no consistent CUDA gain.

The shared `_decode_for_matmul` helper has separate CUDA limits. For eager
NVIDIA calls with 32-bit packing it tries whole INT2/3/4/8 weights through
4,194,304 output elements and INT2/4/8 column tiles through 8,388,608 elements.
INT3 requires FP16 scales and FP16 output. It uses whole weights because 32 codes span three packed words.

On Intel XPU, backend selection verifies the installed Triton runtime by decoding a 32 × 32 INT4 matrix on the current device. The probe checks every output against the expected value and caches the result per device. It uses fixed inputs so validation leaves the model RNG unchanged.

GPTQ inference has two fused Triton kernels for the shapes where a full
dequantize + matmul is dominated by weight traffic:

- `gptq_gemv` for single-token decode (`M == 1`), and
- `gptq_gemm` for the small-batch band (`M` in 2..64 on Ada/Blackwell).

## GPTQ backend migration

GPTQ no longer accepts `BACKEND.GPTQ_TRITON` or `BACKEND.TRITON`.
Use `BACKEND.GPTQ_TORCH` for an explicit reader or leave selection to AUTO.
Existing packed GPTQ checkpoints need no conversion. TorchLinear can still use
the shared fused kernels above when available.

```mermaid
flowchart TD
    A["GPTQ backend selection"] --> B{"Requested backend"}
    B -- "GPTQ_TRITON or TRITON" --> C["Error during selection"]
    B -- "GPTQ_TORCH" --> D["TorchLinear"]
    B -- "AUTO" --> E["Choose a compatible kernel"]
```

## Packed-load small-M GEMM

The kernel loads each packed word once as a `[BLOCK_K / pack_factor,
BLOCK_N]` tile, extracts the lanes with shifts, and reshapes to
`[BLOCK_K, BLOCK_N]`. When `g_idx` is the identity mapping and the K-tile lies
inside one quantization group, scales and zero points are one `[BLOCK_N]` row
per K-tile; act-order keeps the per-row `g_idx` gather. The `tl.dot` call and
its FP32 accumulator are unchanged.

```mermaid
flowchart LR
    A["qweight words<br/>K/pack_factor x N"] --> B["load once<br/>BLOCK_K/pack_factor x BLOCK_N"]
    B --> C["shift and mask<br/>reshape to BLOCK_K x BLOCK_N"]
    D{"uniform_group and<br/>group_size >= BLOCK_K"} -->|"yes"| E["one scales row<br/>one qzeros row per K-tile"]
    D -->|"no"| F["g_idx gather<br/>per-row scales and zeros"]
    C --> G["weights = (code - zero) * scale<br/>cast to activation dtype"]
    E --> G
    F --> G
    G --> H["tl.dot with FP32 accumulator"]
    H --> I{"split_k > 1"}
    I -->|"yes"| J["FP32 partials S x M x N<br/>then fused reduce and cast"]
    I -->|"no"| K["store in the output dtype"]
```

The gate and the fallback are explicit. Anything the kernel cannot represent
stays on the portable path:

```mermaid
flowchart TD
    A["forward gate"] --> B{"architecture has a launch entry"}
    B -->|"no"| X["dequantize + matmul"]:::fallback
    B -->|"yes"| C{"2 <= M <= small_m_max<br/>and dtype in fused set"}
    C -->|"no"| X
    C -->|"yes"| D{"bits in 2/4/8, int32 pack<br/>v2 qzeros, contiguous, no grad"}
    D -->|"no"| X
    D -->|"yes"| E["fused GEMV or small-M GEMM"]

    classDef fallback fill:#ffdddd,stroke:#cc0000,color:#660000
```

## Launch selection

- Ada and Blackwell retile by `M`: `(BLOCK_M, BLOCK_N)` is `(16, 32)` for
  `M <= 16`, `(32, 64)` for `M <= 32` and `(64, 64)` for `M <= 64`.
  `BLOCK_K=128`, 4 warps, 2 stages.
- `M == 1` stays on `gptq_gemv`; it loses to the GEMV on `11008 x 4096`.
- Deterministic split-K picks the largest `S` in `{2, 4, 8}` with
  `K % (128 * S) == 0` and `K / S >= 512`, capped at 4 when `M > 32`. Partial
  sums are FP32 `[S, M, N]`. For non-FP32 outputs with `S` in `{2, 4, 8}`,
  `_gptq_gemm_split_reduce_kernel` accumulates them in FP32 straight into the
  visible output dtype where `_split_reduce_eligible` selects it (`N >= 8192`,
  or `M >= 32` with `N >= 4096`); other shapes keep the Torch sum and release
  the partials before the cast. There are no atomics. The FP32 output dtype
  keeps `output.sum(0)` because its result is already the same size as that
  plane. CDNA4/RDNA4 keep their previously measured single-pass launch.

## Before and after

| Mechanism | Before (`main`) | After |
| --- | --- | --- |
| packed words (`gptq_gemm.py:215-275`) | `[BLOCK_K, BLOCK_N]` addresses; each word fetched `32 / bits` times | one `[BLOCK_K / pack_factor, BLOCK_N]` load, unpacked in registers |
| scales / zeros | per-element gather even for identity `g_idx` | one `[BLOCK_N]` row per K-tile when the group is uniform |
| Ada gate (`gptq_gemm.py:144-146`, `arch.py:70-71`) | `M <= 16`, `K <= 2048`, `N <= 2048` | `M <= 64`, no K/N caps |
| Blackwell | no launch entry | `blackwell` entry, same kernel |
| split-K | none | deterministic FP32 partials, `S` in `{2, 4, 8}` |

## Streaming dispatch precedence

`torch_streaming` and `enable_streaming()` bound dequantization scratch to
output-column tiles. Before, an eligible streaming decoder ran before the
fused GEMV and small-M GEMM, even when a fused projection could run with
less scratch. `TorchLinear._forward_dispatch` now checks whether streaming
is available and passes the combined weight-tile buffer size to
`_try_forward_fused` as a workspace limit.

The fused paths decode inside the projection. The workspace check accounts
for the GEMM's FP32 split-K partials and conservatively counts one FP32
reduction plane even though the fused reduction no longer allocates it, as
well as the full-size temporaries used to add bias. The visible output is
common to both paths. A fused projection that would exceed the limit leaves
the streaming path selected. The workspace limit applies when the streaming
decoder is available for that forward.

```mermaid
flowchart TD
    A["TorchLinear._forward"] --> B["_forward_dispatch"]
    B --> C["_should_use_streaming<br/>compute tile buffer size when available"]
    C --> F["_try_forward_fused"]
    F -->|"eligible and within workspace limit"| G["GPTQ GEMV or small-M GEMM"]
    F -->|"declined"| H{"Streaming available?"}
    H -->|"yes"| S["_forward_streaming"]
    H -->|"no"| D["_forward_dequantized"]:::fallback

    classDef fallback fill:#ffdddd,stroke:#cc0000,color:#660000
```

| Input | Before | After |
| --- | --- | --- |
| M=1, fused eligible and within the workspace limit | streamed tiles | fused GEMV |
| Small M, fused eligible and within the workspace limit | streamed tiles | fused GEMM |
| Fused gates reject the input or scratch exceeds the tile buffer size | streamed tiles | streamed tiles |
| Streaming disabled or unavailable | eager fused or dequantized | eager fused or dequantized |

| Contract field | Behavior |
| --- | --- |
| Operation | GPTQ dequantization and projection, with one bias and adapter application when present. Fused kernels decode in-kernel. Streaming decodes bounded output-column tiles. |
| Regimes | GEMV serves M=1. GEMM serves M=2 up to the device, shape and dtype limit, including up to M=64 on Ada/Blackwell. Prefill above these limits streams when eligible. |
| Dispatch domain | Streaming requires `torch_streaming` or `enable_streaming()`, 2/4/8 bits, the CUDA/HIP runtime, colocated weights, scales and zeros, one `g_idx` iteration, no active gradient requirement on the projection operands, and a decoded weight within the activation dtype range. Fused routes also require their existing architecture, packed-layout, shape, dtype and range gates. |
| Layouts | Both paths consume the module's GPTQ `qweight`, `qzeros`, `scales` and `g_idx`. |
| Numerics | Each path keeps its own reduction and bias epilogue. The visible output follows the activation dtype. |
| Determinism | Eligible fused GEMM uses the existing per-architecture split-K policy. |
| Arch coverage | The workspace check runs on supported fused architectures. Streaming remains available where no fused route is registered. |
| Resources | When both paths qualify, the fused projection's estimated temporary output buffers must fit in the streaming weight-tile buffer budget. Eligible split-K shapes reduce the partials in one kernel into the visible output dtype with no FP32 reduction plane; other shapes release the partials before the Torch cast. Both paths keep decoded weights local to the forward. |
| Runtime contract | Streaming is eager on CUDA/HIP. The workspace comparison uses shape and dtype metadata. |
| Selectability | `TorchConfig(streaming=True, rocm_gemv=False, rocm_gemm=False)` selects streaming for eligible inputs. `TorchConfig(streaming=False)` uses eager dispatch. |

## Contracts

- **Split-K off is bitwise equal** to the pre-rewrite `gptq_gemm`, for FP32 and
  the visible output, for bits 2/4/8, gs128, act-order on/off, FP16 and BF16.
  `test_ada_split_off_is_bitwise_equal_to_pre_rewrite_kernel` compares against a
  frozen copy of the old kernel with `torch.equal`.
- **Split-K on is no worse** than the single-pass kernel against an FP64 Torch
  oracle, and stays inside `1e-3 + 1e-5 * max|ref|`. On K=14336 the measured
  drift is about 5x-10x lower than the single-pass kernel.
- **Split-K reduction** accumulates the partials deterministically with no
  atomics. For `S` in `{2, 4, 8}` it writes the same output bits as the
  previous `output.sum(0).to(output_dtype)` path on the tested shapes, while
  removing the FP32 reduction plane where `_split_reduce_eligible` selects
  the fused kernel and releasing the partials before the cast elsewhere.
- `M == 1` is never routed through the small-M GEMM.
- **Group-index layout.** The fused GEMV and the GEMM gather interpret a
  one-dimensional `g_idx` in logical row order. The launch passes its element
  stride and uses the tensor data pointer, which includes any storage offset.
  A one-dimensional view is used directly. When the last valid row offset
  exceeds signed 32-bit range, the kernels widen the row index before
  multiplying by the stride. Both kernels mask loads past the input width.
- Unsupported widths, v1 qzeros, non-contiguous input and autograd keep the
  portable path; no environment switch selects a path.

## Validation

```bash
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q \
  tests/kernels/test_gptq_ada_gemm.py \
  tests/kernels/test_gptq_gemm_split_reduce_scratch.py
HIP_VISIBLE_DEVICES=1 PYTHONPATH=$PWD \
  /opt/venvs/rocm101t/bin/python -m pytest -q tests/kernels/test_gptq_rocm_gemm.py
```

## Native decode and reduction dispatch

| Operation | Previous path | Current selection |
| --- | --- | --- |
| TorchLinear INT2/3/4/8 | CUDA for eligible INT3, otherwise Triton or Torch | CUDA for eligible packed evaluation, with the original choices for unsupported layouts and wide INT3 FP32 |
| AWQ and Paro weight expansion | Triton | CUDA for supported inputs. Paro prefers Triton for 16-bit outputs above 16,777,216 elements when available. |
| MXFP8 W8A16 | Triton decode | CUDA for small batches and weights, or when Triton is absent |
| NF28 | Triton plane decode and reduction | CUDA for eligible planes and split-K reductions. Flat untagged small prefill keeps its Triton finish. |
| SealKV scale fitting | Triton or Torch | CUDA or Torch |

```mermaid
flowchart TD
    A[TorchLinear.dequantize_weight] --> B{INT2/3/4/8 eval, one iteration, no scale gradient?}
    B -->|No| F{Triton enabled and eligible?}
    B -->|Yes| C{INT3 FP32 above 16M elements and Triton enabled?}
    C -->|Yes| F
    C -->|No| D["_packed_cuda.decode checks SM80+, layout and dtype"]
    D -->|Unsupported| F
    D -->|Supported| E[cutlass_gptq_decode]
    F -->|Yes| G[_dequantize_weight_triton]
    F -->|No| H[Portable Torch decode]
    E --> I[Range-checked output]
    G --> I
    H --> I
    E -. Launch failure .-> J[Raise CUDA error]
    style J fill:#fcc,color:#111
```

### NF28 tile packing and MACaQ rotation

| Operation | Earlier selection | Current selection |
| --- | --- | --- |
| NF28 tiled packing on NVIDIA | Native CUDA or NVIDIA Triton | Native CUDA when supported. Without CUDA bindings, keep the tagged layout. ROCm retains Triton. |
| MACaQ fused rotation and MXFP4 packing | FP32 switched to Triton above 2 MiB | Supported NVIDIA inputs through 16 MiB use CUDA for FP16, BF16 and FP32. Larger inputs prefer Triton when installed. |

```mermaid
flowchart TD
    A[prepare_tiles] --> B{Eligible for tiles?}
    B -->|No| C[Keep tagged layout]
    B -->|Yes| D{ROCm?}
    D -->|Yes| E[AMD Triton pack]
    D -->|No| F{Native CUDA available?}
    F -->|Yes| G[CUDA tile pack]
    F -->|No| C
    H[rot_scale_quantize_mxfp4] --> I{Eligible CUDA and input up to 16 MiB or Triton absent?}
    I -->|Yes| J[macaq_cuda.quantize]
    I -->|No| K[Existing fallback]
```

## Marlin checkpoint scales

| Entry | Before | After |
| --- | --- | --- |
| `MarlinLinear._forward_checkpoint_scales` | Triton or Torch unpacking | Native CUDA for eligible INT4 and INT8 full weights and column tiles, with the same FP32 result |
| `MarlinLinear._forward_checkpoint_scales` fallback tiling | Ada `M <= 64`, 32 MiB tile; all other rows full weight | Ada `M <= 64` keeps 32 MiB; Ada `M` 65..128 and Blackwell `M` 1..128 use 48 MiB when the full FP32 weight is at least 128 MiB; otherwise legacy full weight |
| `AwqMarlinLinear.forward` fallback tiling | Ada `M <= 64`, 32 MiB tile; all other rows full weight | Ada `M <= 64` unchanged; Blackwell `M` 1..32 uses 64 MiB when the full FP32 weight is at least 128 MiB; otherwise legacy full weight |
| `TorchFP8Linear` | Imported the fused block GEMV at module load | Defers the optional import to GPU planning and launch |

```mermaid
flowchart TD
    A[MarlinLinear._forward_checkpoint_scales / AwqMarlinLinear.forward] --> B{_marlin_fallback_tile_budget or _awq_marlin_fallback_tile_budget?}
    B -->|Yes| C[Request a column tile]
    B -->|No| D[Request all columns]
    C --> E[_decode_checkpoint_weight]
    D --> E
    E --> F{Supported CUDA layout and dtype?}
    F -->|Yes| G[cutlass_gptq_decode]
    F -->|No| H{Eligible Triton fallback?}
    H -->|Yes| I[triton_dequant]
    H -->|No| J[_unpack_checkpoint_weight]
    G --> K[FP32 weight for wide reduction]
    I --> K
    J --> K
    G -. Launch failure .-> L[Raise CUDA error]
    style L fill:#fcc,color:#111
```

## Rank-16 LoRA prefill

| Operation | Previous selection | Current selection |
| --- | --- | --- |
| Ada LoRA prefill | Required Triton for INT4 weights | CUDA reads full weights or column tiles directly. Unsupported inputs retain the previous fallback. |
| FTQ automatic selection | Imported the GB10 backend before checking capability | Checks for SM121 before loading the optional backend |

```mermaid
flowchart TD
    A[TorchLinear._lora_prefill_tile] --> B{Tuned shape and range-safe FP16?}
    B -->|No| C[Ordinary streaming or dense path]
    B -->|Yes| D{_packed_cuda.can_decode}
    D -->|Yes| E[CUDA packed decode]
    D -->|No| F{Triton enabled and eligible?}
    F -->|No| C
    F -->|Yes| G[triton_dequant]
    G --> H[FP32 product]
    E --> H
    H --> I[lora16_into]
    E -. Launch failure .-> J[Raise CUDA error]
    style J fill:#fcc,color:#111
```

## CUDA migration coverage

The packed CUDA decoder and the fused linear operators have different jobs.
The [small-M benchmark](../tests/benchmark/benchmark_gptq_cuda_small_m.py)
times native decode plus matmul against normal TorchLinear dispatch using CUDA
events and a cold cache. A decoder win alone does not establish a fused GEMM win.

| Operation | Previous path | Current CUDA coverage | Remaining work |
| --- | --- | --- | --- |
| [QQQ](qqq-kernel-selection.md) | Gather-based checkpoint permutation | Two packed reads per eight codes on NVIDIA with CUDA bindings | W4A8 GEMM, ROCm and binding fallback |
| [MACaQ](macaq.md) | Identity rotation for D1 pre-scaling | Direct eligible W4A4 packing from 2,097,152 elements | Small activations and scaled GEMM |
| [MXFP8 and NVFP4](nvfp4.md) | Short prefills above 16 rows used fused Triton | Up to 64 rows at 16 MiB for MXFP8 and 32 rows at 8 MiB for NVFP4 | Wide and long prefills |
| AWQ and [PARO](paro.md) | Decoder exported through a Triton alias | Direct decoder imports | Fused projections and portable fallbacks |
| NF28 | Split-K reduction imported the Triton module | CUDA flags and reduction load independently | Limb packing, partial products and HIP |

The remaining kernel families include GPTQ fused GEMV/GEMM, bitsandbytes,
GGUF, TWLA, MDBF, FTQ beam search and projection, FP8 block and Tenstorrent
block-float operations, SealKV center encoding and attention, NF12 FP32 and
NF57 HIP. Keep their correctness and performance comparisons until each
replacement covers the same inputs and devices. Historical results, checkpoint
field names and migration errors do not imply a runtime dependency.

## SealKV standalone encoding

One warp encodes one FP32 row against a contiguous 1,024-entry FP32 codebook.
The CUDA encoder packs each lane's predecessor choices into 32-bit words.
Separating warm-up from the reverse pass lets the compiler unroll eight
coordinates at a time. The forward trace still starts at the lowest-cost
boundary and resolves ties by lowest state. The payload remains exactly
`width * bits / 8` bytes per row.

Engram calls [sealkv_trellis.encode](../gptqmodel/utils/sealkv_trellis.py)
directly. Eligible CUDA calls skip loading the fused cache and Triton kernels.
The original `sealkv_cuda.encode` entry point remains available.

| Input | Previous GB10 CUDA rows | Current GB10 CUDA rows | Other NVIDIA SM80+ |
| --- | ---: | ---: | ---: |
| Width 8 or 16 | 1–8,192 | 1–8,192 | 1–8,192 |
| Width 32 | 1–4,096 | 1–4,096 | 1–4,096 |
| Width 64 | 1–2,304 | 1–2,304 | 1–2,304 |
| Width 128, 2 bits | 1–768 | 1–768 | 1–512 |
| Width 128, 3 bits | 1–768 | 1–1,024 | 1–512 |
| Width 128, 4 bits | 1–3,072 | 1–3,072 | 1–512 |
| Width 256, 4 bits | 1–1,048,576 | 1–1,048,576 | None |
| Width 256, 2 bits | 256–576 | 256–576 | None |
| Width 256, 3 bits | 192–768 | 192–768 | None |

The ranges count flattened rows and include both endpoints. On GB10,
Engram can pack its default 1,024-row chunk at width 128 and 3 bits
without importing the fused cache module. At width 256,
the persistent encoder wins for small batches of 2-bit and 3-bit rows
and recovers its advantage as batches grow. These ranges apply when both
launchers are available. With CUDA bindings alone, native
encoding handles every supported width. The fused cache encoder and attention
paths are separate.

The [standalone benchmark](../scripts/benchmark_sealkv_trellis.py) checks
packed bytes and reports median CUDA event timings for both encoders.
Run from the repository root with CUDA bindings and Triton installed.

```bash
PYTHONPATH=. python scripts/benchmark_sealkv_trellis.py --width 128 --bits 3 --rows 768 769 1024 1025
PYTHONPATH=. python scripts/benchmark_sealkv_trellis.py --width 128 --rows 2048 2049 2560 3072 3073
PYTHONPATH=. python scripts/benchmark_sealkv_trellis.py --width 256 --rows 65537 131072 262144 524288 1048576
```

```mermaid
flowchart LR
    A[Standalone rows] --> B{CUDA bindings available?}
    B -->|Yes| C{Within native row range?}
    C -->|Yes| D[Warp encoder with lane-private trace]
    C -->|No| F{Persistent encoder available?}
    F -->|No| D
    F -->|Yes| E[Persistent encoder]
    B -->|No, Triton installed| E
```

## General dispatch

```mermaid
flowchart LR
    A[Packed operation] --> B{Eligible CUDA shape and device?}
    B -->|Yes| C[Native CUDA]
    B -->|No| D[Existing format-specific dispatch]
    D --> E[Portable or fused kernel]
```
