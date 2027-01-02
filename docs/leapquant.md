# LeapQuant recurrent-state quantization

[Documentation index](README.md) · [Project overview](../README.md)

LeapQuant is an opt-in runtime quantizer for the fixed-size recurrent state of
delta-rule linear attention. It is **not** a weight format: model weights,
checkpoints, and `quant_method` are unchanged. LeapQuant composes with weight
quantization in the supported GPT-QModel ports.

Reference: *LeapQuant: Efficient Linear Attention with Accurate Recurrent State
Quantization*, [arXiv:2609.38166](https://arxiv.org/abs/2609.38166).

## Why the state

A Gated DeltaNet (GDN) or Kimi Delta Attention (KDA) layer compresses the
context into a state matrix `S` of shape `[key_dim, value_dim]`. Every decoded
token reads that matrix, applies a diagonal decay and one rank-one delta-rule
update, and writes it back. The state is both a memory cost and a per-token
traffic cost, so weight-only quantization does not address it.

LeapQuant uses three training-free mechanisms:

1. **Per-window quantization.** The packed checkpoint stays fixed for a window
   of tokens. Each token's `(decay, key, update)` record is buffered in higher
   precision, and the state is re-quantized only at the window boundary.
2. **Compensator Tokens.** A rank-`R` high-precision outer-product term captures
   the state's dominant structure. Only the residual is quantized, and the term
   is replayed additively at readout.
3. **Residual smoothing.** Key rows are rescaled by the square root of their
   mean residual magnitude before symmetric quantization, then rescaled back at
   readout.

## Usage

```python
from gptqmodel import GPTQModel, KVCacheConfig, LeapQuantConfig

model = GPTQModel.load(
    src="Kimi/Kimi-K3",
    kv=KVCacheConfig(state=LeapQuantConfig(bits=8, window=16, rank=4)),
)
out = model.generate("...", max_new_tokens=128)
```

The option is off by default. It can be enabled or disabled after loading, but
the policy must be set before the first forward; an existing recurrent-state
cache keeps the policy it was created with. Recurrent state requires the dynamic cache and cannot be combined with KV quantization. Set it on the model before generation.

```python
model.configure_kv(KVCacheConfig(state=LeapQuantConfig(bits=8)))
model.configure_kv(None)  # use the unquantized path for new caches
```

| Field | Default | Meaning |
| --- | --- | --- |
| `bits` | `8` | Symmetric code width: `4`, `6`, or `8`. 4/6-bit codes are bit-packed; 8-bit is the production accuracy point. |
| `window` | `16` | Tokens between state quantizations. `1` is per-token quantization. |
| `rank` | `4` | Compensator Tokens. `0` disables them; `6` is recommended for 4/6-bit. |
| `smooth` | `True` | Key-row residual smoothing. |
| `use_cuda` | `True` | Use the fused CUDA decode and sketch kernels on accelerators. Set `False` to force the portable Torch path. |
| `buffer_dtype` | `bfloat16` | In-window key/update buffer dtype (`float16`, `bfloat16`, or `float32`). |
| `lowrank_iters` | `2` | Power iterations for the randomized Compensator fit. |
| `lowrank_oversample` | `4` | Oversampling columns for that fit. |

## Supported ports

| Family | Port | Status |
| --- | --- | --- |
| Kimi K3 with KDA layers | `models/ports/kimi_k3` | Supported |
| Qwen3.5 dense (GDN) | `models/ports/native/qwen3_5` | Supported |
| Qwen3.5-MoE (GDN) | `models/ports/native/qwen3_5_moe` | Supported |
| Qwen3-Next (GDN) | `models/ports/native/qwen3_next` | Supported |
| GLM-5.3 (KDA) | `models/ports/native/glm5_next` | Supported |

The quantizer applies to the delta-rule family whose update is a diagonal decay
followed by one rank-one correction. It does not apply to softmax attention or
to Mamba-style selective SSMs.

GDN permits fewer key heads than value heads. The quantizer repeats each key
head across its value-head group in the same order as the port's delta-rule
kernel, and each value head keeps an independent packed state.

## Continue a cached sequence

For Qwen3.5, Qwen3.5-MoE, Qwen3-Next, Kimi K3 and GLM-5.3, run the prefix with
`use_cache=True`. Pass `cache=output.cache` with the new tokens on the next
forward call. Reuse the same cache to keep its packed recurrent state and
quantization policy. Start a new cache to apply a different policy.

## Flow

`generate()` prepares the cache before the first forward. Qwen3.5, Qwen3.5-MoE,
Qwen3-Next and GLM-5.3 resolve the decoder policy in
`LeapQuantGenerationMixin`. The Kimi K3 port creates its own cache in
`KimiLinearModel.forward`. A caller-provided cache retains the policy selected
when it was created.

```mermaid
flowchart TD
    A[Generate with caching] --> B{Caller supplies cache}
    B -->|Yes| C[Keep the caller cache]
    B -->|No| D{Decoder enables LeapQuant}
    D -->|No| E[Build the port's dense cache]
    D -->|Yes| F[Build the port's LeapQuant cache]
    C --> G[Model forward]
    E --> G
    F --> G
    G --> H{Packed recurrent state}
    H -->|No| I[Run the dense recurrence]
    H -->|Yes| J{Unpadded and unpacked input}
    J -->|No| K[Raise before updating cache]
    J -->|Yes| L[Run packed prefill or decode]
```

```mermaid
flowchart TD
    A[Decode token] --> B{State policy}
    B -->|off| C[Existing delta-rule kernel]
    C --> D[Dense recurrent state]
    B -->|LeapQuant| E[Packed checkpoint + window buffer]
    E --> F[Replay buffered records]
    F --> G[Compute output and new update]
    G --> H{Window boundary}
    H -->|no| I[Buffer record]
    H -->|yes| J[Fit Compensator and quantize residual]
    J --> E
```

### Before and after

| Area | Before | After (LeapQuant enabled) |
| --- | --- | --- |
| Generation cache | The generation framework creates the default dense cache for Qwen3.5, Qwen3.5-MoE, Qwen3-Next and GLM-5.3. | The decoder's LeapQuant policy selects a packed recurrent cache before the first forward. |
| Decode state | `KimiDeltaAttention`, `Qwen3_5GatedDeltaNet`, `Qwen3_5MoeGatedDeltaNet`, `Qwen3NextGatedDeltaNet`, and `Glm5NextTextLinearAttention` read and rewrite a dense recurrent tensor through the cache layer. | The cache layer owns a `LeapQuantState`; decode replays the packed checkpoint and buffered records, then re-quantizes at the window boundary. |
| Cache ownership | A Transformers `LinearAttentionLayer` or `KimiDeltaCacheLayer` stores the dense recurrent tensor. | `LeapQuantLinearAttnLayer` or `KimiDeltaCacheLayer(state_quant=...)` stores packed codes, scales, Compensator factors, and the window buffer; the dense slot stays empty. |
| Prefill | The port kernel writes the final dense state. | The same dense kernel runs, then `LeapQuantState.quantize_` checkpoints the final state and clears the window. |
| Invalid cache inputs | Ports process input masks and cache operations for their dense recurrence. | The packed path rejects padding, packed sequence boundaries, crop, live batch expansion, and a changed state shape before updating the cache. |
| Default | Dense FP32 recurrent state. | Unchanged: `state=None` returns the original cache and kernel path. |

Prefill uses the port's existing FP32 delta-rule kernel: the packed checkpoint
is materialized for the call, the prompt runs in the model dtype, and the final
state is checkpointed and the window reset. Decode uses the packed path above.
The portable decode path replays the buffered window into a transient dense
FP32 state for each step and releases it immediately; it is never retained.
No dense state is retained after the call.

`LeapQuantState.prefill()` processes a prompt on a temporary copy of the packed
checkpoint and window buffer. It commits that copy once all outputs are ready.
If a later token fails, the caller can correct the prompt and retry it against
the original state. The model ports use their own prefill kernels.

An unindexed accelerator request is resolved when `LeapQuantState.reset`
allocates the packed codes or `LeapQuantState.to` moves them. Window
storage and subsequent decode calls use the ordinal on the resulting codes.
Previously those calls could resolve the current accelerator again, so a
later device-context change redirected the decode or reset.

```mermaid
flowchart LR
    A["LeapQuantState.reset or LeapQuantState.to"] --> B["Allocate or move codes"]
    B --> C["Bind self.device to codes.device"]
    C --> D["Place scales, factors and window"]
    D --> E["Step and reset on the bound device"]
```

## Storage

The persistent representation is:

| Component | Stored layout |
| --- | --- |
| 8-bit codes | `int8 [B, H, K, V]` |
| 4-bit codes | `uint8 [B, H, K, ceil(V/2)]`, two signed nibbles per byte |
| 6-bit codes | `uint8 [B, H, K, 3*ceil(V/4)]`, four signed 6-bit codes per three bytes |
| key scale | `float32 [B, H, K]` |
| value scale | `float32 [B, H, V]` |
| compensator factors | `float16 [B, H, K, R]` and `float16 [B, H, V, R]` |
| window keys/updates | `[B, H, L, K/V]` in the configured buffer dtype |
| window decay records | `[B, H, L, K]` for KDA or `[B, H, L, 1]` for GDN, FP32 |

The packed widths use the same symmetric integer grid as 8-bit:
`code = round(residual / scale)`, clamped to `[-qmax, qmax]` with
`qmax = 2^(bits-1) - 1`. The negative endpoint `-2^(bits-1)` is unused, so
every stored code fits the symmetric range and the packer never needs an
out-of-range sentinel.

Value scaling uses the measured FP32 column maximum. With smoothing enabled,
the key scale uses the square root of the mean absolute residual per row.
Both scales preserve positive measurements, including magnitudes below
`1e-12`. A measured zero uses the positive sentinel so zero rows and columns
can be packed without dividing by zero. The previous floor rounded small
nonzero states entirely to zero before the next decode.

For 4-bit rows, the first code occupies the low nibble and the second the high
nibble. For 6-bit rows, four codes form one 24-bit little-endian group: code 0
is bits 0-5, code 1 is bits 6-11, code 2 is bits 12-17, and code 3 is bits
18-23. Codes use two's-complement representation, so unpacking sign-extends
each field. A row whose `V` is not a whole number of groups is padded with
zero codes; the padding is not part of the logical state and is discarded when
the row is unpacked.

For `K=V=128`, `L=16`, `R=4`, the checkpoint is about 0.69 bytes per state
element at 4-bit, 0.94 at 6-bit, and 1.19 at 8-bit before the window buffer.
The buffer adds about 8 KiB per head for GDN and about 16 KiB per head for
KDA. The buffer is part of `storage_bytes()` and is never omitted from memory
accounting.

```mermaid
flowchart LR
    A["logical signed codes<br/>[B, H, K, V]"] --> B{"bits"}
    B -->|8| C["int8 codes<br/>[B, H, K, V]"]
    B -->|4| D["uint8 nibble pairs<br/>[B, H, K, ceil(V/2)]"]
    B -->|6| E["uint8 6-bit groups<br/>[B, H, K, 3*ceil(V/4)]"]
    C --> F["dequantize"]
    D --> G["unpack to transient int8"]
    E --> G
    G --> F
```

| Area | Before | After |
| --- | --- | --- |
| 4-bit code storage | `int8 [B, H, K, V]`, 1 B/elem | `uint8` nibble pairs, 0.5 B/elem |
| 6-bit code storage | `int8 [B, H, K, V]`, 1 B/elem | `uint8` 4-in-3 groups, 0.75 B/elem |
| 8-bit code storage | `int8 [B, H, K, V]` | unchanged |
| `checkpoint_bytes()` | identical for 4/6/8-bit | decreases with `bits` |
| `packed_state()` | format version 1, int8 codes | format version 2, `code_container` plus packed codes |
| Dequantize | reads int8 codes directly | unpacks to a transient int8 tensor, then dequantizes |

`packed_state()` now reports format version 2 and the `code_container` field.
Version 1 snapshots stored one int8 element per code and are rejected on
restore.

Unpacking is transient: the logical `int8` tensor is consumed by the current
dequantization and is never retained as a second persistent copy. 8-bit remains
the recommended accuracy point, and 4/6-bit now reduce checkpoint storage as
well as code width.

## Constraints

The implementation fails closed instead of silently degrading:

- Use unpadded input with an optional 2D all-ones mask. The ports check this
  before masking or changing the cache, including during single-token decode.
- The packed path rejects `cu_seqlens` and other packed sequence boundaries.
- Use the default dynamic cache for generation with LeapQuant. A cache can
  reorder live sequences at the same batch size. A live cache rejects
  expansion: `batch_repeat_interleave` raises, and a forward whose batch size
  or state geometry differs from the existing packed state raises instead of
  rebuilding it. Device moves keep the packed state.
- The packed cache supports ordinary generation and cached continuation.
  Operations that require recurrent-state rollback raise.
- Training and autograd are not supported.
- The prefill path uses a transient dense state; it is not a memory-saving
  claim.

## Validation

The tests are:

```bash
python -m pytest tests/test_leapquant_state.py tests/test_leapquant_models.py -q
```

`test_leapquant_state.py` compares the quantizer against a hand-written FP32
delta-rule recurrence, covers 4/6/8-bit, window boundaries, Compensator rank,
smoothing, packed-container bit layout, every representable code, partial rows,
storage accounting, reorder, and non-finite rejection. It also selects the
fused and Torch paths explicitly, compares their outputs and reconstruction
error, and covers the `use_cuda` switch. `test_leapquant_models.py`
checks Kimi K3, Qwen3.5, Qwen3.5-MoE, Qwen3-Next, and GLM-5.3 prefill/decode
parity, packed-code cache ownership, cache-layer selection, padded-mask and
`cu_seqlens` rejection, and the public toggle. The regressions also cover
`generate()`, cache continuation after offload and reorder, and retries after an
invalid packed restore or a quantization failure.

The portable Torch path remains the correctness reference and the fallback.
Replace the retired `LeapQuantConfig(use_triton=...)` switch with `use_cuda`.
ROCm, CPU and systems without CUDA bindings use Torch.

On NVIDIA GPUs with CUDA Python bindings and NVRTC, `use_cuda=True` selects
four native CUDA kernels:

- `cutlass_leapquant_step` dequantizes one `[K, V]` state
  slice, replays the buffered records in registers, computes the prediction,
  update and readout, and stages the rounded record. It reads the packed code
  container directly and writes dense state only at a window boundary.
- `cutlass_leapquant_sketch` orthonormalizes the narrow randomized-fit
  sketch with modified Gram-Schmidt, replacing the Cholesky and triangular
  solve pair that dominated the fit's host time.
- `cutlass_leapquant_combine` computes the rank-R compensator product into a
  state plane, or subtracts it from the caller's state in place at a window
  boundary.
- `cutlass_leapquant_replay` materializes the checkpoint (factor product plus
  packed residual) and replays the buffered updates in one pass, replacing the
  full-plane Torch residual and per-token outer-product temporaries.

All four kernels compute in FP32. The decode kernel stages the buffer record but
the caller commits it only after the kernel's finiteness flag passes, so a
rejected token leaves the packed state unchanged. The fused decode path is
used when `rank > 0`, `K <= 256`, and `rank <= 16`; the fused sketch path also
requires at most 16 sketch columns. CPU, explicit `use_cuda=False`, and other
shapes keep the Torch path. The state kernels accept arbitrary key/value
dimensions, 4/6/8-bit packed codes, scalar or per-key gates, and float32,
float16 or bfloat16 window buffers; they are selected only when `rank <= 16`
and `use_cuda=True`.

### State kernel contracts

| Field | `cutlass_leapquant_combine` | `cutlass_leapquant_replay` |
| --- | --- | --- |
| Operation | Compute `factors_key @ factors_value.T`, or `source - product`, per state element | Compute the factor product, add the packed quantized residual, and replay buffered delta-rule updates in order |
| Regimes | Fit residual and boundary quantize at every window boundary; any batch/head count | `dequantize` (`window_count=0`), `materialize` and Torch-path replay for any window count |
| Dispatch domain | `use_cuda=True`, CUDA device with NVRTC, `rank <= 16`, contiguous float16 factors and float32 state | Same plus packed codes 4/6/8-bit, contiguous window buffers in float32/float16/bfloat16, `gate_dim` 1 or `K` |
| Layouts | Packed state `[B, H, K, V]` row-major float32; factors `[B, H, K/R, R]` float16 | Packed code container per bit width, scales `[B, H, K]`/`[B, H, V]`, window buffers `[B, H, W, K/V]`, alpha `[B, H, W, G]` |
| Numerics | FP32 rank-order accumulation with round-to-nearest add/multiply; bitwise equal to Torch bmm/product subtraction for ranks 1–16 | FP32 product, reciprocal-scaled residual, and sequential update; bitwise equal to Torch replay for all bits, buffer dtypes and gate modes |
| Determinism | One thread per output element, fixed rank order, no atomics | One thread per output element, fixed rank and token order, no atomics |
| Arch coverage | Built and run on SM89 (RTX 4090) and SM120 (RTX 5090); other CUDA archs not run here | Same |
| Resources | No shared memory, no global scratch beyond the output plane; one thread per state element | Same; output plane only |
| Runtime contract | Current stream, device guard, bounds-checked grid, no host sync or data-dependent host branch | Same; one launch for all buffered tokens |
| Selectability | `LeapQuantConfig(use_cuda=False)` forces the Torch reference path; no environment switch | Same |

The old/new scratch diagrams, peak and latency measurements, and regression
references are in [LeapQuant state replay and residual staging](kernel-scratch-lifecycle.md#leapquant-state-replay-and-residual-staging).

```mermaid
flowchart TD
    A[Decode token] --> B{use_cuda and accelerator}
    B -->|no| C[Torch replay]
    B -->|yes| D[CUDA step kernel]
    D --> E{finiteness flag}
    E -->|bad| F["raise; packed state unchanged"]
    E -->|ok| G{window boundary}
    G -->|no| H["commit staged key/update/decay"]
    G -->|yes| I[fit compensator]
    I --> J[CUDA MGS sketch]
    J --> K[Torch eigendecomposition and residual quantization]
    K --> L[packed checkpoint]
```

| Area | Before | After |
| --- | --- | --- |
| Decode | Replays the buffered window into a transient dense state every token, about 40 eager kernels. | One fused kernel per token; the state slice stays in registers. |
| Fit sketch | Cholesky factorization plus triangular solve, five times per fit. | CUDA modified Gram-Schmidt, five times per fit. |
| Fail closed | One host synchronization per token. | One finiteness-flag read per token; the staged record is committed only after it passes. |
| Fallback | Torch only. | Torch on CPU, `use_cuda=False`, or an unsupported shape. |
| Numerics | FP32 replay. | FP32 kernel accumulation; the output dtype is unchanged. |

On NVIDIA GB10, both CUDA launchers reduced median latency across 20 cases.
CUDA events timed 30 calls per implementation after ten warmups, alternating
launch order. On a zero-initialized 8-bit state with 64 heads, rank 4,
128 keys and 128 values per head, replaying seven records took 63.63 µs
versus 86.82 µs with Triton. The boundary launch took 73.38 versus 91.78 µs,
excluding the subsequent fit. Orthonormalizing eight sketch columns took
43.79 versus 58.61 µs. These times exclude the host finiteness check.

Measure both paths with:

```bash
python scripts/benchmark_leapquant_state.py --device cuda
python scripts/benchmark_leapquant_state.py --device cuda --backend torch
```

Pass `--bits 4` or `--bits 6` to measure the packed decode path; the script
also prints the checkpoint bytes for the selected width.

On one accelerator, with `K=V=128`, 8 heads, `window=16`, `rank=4`, 8-bit, and
model-shaped inputs:

| Step | Torch path | Fused path |
| --- | ---: | ---: |
| Dense FP32 delta-rule step | 55.9 µs | 55.3 µs |
| LeapQuant decode step | 588.3 µs | 130.8 µs |
| Compensator fit (once per window) | 979.0 µs | 489.6 µs |
| Decode / dense | 10.5x | 2.4x |

The same kernels were validated on a second accelerator family:

| Step | Torch path | Fused path |
| --- | ---: | ---: |
| Dense FP32 delta-rule step | 58.1 µs | 67.5 µs |
| LeapQuant decode step | 978.7 µs | 265.1 µs |
| Compensator fit (once per window) | 2480.8 µs | 1307.9 µs |
| Decode / dense | 16.9x | 3.9x |

The per-token kernel and record commit are about 1.5x the dense step on the
first accelerator; the once-per-window fit accounts for most of the remaining
average. The fit still uses the accelerator eigendecomposition for the small
Gram matrix, while the sketch orthonormalization is fused.

## Scratch and tensor lifetimes

`LeapQuantState` keeps only the packed checkpoint and the window buffer
between calls. The dense `[B, H, K, V]` state is transient: the Torch path
builds it in place from a single residual/checkpoint buffer, and the fused
CUDA path materializes it only at a window boundary. Before this change,
`launch_step` cached the full FP32 `next_state` in `LeapQuantState._scratch`,
so every cache layer retained a dense state-sized tensor for the lifetime of
the cache even though the boundary consumer only needed it for one call.

```mermaid
flowchart LR
    subgraph OLD["Old: retained boundary scratch"]
        A1["window boundary"] --> A2["allocate next_state<br/>[B, H, K, V] FP32"]
        A2 --> A3["quantize_ from next_state"]
        A3 --> A4["keep next_state in state._scratch"]
        A4 -.-> A5["retained per cache layer"]
    end
    subgraph NEW["New: boundary-local scratch"]
        B1["window boundary"] --> B2["allocate next_state<br/>[B, H, K, V] FP32"]
        B2 --> B3["quantize_ from next_state"]
        B3 --> B4["release next_state when step returns"]
        B4 -.-> B5["only bounded staging scratch retained"]
    end
```

The window-boundary compensator fit now decomposes the normalized small Gram
matrix with SVD instead of batched `eigh`, avoiding the large cuSOLVER
workspace on NVIDIA GPUs, and the boundary decode path consumes its transient
`next_state` in place instead of allocating a second full FP32 residual plane.
The public `quantize_` method still leaves its source tensor untouched. The
old/new diagrams, peak measurements, and regression references are in
[LeapQuant boundary fit and residual scratch](kernel-scratch-lifecycle.md#leapquant-boundary-fit-and-residual-scratch).

The other transient reductions are:

- `quantize_` writes the residual, normalization, rounding, and clamping into
  one reused FP32 buffer; the CUDA key scale uses a fused L1 norm and the value
  scale uses an infinity-norm reduction instead of full-size `abs()` copies.
- `dequantize` and the Torch `step`/`_replay_window` path update the residual
  and dense state in place, avoiding two extra `[B, H, K, V]` FP32
  temporaries per step.
- `_pack_codes` and `_unpack_codes` work in `uint8`/`int8` views instead of
  materializing `int16` stacks and then casting.
- `_check_finite` checks inputs in bounded chunks above 8 MiB of FP32 state
  instead of asking `torch.isfinite` for a full-tensor boolean workspace.
- `prefill` writes token outputs into one preallocated `[B, T, H, V]` tensor
  instead of retaining a Python list and then allocating a second tensor with
  `torch.stack`.

The fused kernel no longer stores its unused per-token update vector to a
global buffer; the staged key and rounded update remain the only per-token
records it writes.

Measured with `scripts/benchmark_leapquant_memory.py` on an idle RTX 5090,
torch 2.15.0+cu132, Triton 3.9.0. Values are MiB above the pre-call
`torch.cuda.memory_allocated()` baseline; `8x16x128x128` has an 8 MiB FP32
state, and `1x8x128x128` has a 0.5 MiB state. Small-state peaks are dominated
by the ~8 MiB cuBLAS/cuSOLVER workspace floor, which is why their totals are
unchanged even though the retained bytes and large-state peaks drop.

| Operation | Shape (B x H x K x V) | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| `quantize_` peak | 8x16x128x128 | 40.379 | 36.695 | -3.684 |
| `dequantize` / `materialize` peak | 8x16x128x128 | 24.000 | 16.625 | -7.375 |
| Torch `step` peak | 8x16x128x128 | 32.000 | 16.625 | -15.375 |
| Triton boundary `step` peak | 8x16x128x128 | 48.438 | 44.753 | -3.685 |
| Triton scratch retained after boundary | 8x16x128x128 | 8.062 | 0.062 | -8.000 |
| `quantize_` peak | 4x16x128x128 | 20.191 | 18.350 | -1.841 |
| Torch `step` peak | 4x16x128x128 | 16.000 | 12.375 | -3.625 |
| Triton boundary `step` peak | 4x16x128x128 | 24.219 | 22.377 | -1.842 |
| Triton scratch retained after boundary | 4x16x128x128 | 4.031 | 0.031 | -4.000 |
| `prefill` (T=512) peak | 1x8x128x128 | 11.899 | 11.403 | -0.496 |

The latency probe uses the same shapes. Alternating before/after runs on an
idle device kept every path inside run-to-run noise; the median timings below
are representative of the paired runs.

| Operation | Shape (B x H x K x V) | Before | After |
| --- | --- | ---: | ---: |
| `quantize_` | 4x16x128x128 | 932.7 µs | 916.5 µs |
| `dequantize` | 4x16x128x128 | 61.0 µs | 56.8 µs |
| `materialize` | 4x16x128x128 | 62.8 µs | 58.4 µs |
| Triton boundary `step` | 4x16x128x128 | 990.3 µs | 997.3 µs |
| Triton steady `step` | 4x16x128x128 | 73.3 µs | 73.0 µs |
| Torch 16-token cycle | 4x16x128x128 | 8.71–8.82 ms | 8.50–8.67 ms |
| Triton 16-token cycle | 4x16x128x128 | 2.03–2.09 ms | 2.03–2.08 ms |

Reproduce the peak-memory and latency probe with:

```bash
python scripts/benchmark_leapquant_memory.py --device cuda
```
