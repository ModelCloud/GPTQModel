# TurboQuant KV-cache quantization

[Documentation index](README.md) · [Project overview](../README.md)

TurboQuant is an opt-in runtime quantizer for the key/value cache of standard
softmax attention. It is **not** a weight format: model weights, checkpoints,
and `quant_method` are unchanged. It is the softmax-attention counterpart to
[LeapQuant](leapquant.md), which quantizes the fixed-size recurrent state of
delta-rule linear attention. The two policies cover different state; stacking
both on one cache is not implemented yet.

Reference: *TurboQuant: Online Vector Quantization with Near-optimal Distortion
Rate*, Amir Zandieh, Majid Daliri, Majid Hadian and Vahab Mirrokni,
[arXiv:2504.19874](https://arxiv.org/abs/2504.19874) (ICLR 2026). The
implementation is clean-room from the paper's algorithms and distortion
analysis; no code, comments or identifiers were copied from public
implementations.

## Why the KV cache

A decoder stores one key and one value vector per layer, KV head and token.
That cache grows linearly with context, while the weight payload is fixed.
Weight-only quantization therefore does not reduce the long-context memory
traffic, and the cache is often the dominant allocation at 8K and beyond.

The paper's two constructions are used here:

1. **TurboQuant-mse (values).** Rotate each unit vector with a randomized
   orthogonal transform, quantize every coordinate with a Lloyd-Max codebook
   fitted to the Beta distribution of a random point on the unit sphere, and
   store the vector norm.
2. **TurboQuant-prod (keys).** Apply the same MSE stage with `bits.key - 1`
   bits, then sketch the residual with a one-bit QJL transform. The residual
   norm is stored and the sketch is replayed at readout to reduce the
   inner-product bias of the MSE stage.

The implementation rotates with a randomized Walsh-Hadamard transform instead
of the paper's dense Gaussian matrix. The `1 / sqrt(d)` scale makes the
rotation orthogonal. The QJL sketch uses independently signed, unnormalized
Hadamard rows with the paper's Gaussian replay coefficient. The Hadamard
approximation has direction-dependent bias, so the paper's unbiasedness
guarantee applies to its Gaussian sketch.

### Frozen per-channel key mean

Attention-bias models add a large per-channel constant to every key. Qwen2 and
Qwen2.5, for example, keep the bias in `q_proj`, `k_proj` and `v_proj`. After
the random rotation that constant is a fixed direction, not a coordinate
distribution centered at zero, so the symmetric codebook is systematically
offset. The cache removes a frozen key mean before packing and adds the same
mean back at readout:

1. The first non-empty prefill chunk computes `mu_k` as the mean over its
   tokens, with one vector per batch item and KV head, and stores it as FP32.
2. The estimate is frozen. Every later chunk subtracts the same `mu_k`, and
   only the residual is packed. Large residual vectors are scaled by ½ to
   leave headroom for FP32 arithmetic. The sign of the stored key RMS
   records that scale.
3. `materialize()` adds `mu_k` in the residual's units before returning to
   the original units and clamping to the cache dtype.

Because the same `mu_k` is added to every key of the cache, it is constant
across the softmax denominator and cancels in exact arithmetic. Centering is
therefore safe for bias-free models too; it only changes which part of the key
the quantizer has to represent. When the first chunk is shorter than
`center_min_tokens`, centering is disabled for that cache so a noisy estimate
from a very short prefill cannot be frozen in.

```mermaid
flowchart LR
    A["first key chunk"] --> B{"length >= center_min_tokens"}
    B -->|yes| C["mu_k = token mean<br/>FP32, frozen"]
    B -->|no| D["centering disabled"]
    C --> E["subtract the mean<br/>rescale large residuals"]
    D --> F
    E --> F["rotate, quantize, pack"]
    F --> G["materialize"]
    G --> H["restore the mean<br/>undo residual scaling"]
    H --> I["dtype clamp and attention"]
```

## Usage

```python
from gptqmodel import GPTQModel, KVBitsConfig, KVCacheConfig, TurboQuantConfig

model = GPTQModel.load(
    src="meta-llama/Llama-3.1-8B-Instruct",
    kv=KVCacheConfig(quantization=TurboQuantConfig(bits=KVBitsConfig(4, 3))),
)
out = model.generate("...", max_new_tokens=128)
```

The option is off by default. It can be enabled or disabled after loading, but
the policy must be set before a cache is created; a cache keeps the policy it
was built with.

```python
model.configure_kv(KVCacheConfig(quantization=TurboQuantConfig()))
model.configure_kv(None)  # use the dense cache for new generations
```

| Field | Default | Meaning |
| --- | --- | --- |
| `bits.key` | `4` | Total key budget. With `use_qjl` the MSE stage gets `bits.key - 1` bits and the residual sketch gets one bit. |
| `bits.value` | `4` | Value MSE budget. |
| `use_qjl` | `True` | Use TurboQuant-prod for keys. `False` uses the plain MSE quantizer for both sides. |
| `seed` | `0` | Seed for the Hadamard sign patterns. The codebook is deterministic. |
| `codebook` | `beta` | `beta` is the paper's coordinate density; `gaussian` is an ablation. |
| `center_keys` | `True` | Subtract a frozen per-channel key mean before packing and add it back at readout. |
| `center_min_tokens` | `16` | Shortest first chunk that may estimate `mu_k`; a shorter chunk disables centering for that cache. |

`bits.key` and `bits.value` are in `{2, 3, 4}`. The uniform average is
`(bits.key + bits.value) / 2`: `4/3` is the 3.5-bit point and `3/2` is the
2.5-bit point used in the paper's generation experiments. The paper's
3.5-bit and 2.5-bit runs additionally split outlier channels into a higher-bit
group; this phase uses uniform per-vector bits, so the average is the same but
the per-channel allocation is not.

## Supported ports

The cache replaces every full-attention `DynamicLayer` of a package
`runtime.cache.DynamicCache` (which also accepts framework cache instances
through its compatibility metaclass). A port is supported when it uses that
dynamic cache for softmax attention and its attention head dimension is a power
of two of at least 8.

| Family | Status |
| --- | --- |
| Llama 3.1 / 3.2 | Supported; used for the end-to-end scores below |
| Qwen2.5 | Supported; the frozen key mean removes the attention-bias offset before packing |
| Qwen3 and other ports with full-attention `DynamicCache` layers | Supported by the same cache contract |
| Sliding-window, chunked or hybrid attention | Rejected before the first forward |
| MLA, compressed or indexed attention | Rejected before the first forward |
| Linear-attention recurrent state | Not this cache; use [LeapQuant](leapquant.md) |
| Encoder-decoder models | Rejected |
| Static cache, `torch.compile` static cache, assistant decoding, prompt-lookup decoding | Rejected |

## Flow

`GPTQModel.generate()` checks the cache policy using the call's keywords,
the supplied generation config, and then the model's generation defaults.
When caching is enabled, a caller-provided cache must be a
`TurboQuantDynamicCache` with the same policy.

```mermaid
flowchart TD
    A["GPTQModel.generate"] --> B{"kv set"}
    B -->|no| C["model.generate with caller kwargs"]
    B -->|yes| K{"effective use_cache"}
    K -->|false| C
    K -->|enabled| D{"supported generation options"}
    D -->|no| E["raise ValueError"]
    D -->|yes| F{"cache supplied"}
    F -->|no| G["build TurboQuantDynamicCache"]
    F -->|yes| H{"TurboQuantDynamicCache with matching policy"}
    H -->|no| E
    H -->|yes| I["keep caller cache"]
    G --> L["consume dynamic selector if set"]
    I --> L
    L --> J["model.generate"]
```

Each cache layer appends packed chunks and materializes the current dense K/V
for the attention call. Each update previously left a new chunk for readout to
concatenate. The new chunk now absorbs adjacent packed suffix chunks of the
same or smaller size. A singleton can go directly to reconstruction. The
dense materialization is transient and the packed
chunks hold the persistent KV data. An update to a cache layer commits its
new chunk and length after successful readout. Peak transient attention memory
includes one layer's dense reconstruction, so the forward peak drops with the
packed cache: at 8K context the measured forward delta was 3100 MiB dense
versus 2320 MiB at 4/3, matching the 1024 to 244 MiB cache difference.

```mermaid
flowchart LR
    A["key/value update"] --> M{"center_keys and first chunk long enough"}
    M -->|yes| N["keys: subtract frozen mu_k"]
    M -->|no| B["normalize by vector norm"]
    N --> B
    B --> C["Hadamard rotation"]
    C --> D{"keys and use_qjl"}
    D -->|yes| E["b-bit MSE indices<br/>plus one-bit QJL sketch"]
    D -->|no| F["b-bit MSE indices"]
    E --> G["packed chunks<br/>indices, norms, sketch"]
    F --> G
    G --> P["combine adjacent packed chunks by length"]
    P --> H["materialize on attention call"]
    H --> I["Reconstruct keys in FP32"]
    I --> J["Restore centering if enabled"]
    J --> K["Clamp and cast keys to cache dtype"]
    K --> L["Unpack and reconstruct values"]
    L --> O["Clamp and cast values for attention"]
```

### Before and after

| Area | Before | After (`kv` set) |
| --- | --- | --- |
| Generation cache | Transformers builds a dense `DynamicCache`. | `GPTQModel.generate()` builds or reuses a `TurboQuantDynamicCache` and consumes an explicit `dynamic` selector. |
| Persistent cache | Dense FP16/BF16 keys and values. | Packed code indices, FP32 vector RMS values, an FP32 frozen key mean, and optional QJL residuals. |
| Attention read | Reads the dense cache directly. | Materializes the current dense K/V from the packed chunks, then runs the same attention kernel. |
| Key distribution | Raw keys, including any attention bias. | Keys minus a frozen per-channel mean; the mean is restored at readout. |
| Prefill and decode | One dense path. | Both paths quantize every appended token, including generated tokens. |
| Default | Dense cache. | Unchanged when `kv=None`. |

### Readout scratch

| Temporary QJL storage | Before | After |
| --- | --- | --- |
| Expanded byte sketch | Held through key reconstruction | Released after conversion to FP32 |

```mermaid
flowchart LR
    A["TurboQuantLayer.materialize"] --> B["_unpack_qjl"]
    B --> C["_dequantize_prod copies signs to FP32"]
    C --> D["Release byte sketch"]
    D --> E["_qjl_inverse allocates butterfly scratch"]
```

The packed sketch remains in the cache. Releasing its temporary expansion
saves one byte per key coordinate during the inverse transform.

| TurboQuant replay | Before | After |
| --- | --- | --- |
| CUDA key and value indices | INT64 with advanced indexing | INT32 with `index_select` |
| Other devices | INT64 | INT64 |

```mermaid
flowchart TD
    A["TurboQuantLayer.materialize"] --> B{"CUDA tensor"}
    B -->|Yes| C["_unpack_codes with INT32 words"]
    B -->|No| D["_unpack_codes with INT64 words"]
    C --> E["Gather centroids with index_select"]
    D --> F["Gather by advanced indexing"]
    E --> G["Release indices before inverse rotation"]
    F --> G
```

Eight codes of one to four bits fit in a 32-bit word. The mask after
each right shift removes sign extension, including for words with bit 31
set. Packed cache bytes and FP32 reconstruction are unchanged.

| During value unpacking | Previous readout | Current readout |
| --- | --- | --- |
| Live dense keys | FP32 until values were ready | Final cache dtype |

For FP16 and BF16, `TurboQuantLayer.materialize` releases two bytes per key
coordinate before gathering value centroids. FP32 readout keeps its original
precision. If materialization fails during an update, the layer rolls back
the append.

## Storage

For one head and one token, with `head_dim=128`, the packed payload is:

| Component | 4/4 bits | 4/3 bits | 3/2 bits |
| --- | ---: | ---: | ---: |
| Key MSE codes | 48 B | 48 B | 32 B |
| Key RMS | 4 B | 4 B | 4 B |
| Key residual norm | 2 B | 2 B | 2 B |
| Key QJL sketch | 16 B | 16 B | 16 B |
| Value codes | 64 B | 48 B | 32 B |
| Value RMS | 4 B | 4 B | 4 B |
| **Total** | **138 B** | **122 B** | **90 B** |
| Dense FP16 total | 512 B | 512 B | 512 B |
| Compression | 3.71x | 4.20x | 5.69x |

`storage_bytes()` counts packed chunks and excludes shared codebook and sign
tensors. RMS scales retain the FP32 exponent range while staying within the
input vector's magnitude range. They rescale the decoded vector before
rounding to the cache dtype. QJL stores an FP16 residual norm and one packed
bit per component. Setting `use_qjl=False` assigns the full key bit budget
to MSE and omits both residual fields.

Centering adds one FP32 vector per batch item and KV head:
`kv_heads * head_dim * 4` bytes per layer, about 4 KiB for 8 KV heads and
`head_dim=128`. `storage_bytes()` includes it.

For Llama-3.1-8B at 2K/4K/8K context the packed payload is 69/138/276 MiB
at 4/4, 61/122/244 MiB at 4/3, and 45/90/180 MiB at 3/2.

## Constraints

The implementation fails closed instead of silently degrading:

- Use a decoder-only softmax-attention model with a power-of-two `head_dim`
  of at least 8.
- Sliding-window, chunked, hybrid, MLA, compressed and indexed attention
  layers are rejected when the cache is built.
- Static and compiled caches are rejected. Pass `compile=CompileConfig(enabled=False)` or
  leave compilation off.
- Assistant decoding, prompt lookup, early-exit decoding, multi-token
  prediction and custom generation callbacks are rejected.
- A caller-provided `cache` must be a `TurboQuantDynamicCache`.
  Select TurboQuant through `kv=KVCacheConfig(quantization=TurboQuantConfig())`.
- `crop`/rollback, offloading and starting from prepopulated dense cache
  data are rejected. Beam reorder, batch selection and explicit batch repeats
  work on packed data.
- `use_cache=False` skips TurboQuant cache creation.
- Keys and values use matching shapes, devices and FP16, BF16 or FP32 dtypes.
  Readout saturates finite values within the output dtype's finite range;
  non-finite inputs propagate instead of being clamped to finite values.
- Key-mean centering is on by default and is frozen from the first non-empty
  chunk. A first chunk shorter than `center_min_tokens` disables it for that
  cache. Beam reorder, batch selection and batch repeats move the frozen mean
  with the packed chunks.
- TurboQuant and LeapQuant cannot be enabled together yet; a load or toggle
  that asks for both raises.
- Training and autograd are not supported.

## Validation

```bash
python -m pytest tests/test_turboquant.py tests/test_turboquant_gpu.py \
    tests/models/test_turboquant_kv_cache.py -q
```

`test_turboquant.py` compares the codebook with the paper's closed forms and
an independent quadrature fixed point, checks the Hadamard butterfly against a
dense matrix, round-trips every supported code width, verifies the MSE
nearest-centroid decision and the QJL inner-product bias, and exercises cache
prefill/decode/batch/reorder/reset transitions and every rejection path. It
also checks that centering reduces the reconstruction error of keys with a
large per-channel offset, that the mean is frozen after the first chunk, that
a short first chunk falls back to no centering, that finite keys stay finite
near the dtype range, that non-finite keys are not clamped to finite values,
and that rollback restores the previous mean.
`test_turboquant_gpu.py` requires a CUDA or ROCm device and compares the packed
codes and reconstruction with the CPU cache. The model test loads a tiny
Llama port through `GPTQModel.load` and checks dense/quantized logits and
greedy generation, including a tiny port with `attention_bias=True`.

The cache primitives (`torch.bucketize`, bitwise packers, the
`cumulative_trapezoid`/`trapezoid`/`searchsorted` codebook solver and the
Hadamard butterfly) were probed under `PYTHON_GIL=0`; see
`pytorch_gil_0_compat.md`. A cache object owns mutable chunks and must belong
to one generation stream, like the dense `DynamicCache`.

The end-to-end benchmark keeps the weights dense and changes only the cache
policy:

```bash
python scripts/benchmark_turboquant_kv.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --configs dense,tq-4/4,tq-4/3,tq-3/2
```

The following WikiText-2 perplexities were measured with the initial FP16
norm layout. The run used 32768 input tokens in 16 × 2048 windows and FP16
Llama-3.1-8B-Instruct weights. Prefill PPL uses a fresh cache per window.
Decode PPL scores 64 continuation tokens after a 2048-token prompt.

| Config | Prefill PPL | Decode PPL |
| --- | ---: | ---: |
| dense | 7.4254 | 14.0382 |
| tq-4/4 | 7.6285 | 14.8193 |
| tq-4/3 | 7.7093 | 15.0497 |
| tq-3/2 | 8.8032 | 17.0343 |

The same run on a second accelerator family.

| Config | Prefill PPL | Decode PPL |
| --- | ---: | ---: |
| dense | 7.4254 | 14.0372 |
| tq-4/4 | 7.6349 | 15.0371 |
| tq-4/3 | 7.7050 | 14.7953 |
| tq-3/2 | 8.7814 | 17.9974 |

Key-quantizer ablation on the same protocol: MSE-only keys (`use_qjl=False`)
score 7.5245 at 4/4 and 7.6058 at 4/3, versus 7.6361 and 7.7089 for prod. On
Qwen2.5-0.5B the order reverses (prod 164 versus MSE 398 at 4/4), which matches
the paper's own observation that prod wins at lower bit ratios. The default
stays on prod; a per-model selection policy is not part of this phase.

Models with an attention bias need the frozen key mean. The Qwen2 port sets
`bias=True` on the q/k/v projections, so the key carries a per-channel
constant offset that the rotation cannot spread and the symmetric codebook no
longer matches the coordinate distribution. On Qwen2.5-0.5B, 4/4 over
16 x 512-token windows measured dense 22.44, 347.14 without centering, and
55.00 with centering on the default prod key quantizer; MSE-only keys
(`use_qjl=False`) reached 33.08. On the 32K protocol the same 4/4
configurations moved from 253.93 to 33.74 (prod) and from 154.90 to 20.27
(MSE), against dense 13.77. The remaining gap for prod is the key-quantizer
choice, not the mean. Llama-3.1-8B 4/3 stayed within measurement error:
7.4254 dense, 7.7089 without centering, and 7.7113 with centering. Use the
current benchmark to measure throughput with prefill and decode synchronized
at the timer boundaries.

```bibtex
@inproceedings{zandieh2026turboquant,
  title     = {TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author    = {Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2504.19874},
  archivePrefix = {arXiv}
}
```

## SealKV

Select SealKV for native full-attention generation with the same runtime
`kv` option. Keys and values independently accept 2, 3, or 4 payload
bits per coordinate. Existing checkpoints require no conversion.

```python
from gptqmodel import GPTQModel, KVBitsConfig, KVCacheConfig, SealKVConfig

model = GPTQModel.load(src=model_path, kv=KVCacheConfig(quantization=SealKVConfig(bits=KVBitsConfig(4, 2))))
output = model.generate("Describe the scene.", max_new_tokens=32)
```

To try the calibration-free shared CPTC tables, select a codebook when
creating the cache.

```python
k2v2 = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2")
k3v2 = SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3")
```

The preset supplies the same 1,024-entry lookup table to both key and value
encoding and decoding. The bit widths control the packed payload independently
of the table. Stock `cptc` is the default. See the
[SealKV configuration reference](sealkv-k2v2-research.md#shared-tables-in-the-runtime) for the `balance`, `two_direction_fit`, and `dynamic` fields and the measured Qwen module-selection patterns.

On MLX, `SealKVConfig.value_contrast_rate2()` selects the key-only two-direction fit. Pass `value_scales="per-token"` or `value_scales="four-token"` to fit value scales as well. Both presets improved all 60 comparisons against the key-only fit on Qwen4-35B-A3B layers 3 and 7, using the existing K2V2 layout. On CUDA, `value_scales="per-token"` replaces each value row's variance-derived scale with a least-squares fit to its encoded codebook row; the payload, means and steps stay bit-identical, and the key-side fit and `four-token` variant remain MLX-only. [Value-scale presets and Qwen4 results](sealkv-k2v2-research.md#value-scale-presets)

The cache protects the first 128 tokens and a recent window
of up to 256 tokens in the input dtype. It seals the middle in 16-token blocks.
Block means, per-token scales and protected tokens add to the payload size.
On NVIDIA SM80+ GPUs with Triton, head widths of 8 through 256 (powers of two)
use CUDA kernels for Viterbi encoding and packed row replay. Other supported
configurations use the PyTorch codec. On Apple Silicon, an MPS cache uses the
MLX/Metal codec: the Viterbi encode runs on MLX and replay is a single fused
Metal kernel that unpacks the codes, applies the block mean and token scale,
and performs the signed Walsh-Hadamard rotation. Encoding matches the Torch
codec bit-for-bit; replay matches within `2.4e-7`. With `backend="mlx"`, the
same `kv=KVCacheConfig(quantization=SealKVConfig(...))` option installs `SealKVMlxCache` into `mlx_lm`
generation; the cache keeps the sink, packed blocks and dense tail, and
materializes keys and values for the stock attention path. See
[MLX runtime](mlx-runtime.md#sealkv-codec-on-metal).

Native Llama and Qwen3 use fused packed attention for single-token CUDA decode
with eager or SDPA attention. Each tile reads sealed codes, means and scales
directly, then combines its attention result with the dense sink and recent
window using a shared softmax normalization. Grouped queries share each
decoded tile. Prefill, requests for attention weights and other model ports
use the existing attention implementation.

Eligible batch-one grouped decode writes the next dense tail from the split
attention kernel when appending the token leaves the tail within its window.
The layer publishes the new tail after dispatch. On CUDA with multiple
sequences, a non-sealing append reserves a dense tail up to the configured
window. The grouped attention kernel writes the new token directly into
that reserve. Other non-sealing updates copy their incoming slices into
unused slots. Earlier appends concatenated and copied the live tail on
each step. The layer continues to publish the logical length after
successful dispatch, and beam reordering discards the reserved storage.

```mermaid
flowchart TD
    A[SealKVLayer._decode_attn] --> B{Eligible non-sealing grouped step?}
    B -- Yes --> C[Reuse reserved tail or allocate the batch-one destination]
    B -- No --> Q{Batched CUDA append fits window?}
    Q -- Yes --> R[Reserve bounded tail and copy the incoming slice]
    Q -- No --> D[SealKVLayer._stage and _stage_arena]
    C --> E[Split attention with inline append]
    R --> S[Split attention over the staged tail]
    D --> S
    E --> F{Dispatch succeeds?}
    S --> F
    F -- Yes --> G[Publish cache update and advance sequence length]
    F -- No --> H[Propagate failure without publishing new tail]
```

Run the attention-only comparison against PyTorch BF16 SDPA with
`python scripts/benchmark_sealkv_attention.py --batch 1 8 --context 16384 65536`.
The benchmark uses the Qwen3-8B attention geometry and identical cached values
for both paths and includes K4V2 when both 2 and 4 are selected. Pass
`--all-pairs` to benchmark every combination of selected widths,
`--strip 1 2 4 8` to compare split sizes at each batch and context, or
`--cuda-graph` to measure replay latency.
Model layers and cache updates are outside this attention timing. Run
`python scripts/benchmark_sealkv_attention.py --seal-latency --batch 1 8 --bits 2 4`
to time cache append and arena staging on steps with and without sealing.
Use `--decode-step` to time one decode step that appends to the dense tail
without sealing a new block. Use `--prefill-seal` to time packed-cache
construction for an initial prompt. Use `--materialize` to time reconstruction
of a packed cache for dense attention, both after prefill and with an
initialized packed arena.

CUDA replay writes groups of blocks directly into the dense output. It can
read existing arena storage and consecutive prefill group views. For up to
three separate blocks, one paired launch reads each block as a distinct group.
Contiguous fields use views, and only strided fields need a copy. Larger
fragmented groups are stacked to limit per-record launch preparation.

```mermaid
flowchart TD
    A[SealKVLayer._materialize_cuda] --> B[Allocate dense destination and copy sink and tail]
    B --> C{Packed source}
    C --> D[Existing arena prefix]
    C --> E[Consecutive prefill group views]
    C --> F[Stack four or more separate blocks]
    C --> H[View up to three separate blocks as individual groups]
    H --> G
    D --> G[replay writes directly into dense output]
    E --> G
    F --> G
```

CUDA prefill groups complete 16-token blocks per `_seal` call. The group
limit ranges from eight to 32 blocks based on the number of batch and head
rows per block. Each block keeps its own mean and scale and is appended as an
individual packed record. The CPU and non-CUDA paths seal one block at a time. A
single complete block uses that same path on CUDA. The sink and remaining
window stay dense.

```mermaid
flowchart LR
    Stage["SealKVLayer._stage"] --> Divide["Copy sink and find complete blocks"]
    Divide --> Groups["Group up to 32 CUDA blocks"]
    Groups --> Seal["_seal emits independent block payloads"]
    Seal --> Append["Append records in token order and copy dense tail"]
```

### SealKV encode scratch and chunked staging

The CUDA trellis encoder needs one FP32 normalized plane and one `uint8`
backtrace plane per launch. Previously, every distinct trace width and pairing
kept its own buffers: a K4V2 prefill held a 16 MiB key backtrace, a 16 MiB
value backtrace, and separate normalized planes at the same time, for 35 MiB
retained. The rotation pointer cache also kept strong references to the key
and value operands passed to `rotate_pair_for_sealing_stacked`, so grouped
prefill pinned a contiguous copy per layer until the next seal. A chunked
prefill additionally concatenated the full dense tail with all incoming rows
before sealing any block.

A previous pass kept one flat normalized plane and one flat backtrace plane
per `(device, stream, head width, dtype)` instead of one pair per trace shape.
Key and value calls, and 2-, 3- and 4-bit trace shapes, take non-overlapping
views of those planes in launch order. The rotation pointer cache keeps the
current staging call's operands only while `_stage` runs and clears that slot
before returning; steady decode only reuses the layer-owned dense tail
storage. Chunked staging reads complete blocks directly from the dense tail
and incoming rows, assembles only the one block that crosses the tail
boundary, and copies the bounded new tail.

| Qwen3-8B layer, batch 1, 8 KV heads, dim 128, K4V2 | Before | After |
| --- | ---: | ---: |
| Retained encode scratch | 35.00 MiB | 18.00 MiB |
| Initial 8,192-token prefill peak | 54.95 MiB | 38.51 MiB |
| Initial 8,192-token prefill retained | 43.82 MiB | 24.89 MiB |
| 8,192-token chunk after 384-token prefix, `_stage` peak | 54.92 MiB | 21.29 MiB |
| Eight layers after 1,024-token prefill, inputs released | 69.66 MiB | 33.22 MiB |
| Steady decode seal median, K2V2 | 0.1268 ms | 0.1271 ms |
| Decode attention at 8,192 context, K4V2 | 0.0531 ms | 0.0523 ms |

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132, Triton 3.9.0) over four
alternating rounds. Reproduce with
`python scripts/benchmark_sealkv_memory.py --tokens 8192 --kb 4 --vb 2 --layers 8 --repeats 21`,
`python scripts/benchmark_sealkv_attention.py --seal-latency --batch 1 --bits 2 --repeats 41`,
and `python scripts/benchmark_sealkv_attention.py --decode-step --batch 1 --context 8192 --bits 4 2`.

```mermaid
flowchart TD
    subgraph OLD["Before: one scratch entry per trace shape"]
        K1["_seal key K4"] --> C1["key scratch<br/>16 MiB backtrace plus 2 MiB normalized"]
        V1["_seal value V2"] --> C2["value scratch<br/>16 MiB backtrace plus 1 MiB normalized"]
        R1["rotate_pair_for_sealing_stacked"] --> P1["_encode_ptrs slot 4<br/>pins key and value operands"]
    end
    subgraph NEW["After: one flat pair per device, stream and width"]
        K2["_seal key K4"] --> C3["_encode_scratch<br/>one normalized plane and one backtrace plane"]
        V2["_seal value V2"] --> C3
        C3 --> V3["cached views per rows and trace shape"]
        R2["rotate_pair_for_sealing_stacked"] --> P2["pointer cache cleared<br/>when _stage returns"]
    end
```

```mermaid
flowchart TD
    subgraph OLD2["Before: full cache concatenation"]
        A1["_stage pops dense tail"] --> B1["torch.cat of tail and incoming rows"]
        B1 --> C1["slice 16-token block groups"]
        C1 --> D1["_seal copies each group to contiguous"]
    end
    subgraph NEW2["After: direct segmented sealing"]
        A2["_stage pops dense tail"] --> B2["_stage_seal_split"]
        B2 --> C2["seal complete tail-only blocks"]
        B2 --> D2["assemble only the boundary block"]
        B2 --> E2["seal incoming-only blocks"]
        C2 --> F2["bounded new tail"]
        D2 --> F2
        E2 --> F2
    end
```

#### SealKV persistent encode and grouped rotation

The shared planes above were still sized by the rows in one batch, and grouped
prefill rotation first materialized contiguous key and value copies. The CUDA
encoder now launches a persistent grid of at most 16 programs per SM, capped
by a 16 MiB backtrace budget. Each program walks rows in a grid-stride loop and
reuses one backtrace slice, so the backtrace plane follows the program count
instead of the row count. When no least-squares value fit follows the encode,
the normalized plane is also per-program; fit-scale calls keep the row-indexed
plane. Growing a plane releases the old allocation before allocating the
replacement, and encode pointer caches store non-scratch tensor identities plus
a global scratch generation so a layer never pins a replaced plane.

Grouped prefill rotation now reads the `[count, batch, head, token, dim]` view
through strides instead of copying it to contiguous storage, and `_seal` splits
a group only when its FP32 rotation staging would exceed 8 MiB. Dense
materialization fills one preallocated destination instead of concatenating
every decoded chunk. Packed payloads, means, steps and scales remain bitwise
identical to the previous per-name encoder.

| Qwen3-8B layer, batch 1, 8 KV heads, dim 128, K4V2 | Before | After |
| --- | ---: | ---: |
| Retained encode scratch | 18.00 MiB | 17.00 MiB |
| Initial 8,192-token prefill peak | 38.51 MiB | 30.86 MiB |
| Initial 8,192-token prefill retained | 24.89 MiB | 23.89 MiB |
| 8,192-token chunk after 384-token prefix, `_stage` peak | 21.29 MiB | 14.63 MiB |
| Prefill stage median | 5.28 ms | 5.10 ms |
| Chunked stage median | 5.51 ms | 5.31 ms |
| 144-step decode loop peak, including periodic seal | 9.53 MiB | 9.53 MiB |
| Decode step median | 0.038 ms | 0.037 ms |
| CPU dense materialize peak, 2,048 blocks | 50.12 MiB | 33.78 MiB |

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132, Triton 3.9.0) over three
alternating runs; reproduce with
`python scripts/benchmark_sealkv_memory.py --tokens 8192 --kb 4 --vb 2 --layers 8 --repeats 9`.
The mechanism diagrams and invariants live in
[SealKV encode scratch](kernel-scratch-lifecycle.md#sealkv-encode-scratch).

#### SealKV arena growth and batch transforms

When the first arena needs spare slots, a complete prefill group can grow one
field at a time. Each detached field keeps the packed prefix and gains capacity
without changing the original block shapes. The cache drops saved kernel
pointers before resizing. Sliced, shared, non-resizable or incompatible
inference storage uses a separate allocation.

```mermaid
flowchart TD
    A[First packed arena] --> B{One complete prefill group?}
    B -->|No| C[Copy into a new arena]
    B -->|Yes| D{Spare slots needed?}
    D -->|No| E[Reuse group directly]
    D -->|Yes| F{Independent fields safe to resize?}
    F -->|No| C
    F -->|Yes| G[Clear pointers and grow each field]
    G --> H[Publish arena block views]
    C --> H
    E --> H
```

Long decode caches grow their arena at capacity boundaries, beam batch changes
reorder or repeat packed records, and large unequal-width prefills rotate keys
and values separately when they cannot use the paired encoder. Arena growth now
resizes one field at a time instead of overlapping a complete replacement
arena; reorder and repeat write directly into the final packed allocation
instead of a merged staging tensor; and large `_seal_block` calls outside the
paired-encoder limit stage one FP32 rotated operand at a time. Packed payloads,
means, steps and scales remain bitwise identical.

| Qwen3-8B layer, batch 1, 8 KV heads, dim 128, K4V2 | Before | After |
| --- | ---: | ---: |
| Initial 8,192-token prefill peak | 30.86 MiB | 26.61 MiB |
| Chunked prefill `_stage` peak | 14.63 MiB | 10.38 MiB |
| Arena growth peak | 7.40 MiB | 4.38 MiB |
| Batch repeat peak | 22.35 MiB | 15.90 MiB |
| 144-step decode loop peak, including growth | 9.53 MiB | 4.41 MiB |
| Initial prefill stage median | 5.059 ms | 5.120 ms |
| Chunked prefill stage median | 5.291 ms | 5.306 ms |
| Decode step median | 0.0379 ms | 0.0368 ms |

Measured on an idle RTX 4090 (SM89, GPU 3, torch 2.15.0+cu132, Triton 3.9.0)
over two alternating rounds; reproduce with
`python scripts/benchmark_sealkv_memory.py --tokens 8192 --kb 4 --vb 2 --layers 8 --repeats 9`.
The lifecycle diagrams and contracts live in
[SealKV arena growth and batch transforms](kernel-scratch-lifecycle.md#sealkv-arena-growth-and-batch-transforms).

The default CPTC codebook uses the published 10-bit-window coefficients and
Gaussian conditional-mean initialization. Select `codebook="1mad"` for the
QTIP variant. See the [SealKV paper](https://arxiv.org/abs/2612.02036) and
[CPTC table construction](https://arxiv.org/abs/2611.22019).

### SealKV codec tensors

Previously, each layer created a fresh rotation-sign vector and codebook in
its first update or early initialization. Identical layers held separate
copies until their cache was released.

```mermaid
flowchart LR
    A[SealKV layer initializes] --> B[Lookup by head width and device in its cache state]
    B -->|First layer for this placement| C[Construct and place codec tensors]
    C --> D[Share signs and codebook with matching layers]
    B -->|Existing entry| D
```

The owning cache releases the tensors when its state is released. Layers with
different widths or on different devices use distinct table entries.

### SealKV subnormal mean and residual storage

SealKV stores one BF16 mean step per block and one BF16 residual scale per row. The
encoder computes the 4-bit mean levels against that stored step. If a nonzero
block maximum produces an `amax / 7` step that rounds to zero in BF16, the
stored step is clamped to the smallest positive BF16 subnormal (`2^-133`)
instead of zero, so the packed levels retain the mean. An all-zero mean keeps
`step = 0` and zero levels.

The residual scale uses half the row's population standard deviation. The
[residual normalization](#sealkv-cuda-residual-scale-range) keeps the variance
in FP32 range before restoring the scale to its original units. If the
deviation is zero, a unit divisor keeps encoder inputs finite for a zero row
and the stored zero scale makes the decoded residual exactly zero.

### SealKV Torch codec seal scratch

The Torch fallback codec in `gptqmodel_torch/kv_codec.py` normalizes the
private residual plane in place during inference instead of keeping residual,
conditioned and normalized FP32 planes live together, and derives the residual
peak without an `abs()` copy. A differentiable input keeps the out-of-place
path so gradients are unchanged. `_encode` walks coordinates in reverse order
instead of flipping the batch, packs each row chunk directly into uint8 bytes,
and `_pack_codes` uses the INT32 word path on CPU as well as CUDA. The sealed
payload stays bitwise identical. The mechanism, before/after table and
measurements live in
[KV codec seal staging and paged-stream row groups](kernel-scratch-lifecycle.md#kv-codec-seal-staging-and-paged-stream-row-groups).

### SealKV update failure and retry

`SealKVLayer.update` publishes new chunks and advances the sequence length
only after staging and any dense readout succeed. A failed first ordinary
update releases the layer's initial metadata. If an update fails after a
previous commit, the previously published chunks remain available for retry.

| Failure | Previous flow | Current flow |
| --- | --- | --- |
| First seal raises after lazy initialization | Record remains initialized at zero tokens | Roll back the uncommitted initialization |
| Later update raises | Previously published chunks stay in place | Previously published chunks stay in place |

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> StagingFirst: update and lazy initialization
    StagingFirst --> Empty: staging fails and reset clears metadata
    StagingFirst --> Committed: publish chunks
    Committed --> StagingNext: update
    StagingNext --> Committed: stage and publish or retain prior commit on failure
```

### TurboQuant on Apple Silicon

With `backend="mlx"`, `kv=KVCacheConfig(quantization=TurboQuantConfig(...))` installs
`TurboQuantMlxCache` into `mlx_lm` generation. The codebooks and rotation signs
are solved once on the CPU and moved to MLX; quantization, bit packing and
readout run on Metal. The cache follows the Torch layout exactly: per-token
packed indices, FP32 vector RMS, optional frozen key centering, and the
one-bit QJL residual for keys. Materialized keys and values match the Torch
`TurboQuantLayer` within `1e-6` for 2-, 3- and 4-bit payloads, both
codebooks, QJL on/off and key centering on/off.

| Cache step | Context | Torch CPU | MLX Metal | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Append + materialize 400 tokens | 128-token prefix | 11.7 ms | **3.3 ms** | **3.5x** |
| Decode 1 token | 528 | 4.36 ms | **0.86 ms** | **5.1x** |

Measured at head width 128, 2 KV heads, 4-bit keys and values with QJL. See
[MLX runtime](mlx-runtime.md#turboquant-cache-on-metal).

### TurboQuant MLX update failure and retry

`TurboQuantMlxCache.update_and_fetch` stages the new packed chunk and any
first-chunk key-centering state, constructs the complete K/V readout, and calls
`mx.eval` on that readout. The cache publishes the chunk, token offset, centering
mean and centering flag only after evaluation succeeds. A compilation,
allocation or Metal launch failure therefore leaves the previously committed
cache available for an exact retry.

| Evaluation boundary | Previous flow | Current flow |
| --- | --- | --- |
| First update fails | Empty cache already contains a chunk and reports its tokens | Cache remains empty with no centering state |
| Later update fails | Prior chunks remain alongside an uncommitted chunk | Only prior committed chunks and offset remain |
| Caller retries | Retry appends after a phantom token | Retry stages and commits the same token once |

```mermaid
flowchart TD
    A[Committed cache state] --> B[Stage packed chunk and centering state]
    B --> C[Build materialized K and V readout]
    C --> D{Metal evaluation succeeds}
    D -->|yes| E[Commit chunk, offset and centering state]
    E --> F[Return K and V]
    D -->|no| G[Discard staged references]
    G --> A
```

### SealKV CUDA residual scale range

The CUDA, Torch and MLX codecs compute the deviation and trellis input in FP32.
They multiply each residual row by an exact power of two before computing its
variance. The gain is one for ordinary rows, `2^80` for peaks below `2^-32`,
and `2^-80` for peaks above `2^48`. This bounds the conditioned peak by
`2^48` and preserves a representable deviation
when directly squaring residual differences would underflow or overflow.
The trellis input uses the deviation in the conditioned units. The stored
BF16 scale divides half that deviation by the gain.

CUDA uses this arithmetic in the single and paired encoders for 16-token
blocks, power-of-two head widths 8 through 256, and 2-, 3- or 4-bit residual
codes. Each launch runs on the current stream. The same encoder serves
decode-time sealing and prefill chunks. The packed fields and their shapes
are shared with the Torch fallback.

```mermaid
flowchart LR
    Residual["Residual row in FP32"] --> Condition["Multiply by power-of-two gain"]
    Condition --> Std["Compute population standard deviation"]
    Std --> Trellis["Normalize conditioned row and encode"]
    Std --> Store["Restore units and store BF16 scale"]
```

### Precision for rotated grouped BF16 decode

Previously, the early query rotation rounded the query to BF16. The grouped
kernel also converted reconstructed keys, values and softmax probabilities
to BF16 before the two tensor-core reductions. This also affected the
batch-one output-only rotation path, which rotates each query inside the
split before scoring the packed tiles.

```mermaid
flowchart LR
    A[BF16 query] --> B[Rotate in FP32 before launch or inside each packed split]
    C[Packed cache] --> D[Reconstruct K and V within each tile]
    B --> E[Nearest-rounded TF32 score dot]
    D --> E
    E --> F[FP32 softmax]
    F --> G[Nearest-rounded TF32 value dot]
    D --> G
    G --> H[Merge splits and inverse-rotate in FP32]
    H --> I[Write BF16 output]
```

Grouped BF16 decode uses these wider dots when the query is rotated before
launch or the split merge applies the output rotation. For the batch-one
output-only case, each split evaluates one packed tile to keep more CTAs
available for the wider reductions. The native CUDA path requires NVIDIA
SM80 or newer, which supports
the nearest-rounding TF32 instruction. Devices outside that CUDA path continue
to use their existing Torch or Metal decode.

### SealKV quality versus BF16

GPT-QModel scored the same 1,024 next tokens at each prompt length on WikiText-2
raw test, using BF16 SmolLM2-135M weights on one NVIDIA GB10. Each batch held
eight disjoint passages with 128 teacher-forced decode steps per passage. Both
prompt lengths ended at the same positions. SealKV used the default CPTC
codebook and fused attention in every layer.

Accuracy is the fraction of predictions matching the next token in the text.
Agreement measures how often SealKV and BF16 chose the same token.
Lower perplexity and lower mean KL divergence from BF16 are better.

| Prompt tokens | Cache | Perplexity | Top-1 accuracy | BF16 agreement | KL (nats/token) | Retained KV (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | BF16 | 14.829 | 47.66% | 100.00% | 0.00000 | 112.50 |
| 512 | K2V2 | 15.060 | 46.68% | 94.73% | 0.01499 | 74.70 |
| 512 | K3V3 | 14.871 | 47.75% | 96.19% | 0.00433 | 77.51 |
| 512 | K4V2 | 14.846 | 47.95% | 96.78% | 0.00365 | 77.51 |
| 512 | K4V4 | 14.848 | 47.46% | 98.05% | 0.00199 | 80.32 |
| 2,048 | BF16 | 11.917 | 50.68% | 100.00% | 0.00000 | 382.50 |
| 2,048 | K2V2 | 12.605 | 49.71% | 91.89% | 0.03841 | 117.15 |
| 2,048 | K3V3 | 12.060 | 50.78% | 95.90% | 0.00814 | 136.84 |
| 2,048 | K4V2 | 12.049 | 50.68% | 96.19% | 0.00716 | 136.84 |
| 2,048 | K4V4 | 11.960 | 50.88% | 97.46% | 0.00307 | 156.53 |

At 2,048 prompt tokens, K4V4 increased perplexity by 0.043 and agreed with BF16
on 97.46% of predictions. K2V2 increased perplexity by 0.688 and agreed on
91.89%. Each correct prediction moves accuracy by about 0.10 percentage points
on this sample. The retained sizes above cover all 30 layers and all eight
sequences after the final decode step (640 or 2,176 cached tokens).

Reproduce with `python scripts/benchmark_sealkv_quality.py`. The measured model
snapshot was `HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.

The [K2V2 research report](sealkv-k2v2-research.md) tracks experimental codec
variants, fixed-activation quality results, and prefill and decode cost to
measure before considering a runtime change.

### KV-cache size reductions versus BF16

These are live cache-tensor sizes for **one Qwen3-8B-shaped attention layer and
one sequence** (8 KV heads, head width 128). Each measurement follows a prefill
and one decode step. Counts include the dense sink and recent window, packed
keys and values, means, scales, codebook, rotation signs and reserved packed
capacity. Model weights, the shared attention workspace and CUDA allocator
overhead are outside this metric.

| Cache | 4,096 tokens | 16,384 tokens | 65,536 tokens | Reduction at 65,536 | Compression at 65,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16.00 MiB | 64.00 MiB | 256.00 MiB | 0.00% | 1.00× |
| K2V2 | 3.74 MiB | 10.89 MiB | 39.48 MiB | 84.58% | 6.48× |
| K3V3 | 4.68 MiB | 14.82 MiB | 55.42 MiB | 78.35% | 4.62× |
| K4V2 | 4.68 MiB | 14.82 MiB | 55.42 MiB | 78.35% | 4.62× |
| K4V4 | 5.61 MiB | 18.76 MiB | 71.36 MiB | 72.13% | 3.59× |

Reproduce with `python scripts/benchmark_sealkv_attention.py --cache-size --batch 1 --context 4096 16384 65536`.
