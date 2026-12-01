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
2. **TurboQuant-prod (keys).** Apply the same MSE stage with `key_bits - 1`
   bits, then sketch the residual with a one-bit QJL transform. The residual
   norm is stored and the sketch is replayed at readout to reduce the
   inner-product bias of the MSE stage.

The implementation rotates with a randomized Walsh-Hadamard transform instead
of the paper's dense Gaussian matrix. The `1 / sqrt(d)` scale makes the
rotation orthogonal. The QJL sketch uses independently signed, unnormalized
Hadamard rows with the paper's Gaussian replay coefficient. The Hadamard
approximation has direction-dependent bias, so the paper's unbiasedness
guarantee applies to its Gaussian sketch.

## Usage

```python
from gptqmodel import GPTQModel, TurboQuantConfig

model = GPTQModel.load(
    "meta-llama/Llama-3.1-8B-Instruct",
    kv_quant=TurboQuantConfig(key_bits=4, value_bits=3),
)
out = model.generate("...", max_new_tokens=128)
```

The option is off by default. It can be enabled or disabled after loading, but
the policy must be set before a cache is created; a cache keeps the policy it
was built with.

```python
model.enable_kv_quant(TurboQuantConfig(key_bits=4, value_bits=4))
model.enable_kv_quant(None)  # use the dense cache for new generations
```

| Field | Default | Meaning |
| --- | --- | --- |
| `key_bits` | `4` | Total key budget. With `use_qjl` the MSE stage gets `key_bits - 1` bits and the residual sketch gets one bit. |
| `value_bits` | `4` | Value MSE budget. |
| `use_qjl` | `True` | Use TurboQuant-prod for keys. `False` uses the plain MSE quantizer for both sides. |
| `seed` | `0` | Seed for the Hadamard sign patterns. The codebook is deterministic. |
| `codebook` | `beta` | `beta` is the paper's coordinate density; `gaussian` is an ablation. |

`key_bits` and `value_bits` are in `{2, 3, 4}`. The uniform average is
`(key_bits + value_bits) / 2`: `4/3` is the 3.5-bit point and `3/2` is the
2.5-bit point used in the paper's generation experiments. The paper's
3.5-bit and 2.5-bit runs additionally split outlier channels into a higher-bit
group; this phase uses uniform per-vector bits, so the average is the same but
the per-channel allocation is not.

## Supported ports

The cache replaces every full-attention `DynamicLayer` of a
`transformers.cache_utils.DynamicCache`. A port is supported when it uses that
dynamic cache for softmax attention and its attention head dimension is a power
of two of at least 8.

| Family | Status |
| --- | --- |
| Llama 3.1 / 3.2 | Supported; used for the end-to-end scores below |
| Qwen2.5 | Supported; models with an attention bias are more sensitive |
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
    A["GPTQModel.generate"] --> B{"kv_quant set"}
    B -->|no| C["model.generate with caller kwargs"]
    B -->|yes| K{"effective use_cache"}
    K -->|false| C
    K -->|enabled| D{"supported generation options"}
    D -->|no| E["raise ValueError"]
    D -->|yes| F{"past_key_values supplied"}
    F -->|no| G["build TurboQuantDynamicCache"]
    F -->|yes| H{"TurboQuantDynamicCache with matching policy"}
    H -->|no| E
    H -->|yes| I["keep caller cache"]
    G --> L["consume dynamic selector if set"]
    I --> L
    L --> J["model.generate"]
```

Each cache layer appends packed chunks and materializes the current dense K/V
for the attention call. The dense materialization is transient; the packed
chunks hold the persistent KV data. An update to a cache layer commits its
new chunk and length after successful readout. Peak transient attention memory
includes one layer's dense reconstruction, so the forward peak drops with the
packed cache: at 8K context the measured forward delta was 3100 MiB dense
versus 2320 MiB at 4/3, matching the 1024 to 244 MiB cache difference.

```mermaid
flowchart LR
    A["key/value update"] --> B["normalize by vector norm"]
    B --> C["Hadamard rotation"]
    C --> D{"keys and use_qjl"}
    D -->|yes| E["b-bit MSE indices<br/>plus one-bit QJL sketch"]
    D -->|no| F["b-bit MSE indices"]
    E --> G["packed chunks<br/>indices, norms, sketch"]
    F --> G
    G --> H["materialize on attention call"]
    H --> I["inverse rotation and norm"]
```

### Before and after

| Area | Before | After (`kv_quant` set) |
| --- | --- | --- |
| Generation cache | Transformers builds a dense `DynamicCache`. | `GPTQModel.generate()` builds or reuses a `TurboQuantDynamicCache` and consumes an explicit `dynamic` selector. |
| Persistent cache | Dense FP16/BF16 keys and values. | Packed code indices, FP32 vector RMS values, and optional QJL residuals. |
| Attention read | Reads the dense cache directly. | Materializes the current dense K/V from the packed chunks, then runs the same attention kernel. |
| Prefill and decode | One dense path. | Both paths quantize every appended token, including generated tokens. |
| Default | Dense cache. | Unchanged when `kv_quant=None`. |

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

For Llama-3.1-8B at 2K/4K/8K context the packed payload is 69/138/276 MiB
at 4/4, 61/122/244 MiB at 4/3, and 45/90/180 MiB at 3/2.

## Constraints

The implementation fails closed instead of silently degrading:

- Use a decoder-only softmax-attention model with a power-of-two `head_dim`
  of at least 8.
- Sliding-window, chunked, hybrid, MLA, compressed and indexed attention
  layers are rejected when the cache is built.
- Static and compiled caches are rejected. Pass `disable_compile=True` or
  leave compilation off.
- Assistant decoding, prompt lookup, early-exit decoding, multi-token
  prediction and custom generation callbacks are rejected.
- A caller-provided `past_key_values` must be a `TurboQuantDynamicCache`.
  `cache_implementation="dynamic"` selects the TurboQuant cache when enabled.
- `crop`/rollback, offloading and starting from prepopulated dense cache
  data are rejected. Beam reorder, batch selection and explicit batch repeats
  work on packed data.
- `use_cache=False` skips TurboQuant cache creation.
- Keys and values use matching shapes, devices and FP16, BF16 or FP32 dtypes.
  Readout saturates within the output dtype's finite range.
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
prefill/decode/batch/reorder/reset transitions and every rejection path.
`test_turboquant_gpu.py` requires a CUDA or ROCm device and compares the packed
codes and reconstruction with the CPU cache. The model test loads a tiny
Llama port through `GPTQModel.load` and checks dense/quantized logits and
greedy generation.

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

Models with an attention bias are more sensitive. Qwen2.5-0.5B showed a larger
perplexity increase at 4/3. The Qwen2 port sets `bias=True` on the q/k/v
projections, so the key carries a per-channel constant offset that the rotation
cannot spread and the symmetric codebook no longer matches the coordinate
distribution. Llama has no attention bias and is unaffected. Use the current
benchmark to measure throughput with prefill and decode synchronized at the
timer boundaries.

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
