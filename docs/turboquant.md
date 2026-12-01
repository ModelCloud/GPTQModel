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
   norm is stored and the sketch is replayed at readout, which removes the
   inner-product bias of the MSE stage.

The implementation rotates with a randomized Walsh-Hadamard transform instead
of the paper's dense Gaussian matrix. The transform is orthogonal up to the
documented `1 / sqrt(d)` scale, the QJL sketch uses the same Hadamard rows, and
the paper's `sqrt(pi / 2) / d` replay coefficient applies unchanged. A dense
Gaussian rotation produced the same reconstruction error on the tested models
and is not used because the Hadamard butterfly is cheaper on every supported
device.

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
| Qwen2.5 | Supported; small models without QK normalization are more sensitive |
| Qwen3 and other ports with full-attention `DynamicCache` layers | Supported by the same cache contract |
| Sliding-window, chunked or hybrid attention | Rejected before the first forward |
| MLA, compressed or indexed attention | Rejected before the first forward |
| Linear-attention recurrent state | Not this cache; use [LeapQuant](leapquant.md) |
| Encoder-decoder models | Rejected |
| Static cache, `torch.compile` static cache, assistant decoding, prompt-lookup decoding | Rejected |

## Flow

`GPTQModel.generate()` resolves the policy once per call. A caller-provided
cache must already be a `TurboQuantDynamicCache`; an ordinary `DynamicCache`
is rejected instead of silently running dense.

```mermaid
flowchart TD
    A["GPTQModel.generate"] --> B{"kv_quant set"}
    B -->|no| C["model.generate with caller kwargs"]
    B -->|yes| D{"supported path"}
    D -->|no| E["raise ValueError"]
    D -->|yes| F{"past_key_values supplied"}
    F -->|no| G["build TurboQuantDynamicCache"]
    F -->|yes| H{"TurboQuantDynamicCache"}
    H -->|no| E
    H -->|yes| I["keep caller cache"]
    G --> J["model.generate"]
    I --> J
```

Each cache layer appends packed chunks and materializes the current dense K/V
for the attention call. The dense materialization is transient; the packed
chunks remain the only persistent cache representation. Peak transient memory
during an attention call is still dense until a fused kernel reads the packed
chunks directly; the measured saving is the persistent cache.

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
| Generation cache | Transformers builds a dense `DynamicCache`. | `GPTQModel.generate()` builds a `TurboQuantDynamicCache` unless the caller supplied one. |
| Persistent cache | Dense FP16/BF16 keys and values. | Packed code indices, FP16 norms and a packed one-bit QJL sketch. |
| Attention read | Reads the dense cache directly. | Materializes the current dense K/V from the packed chunks, then runs the same attention kernel. |
| Prefill and decode | One dense path. | Both paths quantize every appended token, including generated tokens. |
| Default | Dense cache. | Unchanged when `kv_quant=None`. |

## Storage

For one head and one token, with `head_dim=128`, the packed payload is:

| Component | 4/4 bits | 4/3 bits | 3/2 bits |
| --- | ---: | ---: | ---: |
| Key MSE codes | 48 B | 48 B | 32 B |
| Key norm | 2 B | 2 B | 2 B |
| Key residual norm | 2 B | 2 B | 2 B |
| Key QJL sketch | 16 B | 16 B | 16 B |
| Value codes | 64 B | 48 B | 32 B |
| Value norm | 2 B | 2 B | 2 B |
| **Total** | **134 B** | **118 B** | **86 B** |
| Dense FP16 total | 512 B | 512 B | 512 B |
| Compression | 3.82x | 4.34x | 5.95x |

The codebook and sign tensors are shared by the layers of one cache and are
not included. Norms are stored in FP16; codes are bit-packed in groups of
eight, so a power-of-two head dimension has no padding. The cache reports its
packed payload through `storage_bytes()`.

The script also prints the measured 2K/4K/8K bytes for Llama-3.1-8B; they
match the table (67/59/43 MiB at 2K for 4/4, 4/3 and 3/2).

## Constraints

The implementation fails closed instead of silently degrading:

- Use a decoder-only softmax-attention model with a power-of-two `head_dim`
  of at least 8.
- Sliding-window, chunked, hybrid, MLA, compressed and indexed attention
  layers are rejected when the cache is built.
- Static and compiled caches are rejected. Pass `disable_compile=True` (the
  default for graph-breaking quantized kernels) or leave compilation off.
- Assistant decoding and prompt-lookup decoding are rejected.
- A caller-provided `past_key_values` must be a `TurboQuantDynamicCache`.
- `crop`/rollback, offloading and live batch expansion are rejected. Beam
  reorder and batch select/repeat are supported.
- `use_cache=False` skips the cache and is always allowed.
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

WikiText-2, 32768 evaluation tokens in 16 x 2048 windows, FP16. `Prefill PPL`
scores each window with a fresh cache; `Decode PPL` scores 64 continuation
tokens after a 2048-token prompt. Lower is better.

| Config | Prefill PPL | Decode PPL | 2K cache | 4K cache | 8K cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 7.4254 | 14.0382 | 256 MiB | 512 MiB | 1024 MiB |
| tq-4/4 | 7.6285 | 14.8193 | 67 MiB | 134 MiB | 268 MiB |
| tq-4/3 | 7.7093 | 15.0497 | 59 MiB | 118 MiB | 236 MiB |
| tq-3/2 | 8.8032 | 17.0343 | 43 MiB | 86 MiB | 172 MiB |

The same run on a second accelerator family:

| Config | Prefill PPL | Decode PPL | 2K cache | 4K cache | 8K cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 7.4254 | 14.0372 | 256 MiB | 512 MiB | 1024 MiB |
| tq-4/4 | 7.6349 | 15.0371 | 67 MiB | 134 MiB | 268 MiB |
| tq-4/3 | 7.7050 | 14.7953 | 59 MiB | 118 MiB | 236 MiB |
| tq-3/2 | 8.7814 | 17.9974 | 43 MiB | 86 MiB | 172 MiB |

The uniform-bit 3.5-bit point costs 3.8% prefill perplexity and 7.2% on the
short continuation, while cutting the cache by 4.34x. The 2.5-bit point costs
18.6% and 21.3%. The paper's absolute neutrality at 3.5 bits uses outlier
channel splitting in addition to the quantizer; that allocation is not part of
this phase. Small models without QK normalization are much more sensitive:
Qwen2.5-0.5B showed a large perplexity increase at 4/3, while Llama-3.1-8B
stayed within the table above.

This is a Torch reference path. The packed cache is not fused into the
attention kernel, so decode is slower than dense: about 12 versus 47 tokens/s
on the first accelerator family and 5.9-8.5 versus 29.5 tokens/s on the second.
No throughput gain is claimed; the win measured here is cache memory and
quality.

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
