# MLX runtime generation and conversion flow

This page describes how GPT-QModel drives an MLX model through the standard
`BaseQModel.generate()` API and how the MLX backend turns a GPTQ/AWQ checkpoint
into MLX-LM weights and config. It records the flow introduced for issue #4076
so the input normalization, the exact packed transfer, and the `dynamic`
fallback stay reviewable without reading the diff.

There is **no public conversion entry point**. The former
`gptqmodel.utils.mlx.convert_gptq_to_mlx_weights()` function was removed together with
`GPTQModel.export()`, with no shim and no compatibility alias: converting
weights for another runtime is a step of that runtime's backend, not a public
API. MLX support is reached through
`GPTQModel.load(..., backend=BACKEND.MLX)`, which runs the conversion
internally (`gptqmodel.utils.mlx._convert_gptq_to_mlx_weights`).

The MLX runtime is the only part that needs Apple Silicon and Metal. Converting
a checkpoint is pure numpy: `repack_gptq` / `repack_awq` decode the stored
checkpoint words and repack them into MLX's affine layout. Conversion therefore
runs on any OS; only loading the converted model for inference requires Metal.

## Generation path

`BaseQModel.generate()` keeps one normalization point for every external
runtime (`models/base.py`, `_generate_with_runtime`). It maps a string or a
list of strings to `prompts=`, a tensor to `input_ids=`, and leaves a mapping
untouched. The MLX adapter (`utils/mlx.py`, `mlx_generate`) consumes those
keys, converts token tensors to the token lists `mlx_lm.generate` accepts, and
maps the HF-style options onto `mlx_lm` sampling parameters.

```mermaid
flowchart TD
    A["BaseQModel.generate(inputs, kwargs)"] --> B{"_runtime_generate set?"}
    B -- no --> C["Transformers model.generate"]
    B -- yes --> D["_generate_with_runtime(runtime_generate, inputs, kwargs)"]
    D --> E{"inputs type"}
    E -- "str or list[str]" --> F["kwargs.prompts = inputs"]
    E -- "mapping" --> G["merge mapping into kwargs"]
    E -- "tensor or None" --> H["kwargs.input_ids = inputs"]
    F --> I["mlx_generate(model, tokenizer, kwargs)"]
    G --> I
    H --> I
    I --> J{"prompt / prompts / input_ids present?"}
    J -- no --> K["ValueError: MLX requires prompts or input_ids"]
    J -- yes --> L["_mlx_prompt_list -> list of str or token lists"]
    L --> L2["_mlx_strip_padding<br/>attention_mask rows or pad_token_id"]
    L2 --> M["map max_new_tokens or max_tokens"]
    M --> N["map seed, per-call eos_token_id, stop, do_sample, sampler"]
    N --> N2{"unsupported kwargs left?"}
    N2 -- yes --> N3["warn with the argument names"]
    N2 -- no --> O["mlx_lm.generate per prompt"]
    N3 --> O
    O --> P{"one prompt?"}
    P -- yes --> Q["return str"]
    P -- no --> R["return list[str]"]
    style K fill:#f8d7da,stroke:#b02a37
```

Option mapping:

| Standard `generate()` argument | MLX mapping |
| --- | --- |
| `prompts=` (str or list of str) | each string is passed to `mlx_lm.generate` |
| `input_ids=` (tensor or token list) | tensor is moved to CPU and converted to a token list; a 2-D tensor is treated as a batch |
| `attention_mask=` (tensor or nested list) | pad positions are removed from each token row before generation; a row/length mismatch raises `ValueError` |
| `pad_token_id` | fallback when no mask is given: leading and trailing pad ids are trimmed |
| `prompt=` (legacy adapter argument) | still accepted, unchanged |
| `max_new_tokens` | wins over `max_tokens`; becomes `mlx_lm` `max_tokens` |
| `max_tokens` | legacy fallback, default `256` |
| `eos_token_id` (int or list) | added to a per-call copy of the tokenizer's EOS id set; the shared tokenizer is not mutated |
| `stop` (str or list of str) | generation result is trimmed at the earliest stop string |
| `seed` | `mx.random.seed(seed)` before generation |
| `do_sample=False` / `True` | greedy (`temperature=0.0`) / `temperature=1.0` when no temperature is supplied |
| `temperature`, `top_p`, `min_p`, `min_tokens_to_keep`, `sampler` | passed to `make_sampler` |
| `repetition_penalty` | `make_logits_processors(repetition_penalty=...)` |
| any other keyword | logged as unsupported instead of being dropped silently |

## Conversion path

`_convert_gptq_to_mlx_weights` first tries `_packed_mlx_weights`, the exact
transfer: every supported packed source layer is decoded with the numpy repack
and rebuilt as an MLX quantized module. Only when that transfer is unavailable
does conversion fall back to `quantize_model`, and that fallback now receives
`_mlx_quant_predicate`, which applies the same `dynamic` rules.

```mermaid
flowchart TD
    A["_convert_gptq_to_mlx_weights(..., stock_compatible=True)"] --> C{"dynamic override valid?"}
    R["GPTQModel.load(backend='mlx')"] --> C
    C -- "bits unsupported" --> D["ValueError"]
    C -- ok --> E["_packed_mlx_weights(model, config, lm_head_name)"]
    E --> F{"custom-runtime layer?<br/>group 16, paro, qqq, gguf, bnb, exl3, macaq, nf12"}
    F -- "yes, stock_compatible=True" --> G["return None"]
    F -- "no" --> H["repack exact words into direct<br/>weight / scales / biases names"]
    F -- "yes, runtime load" --> I["custom MLX runtime class"]
    G --> J["quantize_model(..., quant_predicate=_mlx_quant_predicate)"]
    J --> K{"format requantizable?"}
    K -- no --> L["ValueError naming the format"]
    K -- yes --> M["stock MLX-LM checkpoint"]
    H --> N{"stock_compatible?"}
    N -- yes --> M
    N -- no --> I
    I --> O["custom-runtime checkpoint<br/>_gptqmodel_*_runtime flag"]
    style G fill:#fff3cd,stroke:#997404
    style L fill:#f8d7da,stroke:#b02a37
    style M fill:#d9f2d9,stroke:#2e7d32
```

`_mlx_quant_predicate` uses `dynamic_get(dynamic, path)`, so the same
first-match and `-:` exclusion semantics as quantization apply to the
requantization fallback. A `+:` override without a `bits` key keeps the base
bit width.

### Stock-compatible conversion (#4091 item 10)

Before this fix, the conversion path called `_convert_gptq_to_mlx_weights` with the
same packed transfer as the runtime loader. On Linux, #4083 made that transfer
available, so every GPTQ/AWQ `TorchLinear` was wrapped in `MlxGPTQLinear` /
`MlxAWQLinear` and written with `*.linear.*` key names plus a
`_gptqmodel_custom_mlx_runtime` flag. Stock `mlx_lm.load` builds
`nn.QuantizedLinear` and rejected those names:

```
ValueError: Received 576 parameters not in model:
model.layers.0.mlp.down_proj.linear.biases ...
```

`_convert_gptq_to_mlx_weights(..., stock_compatible=True)` keeps the conversion
on the stock layout. The exact packed transfer still runs for layers that map
onto a stock `nn.QuantizedLinear` (direct `weight` / `scales` / `biases`
names), and layers that need the custom runtime (group 16, Paro, QQQ,
GGUF, bitsandbytes, EXL3, MACaQ, NF12, FITQ) go through the stock
`quantize_model` fallback.
Formats with no requantization path fail with the existing `ValueError` naming
the format instead of writing an unreadable layout. The in-process
`GPTQModel.load(backend="mlx")` path keeps `stock_compatible=False`, so its
custom kernels are unchanged.

| Situation | Before #4091 | After #4091 |
| --- | --- | --- |
| Linux conversion of a GPTQ/AWQ checkpoint | `*.linear.*` keys + custom-runtime flag; stock `mlx_lm.load` rejects | direct keys; stock `nn.QuantizedLinear`; `mlx_lm.load` succeeds |
| Export of a group-16 / Paro / QQQ / GGUF / bitsandbytes / EXL3 / MACaQ / NF12 / FITQ checkpoint | custom-runtime layout | requantization when supported, otherwise `ValueError` naming the format |
| Runtime `GPTQModel.load(backend="mlx")` | exact packed transfer + custom runtime | unchanged |

### Before/after mechanism

| Mechanism | Before #4076 | After #4076 |
| --- | --- | --- |
| Runtime prompt key | `utils/mlx.py` `mlx_generate` popped only `prompt`; `BaseQModel._generate_with_runtime` sends `prompts`/`input_ids` | adapter accepts `prompt`, `prompts`, `input_ids`; tensor inputs become token lists |
| Token budget | `max_tokens = kwargs.pop("max_tokens", 256)` ignored `max_new_tokens` | `max_new_tokens` maps to `max_tokens`; legacy `max_tokens` still works |
| Sampling options | `eos_token_id`, `stop`, `seed`, `do_sample` were dropped | mapped to EOS ids, stop trimming, `mx.random.seed`, greedy/temperature sampler |
| Exact transfer platform gate | `_MlxLinearContract.source_compatible` called `validate`, which ran `validate_once` (Darwin + arm64 + Metal) | `_validate_source` skips the runtime platform gate; `pack_source` is pure numpy |
| `dynamic` in requantization | `quantize_model(...)` had no `quant_predicate`, so exclusions were quantized and overrides lost | `_mlx_quant_predicate` returns `False` for `-:` and `{bits, group_size}` for `+:` |
| Override without `bits` | `utils/mlx.py` read `config["bits"]` and raised `KeyError` | `config.get("bits", gptq_config["bits"])`; the stray debug print is gone |

### Failure and ambiguity contract

| Situation | Behavior |
| --- | --- |
| No prompt, `prompts`, or `input_ids` | `ValueError("MLX requires prompts or input_ids to be provided")` |
| Empty prompt list | `ValueError("MLX requires a non-empty prompt")` |
| Unsupported `dynamic` bit width | `ValueError` before any model work |
| Packed source layer layout mismatch | `_packed_mlx_weights` returns `None`; conversion falls back to requantization with the predicate |
| Packed layer names do not match the MLX model | warning, then float conversion fallback (`_packed_mlx_weights` returns `None`) |
| Unsupported format with no transferable packed state | `ValueError` naming the format |
| MLX runtime on non-Apple hardware | kernel selection still rejects it through `validate_once`; only conversion is platform-free |
| `attention_mask` row or length mismatch | `ValueError` before generation |
| `attention_mask` with string prompts | warning; the mask is ignored because there are no token positions |
| `eos_token_id` on one call | applied to a per-call tokenizer copy; the shared tokenizer keeps its EOS set |
| Export layer needs the custom runtime | stock requantization when the format supports it, otherwise `ValueError` naming the format |

## Measured conversion result

Qwen2.5-0.5B-Instruct RTN 4-bit group 128 with
`dynamic={"-:.*mlp\\.down_proj": {}, "+:.*self_attn\\.o_proj": {"bits": 8, "group_size": 32}}`,
converted on Linux with `mlx-cpu 0.32.4` + `mlx-lm 0.32.2`:

| Layer | Before | After |
| --- | --- | --- |
| converted `quantization` | `{group_size: 128, bits: 4, mode: affine}` (no per-layer entries) | adds `model.layers.0.self_attn.o_proj: {bits: 8, group_size: 32, mode: affine}` |
| `layers.0.self_attn.o_proj` rel err vs fp16 | 0.1104 | 0.0051 |
| `layers.0.mlp.down_proj` | quantized 4-bit g128, rel err 0.1089 | fp16, rel err 0.0000 |

The after column is an exact packed transfer: the converted affine words are the
source layer's own codes, with the source scales cast to float16 as MLX
requires.

## MACaQ, NF12, FITQ, LLVQ, Tetra, CPTC, NVFP4, SINQ and TWLA Metal kernels

These additional formats transfer their packed checkpoint state unchanged and
run on dedicated Metal kernels.

MACaQ's MXFP4 storage is already OCP MXFP4: one E2M1 nibble per value with the
low nibble holding the even column, plus one E8M0 scale byte per 32 values. That
is byte-identical to MLX's `mxfp4` quantization mode, so the transfer is a
`uint8 -> uint32` reinterpretation with no repack and no requantization. The
module keeps MACaQ's 32-wide block Hadamard matrix and diagonal pre-scale and
applies them to the activations, then calls MLX's MXFP4 matmul. `w4a16` uses
`quantized_matmul`; `w4a4` uses the fused `qqmm` through 16 rows and an explicit
quantize/dequantize pair above it, because MLX's fused activation quantization
stops winning on wide token blocks (measured on this host: equal at 16 rows,
5x slower at 512). MLX chooses its own E8M0 exponent and tie handling for that
activation rounding, so W4A4 output tracks the Torch MACaQ kernel within the
4-bit activation grid rather than bit-for-bit; W4A16 is unaffected.

### FITQ linear dispatch

`MlxFITQLinear` keeps the 16x16 tile streams, fp16 row scales and packed
rotation signs. Token decode (1-8 tokens) uses a fused Metal GEMV: one SIMD
group owns a 16-row tile row, each lane decodes two trellis steps in
threadgroup memory and accumulates the eight values it owns for every token.
The packed weight is never materialized. Larger batches decode each tile once
into a rotated-basis workspace and call MLX's Metal matmul. A separate input
rotation kernel and one output kernel (row scale, inverse Hadamard, signs,
bias, cast) surround both paths. The GEMV split target is device-aware: 64
threadgroups on M6, and 160 (two per 80-core GPU) on M5 Ultra. On an M6, a
4096 x 4096 t3 layer runs at
0.034 ms for one token and 0.159 ms for 512 tokens; the portable Torch MPS
path measured 0.644 ms and 9.655 ms on the same shapes. See
[`fitq.md`](fitq.md#apple-silicon-mlx-metal) for the dispatch and measurements.

### LLVQ linear dispatch

`MlxLLVQLinear` keeps the six-byte shell words, row scales, gain centroids and
Tetra-style rotation state from the checkpoint. The Metal decoder walks the
same Leech-lattice suffix tables as the portable codec and unranks each 47-bit
shape index on the GPU. The fused GEMV is the exact path: four lanes
cooperate on each output row, decode a block per lane and reduce the partial
dot products in FP32 SIMD. It carries every layer up to eight tokens, which
covers the decode step, and up to sixteen on a layer at least twice as wide as
it is deep, where its four-lanes-per-column grid still fills the GPU. Wider
batches decode the inner weight and use MLX's matrix multiply instead: that is
2.2-2.8x faster on a 4096 x 4096 layer above sixteen tokens, at relative L2
`7.7e-4` rather than `1.1e-6`. Layers up to 72 Mi values (288 MB FP32) decode
the inner weight in one call, and larger layers decode 2048 output rows at a
time. The signed Walsh-Hadamard input rotation is a separate Metal kernel; the
small odd rotation factor is contracted explicitly in FP32 so it stays
bit-comparable to the Torch path. That kernel gives one lane to each element
and runs the first five butterflies as `simd_shuffle_xor` in registers; the
wider strides ping-pong through two threadgroup buffers with one barrier each
instead of two. A 2048x4096 rotation drops from 0.47 to 0.32 ms and a 512x4096
one from 0.27 to 0.23 ms, bit-identically. The same kernel serves the SealKV
replay and the TurboQuant cache.

### Tetra and CPTC linear dispatch

`MlxTetraQuantLinear` and `MlxCPTCLinear` follow the same split as LLVQ: the
exact four-lane GEMV covers eight tokens on any shape and sixteen on a layer at
least twice as wide as it is deep, and wider batches decode the inner weight.
Layers up to 72 Mi values (288 MB FP32) decode it in one call; larger layers
decode 2048 output rows at a time before MLX's matrix multiply. Above the GEMV
window the decoded path is 1.8x (Tetra) and 1.7x (CPTC) faster at 32 tokens on
a 4096 x 4096 layer, rising to 3.1x and 4.7x at 64, at relative L2 `7.7e-4`
instead of `1.1e-6`. The one-shot prefill is 3.0x (LLVQ), 3.9x (Tetra) and 5.4x (CPTC)
faster than the tile loop at 128 tokens, and 1.8x, 1.8x and 4.2x at 512.
CPTC's GEMV decodes each value straight into the dot product instead of
materializing a 128- or 256-value block, which takes a 4096 x 14336 layer from
1.29 ms to 0.59 ms at eight tokens and from 3.31 ms to 0.93 ms at 32. Widening
the prefill tile from 512 to 2048 rows adds 2.3-2.8x on the wide layers that
stay above the one-shot cap. Tetra keeps its three-plane shell/trellis words
and gain centroids. CPTC keeps the packed
tail-biting trellis bytes, the 64-entry E2M5 table, the two 16-bit permutation
coefficients and the per-block scales, and reconstructs each 128- or 256-value
window inside the kernel. CPTC YAQA checkpoints transfer their tile-packed
weights and the input/output sign vectors; the forward applies the normalized
Hadamard input rotation, the tiled decode and matmul, then the inverse output
rotation and bias. The Hadamard port uses the same `get_hadK` factorization as
the Torch path, so non-power-of-two widths such as 3072 are supported.

Measured on the same M5 Ultra host with a synthetic `K=N=4096` CPTC layer
(4 bits, block 128, FP32 activations, median of 20 warm forwards):

| Method | Tokens | Torch CPU | Torch MPS* | MLX Metal | MLX vs fastest Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPTC | 1 | 75.2 ms | 21.1 ms | **0.39 ms** | **54x** |
| CPTC | 8 | 76.1 ms | 22.2 ms | **0.53 ms** | **42x** |
| CPTC | 128 | 79.9 ms | 22.8 ms | **2.18 ms** | **10.5x** |

`*` Torch MPS runs the portable decode and matmul fallback; CPTC's declared
Torch devices do not include MPS. Against the Torch CPU reference the fused
path matches at FP32 rounding scale and prefill stays at relative L2 `7.6e-4`.

CPTC YAQA on the same host with a synthetic `K=N=4096` layer (4 bits, block 128,
FP32 activations):

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch | rel-L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.4 ms | 6.67 ms | **0.85 ms** | **7.8x** | 2.9e-07 |
| 8 | 80.1 ms | 7.46 ms | **0.82 ms** | **9.1x** | 7.6e-04 |
| 128 | 87.2 ms | 7.43 ms | **0.99 ms** | **7.5x** | 7.5e-04 |


### NVFP4 linear dispatch

`MlxNVFP4Linear` keeps the packed E2M1 nibbles, E4M3 block scales and the
per-tensor multiplier. The two-nibbles-per-byte checkpoint is the
little-endian prefix of MLX's eight-nibbles-per-`uint32` NVFP4 layout, so the
weight is a `uint8 -> uint32` reinterpretation with no repack. The multiplier
folds into the activation, and `mx.quantized_matmul(..., mode="nvfp4")`
decodes the block scales on the matrix units. A custom Metal GEMV and a
decoded-weight path remain as a fallback for MLX builds without native NVFP4
support; the fallback decodes the inner weight in one call when it fits 72 Mi
values (288 MB FP32) and tiles at 2048 rows otherwise, which takes a
4096 x 14336 layer from 6.09 ms to 0.94 ms at 128 tokens.

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.18 ms | 1.66 ms | **0.17 ms** | **10x** |
| 8 | 6.46 ms | 1.72 ms | **0.18 ms** | **9.4x** |
| 128 | 7.61 ms | 1.82 ms | **0.25 ms** | **7.2x** |

The one-token path matches the Torch FP32 reference at relative L2
`1.6e-7`; wider batches use MLX's matrix units and stay at relative L2
`4.1e-4`. See [NVFP4](nvfp4.md#apple-silicon-mlxmetal).

### SINQ linear dispatch

`MlxSINQLinear` reuses the GPTQ affine repack for SINQ's
`qweight`/`qzeros`/`scales` payload and wraps the stock MLX
`QuantizedLinear` with the input-column `sinq_scale`. The scale is applied to
the activation before the matmul, so the packed weight is never expanded.
Only uniform 1D tiling with 32-aligned input and output widths transfers;
2D tiling and the NF4/NF3 codebooks keep the Torch path.

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.62 ms | 2.25 ms | **0.17 ms** | **13x** |
| 8 | 5.65 ms | 2.23 ms | **0.21 ms** | **11x** |
| 128 | 6.59 ms | 2.42 ms | **0.27 ms** | **9x** |

The MLX path stays within relative L2 `7.3e-4` of the Torch FP32 reference.
See [SINQ](sinq.md#apple-silicon-mlxmetal).

### TWLA linear dispatch

`MlxTWLALinear` keeps the packed INT32 ternary words, per-group scales and
shifts, and the two Kronecker factors. The optional rotation and per-group
activation quantizer run as MLX ops. A single-group layer (`group_size` -1)
uses a fused Metal GEMV up to 48 tokens; a grouped layer uses it up to 16,
where the per-group loop starts to lose to decoding. A SIMD group shares an
output column, each lane decodes a strided slice of the packed trits, and the
group reduces the per-group partials. Wider batches decode one group at a time
and multiply it on Metal, so the packed weight is never expanded to a dense
layer.

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.05 ms | 3.59 ms | **0.24 ms** | **14.7x** |
| 8 | 12.34 ms | 4.13 ms | **0.30 ms** | **13.8x** |
| 16 | 13.25 ms | 3.94 ms | **0.56 ms** | **7.0x** |
| 48 | 14.09 ms | 4.03 ms | **1.35 ms** | **3.0x** |
| 128 | 15.94 ms | 4.48 ms | **1.48 ms** | **3.0x** |

The fused path is 5.0x faster than the former group loop at one token, 4.3x
at eight and 2.3x at sixteen; it matches the Torch FP32 reference at relative
L2 `2.2e-7`, `2.9e-7` and `2.9e-7`. The 48-token and 128-token dense paths
stay at `7.1e-4`; KOTMS rotation
stays at `1.9e-3` and 4-bit activation quantization at `1.7e-2`. See
[TWLA](twla.md#apple-silicon-mlxmetal).

### VPTQ linear dispatch

`MlxVPTQLinear` transfers the packed 32-bit index stream and every codebook the
checkpoint carries: the main centroids, the residual codebook, the outlier
codebook and its indices, the optional per-channel norm, and the input
permutation. Up to 48 tokens use a fused Metal GEMV: a SIMD group shares an
output row, each lane unpacks a strided slice of the index stream and reads
only the codebook lane that row needs, and the group reduces the partial sums.
Wider batches rebuild the dense weight and use MLX's matrix multiply. The
decoded weight is bit-exact against `VPTQLinear.dequantize` for every
combination of those features.

| Tokens | Torch CPU | MLX Metal | Speedup | Relative L2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.85 ms | **0.22 ms** | **26.6x** | 2.4e-07 |
| 8 | 6.52 ms | **0.25 ms** | **26.1x** | 1.2e-06 |
| 16 | 6.46 ms | **0.31 ms** | **20.7x** | 1.2e-06 |
| 48 | 6.65 ms | **0.60 ms** | **11.1x** | 1.2e-06 |
| 128 | 7.24 ms | **0.94 ms** | **7.7x** | 4.2e-04 |

Torch MPS cannot serve as a baseline because VPTQ's range check calls
`double()`, which MPS does not support. The fused path removes the matrix-unit
rounding up to 48 tokens (`4.1e-4` to `1.2e-6`). See
[VPTQ](vptq.md#apple-silicon-mlxmetal).

### EXL3 Q4NX and R4NX dispatch

Apple Silicon can run inference on existing EXL3 checkpoints. Building an EXL3
checkpoint with `GPTQModel.quantize()` requires CUDA or HIP. The standalone
encoder is exercised separately from that API.
[MLX EXL3 encoder](../gptqmodel/quantization/mlx_exl3_pipeline.py)

`MlxEXL3Linear` already ran the `3inst`, `mcg` and `mul1` codebooks on Metal.
It now also handles `q4nx` and `r4nx`: the packed 16x16 tiles are unpacked to
their 64 zero-prefixed states, decoded with the Q4NX nibble-sum or R4NX
signed-byte map, reordered with the tensor-core permutation, and multiplied on
Metal. Up to 32 tokens use a fused GEMV that decodes each needed state inside
the kernel. Wider batches decode the inner weight once when it fits 48 Mi values
(192 MB FP32); larger layers decode 4096 output columns at a time. The decode
gathers a 256-entry byte table instead of shifting int64 products, which takes a
4096 x 11008 layer from 8.03 ms to 2.66 ms at 128 tokens and from 8.16 ms to
2.95 ms at 512.

| Codebook | Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4NX 2.5 bpw | 1 | 18.9 ms | 4.77 ms | **0.33 ms** | **14.6x** | 1.2e-06 |
| Q4NX 2.5 bpw | 8 | 19.4 ms | 4.03 ms | **0.44 ms** | **9.1x** | 1.3e-06 |
| Q4NX 2.5 bpw | 32 | 20.1 ms | 4.03 ms | **0.91 ms** | **4.4x** | 8.2e-07 |
| Q4NX 2.5 bpw | 128 | 22.4 ms | 4.58 ms | **1.11 ms** | **4.1x** | 8.4e-04 |
| Q4NX 2.5 bpw | 512 | 27.9 ms | 4.88 ms | **1.28 ms** | **3.8x** | 8.4e-04 |
| R4NX 4.0 bpw | 1 | 18.5 ms | 3.73 ms | **0.29 ms** | **12.9x** | 1.3e-06 |
| R4NX 4.0 bpw | 8 | 18.9 ms | 4.01 ms | **0.42 ms** | **9.6x** | 1.3e-06 |
| R4NX 4.0 bpw | 32 | 19.5 ms | 3.95 ms | **0.88 ms** | **4.5x** | 8.5e-07 |
| R4NX 4.0 bpw | 128 | 21.9 ms | 4.57 ms | **1.14 ms** | **4.0x** | 4.2e-04 |
| R4NX 4.0 bpw | 512 | 27.5 ms | 4.84 ms | **1.30 ms** | **3.7x** | 4.2e-04 |

The fused GEMV matches the Torch FP32 reference at relative L2 `1e-6` and
covers 32 tokens; decoded prefill stays at `8.4e-4` for Q4NX and `4.2e-4` for
R4NX. `AUTO` keeps EXL3 on the Torch backend on Apple Silicon, so select
`backend="mlx"` explicitly. See
[EXL3 native decode](exl3-native-decode.md#apple-silicon-mlxmetal).

### EXL3 regularization reductions

EXL3's per-channel and per-input scales are blockwise RMS reductions over the
FP32 weight, and the regularizer calls both on every projection. The Metal
reduction used to run one thread per column (or one 32-thread threadgroup per
row), which leaves most of the GPU idle on a 5120x12288 matrix: it moved about
110 GB/s of a 1.2 TB/s memory system.

Both axes now expose every 32-wide block to the GPU. `axis=0` launches one
thread per `(column, 32-row block)` and a second launch adds the block totals
in order; `axis=1` puts eight warps on one row, each reducing one 32-column
block with the same 16/8/4/2/1 shuffle tree. The accumulation order is
unchanged, so the scales are **bit-identical** to the previous kernels. The
full-matrix `isfinite` scan that gated the call is gone as well: non-finite
inputs propagate through the reduction into the output, and a single check on
the small result keeps the same `ValueError`.

| Projection (EXL3 matrix) | Axis | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 5120x12288 (`q_proj`) | 0 | 2.27 ms | **0.90 ms** | **2.51x** |
| 5120x12288 (`q_proj`) | 1 | 2.28 ms | **0.90 ms** | **2.55x** |
| 5120x10240 (`in_proj_qkv`) | 0 | 2.54 ms | **0.91 ms** | **2.78x** |
| 5120x10240 (`in_proj_qkv`) | 1 | 1.93 ms | **0.80 ms** | **2.43x** |
| 6144x5120 (`o_proj`) | 0 | 1.49 ms | **0.58 ms** | **2.56x** |
| 6144x5120 (`o_proj`) | 1 | 1.34 ms | **0.56 ms** | **2.40x** |
| 5120x17408 (`gate_proj`) | 0 | 3.08 ms | **1.21 ms** | **2.54x** |
| 5120x17408 (`gate_proj`) | 1 | 3.15 ms | **1.18 ms** | **2.67x** |
| 17408x5120 (`down_proj`) | 0 | 3.56 ms | **1.23 ms** | **2.90x** |
| 17408x5120 (`down_proj`) | 1 | 3.18 ms | **1.17 ms** | **2.72x** |
| 5120x1024 (`k_proj`) | 0 | 0.55 ms | **0.25 ms** | **2.19x** |
| 5120x1024 (`k_proj`) | 1 | 0.48 ms | **0.25 ms** | **1.93x** |

Measured on an M5 Ultra with MLX 0.32.5; the scales are bit-identical to the
serial block order (a regression test pins them to two ULPs, the spread of
Metal's approximate `sqrt`).

On the whole regularizer (`exl3_regularize_transforms_mlx`, both reductions
plus the output and input transforms) that is 1.36-1.54x per projection:
`q_proj` 8.74 to 5.89 ms, `gate_proj` 11.88 to 7.91 ms and `down_proj` 12.18
to 7.88 ms.

### EXL3 order-128 butterflies

The regularizer, the Hadamard transform and the Hessian finalizer all apply
EXL3's order-128 Walsh-Hadamard transform. The serial loop walked all seven
strides through threadgroup memory with two barriers each. The first five
strides (`1, 2, 4, 8, 16`) stay inside a warp, so they now run as
`simd_shuffle_xor` in registers; only the two cross-warp strides (`32, 64`)
touch threadgroup memory, and they share two barriers instead of four. The
butterfly order is unchanged, so every kernel stays bit-identical.

The Hadamard wrapper also stopped scanning the whole matrix for non-finite
values: each threadgroup records one flag per 128-value vector, and the check
reads that flag array instead.

| Kernel | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Hadamard, axis 0 (5120x12288) | 3.15 ms | **1.80 ms** | **1.75x** |
| Hadamard, axis 1 (5120x12288) | 2.60 ms | **1.18 ms** | **2.21x** |
| Output regularize (5120x12288) | 1.46 ms | **1.18 ms** | **1.24x** |
| Input regularize (5120x12288) | 1.95 ms | **1.78 ms** | **1.10x** |
| Hessian transform, axis 1 (4096) | 1.30 ms | **0.46 ms** | **2.84x** |
| Hessian transform, axis 0 (4096) | 1.44 ms | **0.70 ms** | **2.06x** |

Measured on an M5 Ultra with MLX 0.32.5. The whole regularizer drops from 5.89
to 5.41 ms for `q_proj`, on top of the blockwise RMS change above.

### Paro rotation stages

Paro applies `krot` pairwise Givens stages inside one threadgroup, one lane per
channel. Both rotation kernels (`paro_rotate_mlx` for the transformed-domain
weight, `_rotate_fused` for the activation path) used to write the stage result
into a second buffer and copy it back into the first, which costs two barriers
per stage. They now ping-pong between two buffers: a stage reads one and writes
the other, so it costs **one** barrier. The first barrier before the loop is
gone as well, because each lane writes only its own slot before it.

The stage order and arithmetic are unchanged, so the result is bit-identical.

| Kernel | Shape | Before | After | Speedup |
| --- | --- | ---: | ---: | ---: |
| `paro_rotate_mlx` | 5120x12288, krot 8, group 128 | 1.66 ms | **1.41 ms** | **1.17x** |
| `_rotate_fused` | 2048x4096, krot 8, group 128 | 0.52 ms | **0.44 ms** | **1.18x** |

Smaller batches are launch-bound and see no change. `paro_rotate_mlx` is
dominated by the host-to-device copy of its input and by rebuilding the
partner/pair metadata, so its end-to-end gain is about 1.04x.

### QQQ group update

QQQ's Metal quantizer (`_qqq_quantize_weight_mlx`) walks each 128-wide group
in column order, exactly like GPTQ: column `k` is quantized, its error is
divided by `Hinv[k, k]`, and that error updates every later column. The first
version kept all 128 working values in **one thread's** registers and ran the
O(G²) update alone, so a 4096x4096 layer only filled 4096 threads.

It now uses the same shape as the GPTQ block kernel. A 128-wide group gets a
single warp with four contiguous columns per lane, so the per-column error
broadcast is a `simd_shuffle` and the loop issues no barriers; a shorter
trailing group (only reachable with `group_size=-1`) keeps a threadgroup
variant with one lane per column and one barrier per column. The dynamic grid
reduces the group range with a warp shuffle tree, which is exact for
`min`/`max`.

The arithmetic is unchanged, so every output — codes, errors, scales and zero
points — is **bit-identical** to the previous kernel.

| Layer | Group | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 4096x4096 | 128 | 39.8 ms | **24.4 ms** | **1.63x** |
| 4096x4096 | -1 | 40.2 ms | **24.8 ms** | **1.62x** |
| 5120x12288 | 128 | 269.1 ms | **225.8 ms** | **1.19x** |
| 5120x12288 | -1 | 268.6 ms | **225.7 ms** | **1.19x** |
| 1024x5120 | 128 | 39.4 ms | **17.6 ms** | **2.24x** |
| 1024x5120 | -1 | 39.4 ms | **15.8 ms** | **2.50x** |

The widest layer gains least because it is bound by re-reading the group's
128x128 inverse-Hessian block once per row, not by occupancy.

### TT block-float linear and embedding dispatch

`MlxTTBlockfloatLinear` and `MlxTTBlockfloatEmbedding` read the Tenstorrent
`bf4_b`/`bf8_b` storage directly: packed mantissa codes plus one int8 exponent
per 16 values. Up to 48 tokens (`bf4_b`) or 16 tokens (`bf8_b`) use a fused
Metal GEMV that expands each code inside the kernel; wider batches expand the
packed stream and apply the block exponent in a single Metal pass, then use
MLX's matrix multiply. The limits follow the decode cost: 8-bit expansion is
cheap, so its window is narrower. Embeddings gather only the requested packed rows, and a tied head
uses `embed_tokens.as_linear()`. Both layouts are supported: `block_axis="in"`
stores `[out, in]` blocked along inputs, while `block_axis="out"` stores
`W^T [in, out]` blocked along outputs.

| Format | Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf4_b` | 1 | 4.88 ms | 1.72 ms | **0.24 ms** | **7.2x** | 6.1e-07 |
| `bf4_b` | 8 | 5.35 ms | 1.67 ms | **0.27 ms** | **6.1x** | 5.6e-07 |
| `bf4_b` | 16 | 5.36 ms | 1.78 ms | **0.40 ms** | **4.4x** | 1.2e-06 |
| `bf4_b` | 32 | 5.41 ms | 1.80 ms | **0.60 ms** | **3.0x** | 1.2e-06 |
| `bf4_b` | 48 | 5.49 ms | 1.82 ms | **0.79 ms** | **2.3x** | 1.2e-06 |
| `bf4_b` | 128 | 6.01 ms | 1.89 ms | **0.38 ms** | **4.9x** | 4.1e-04 |
| `bf4_b` | 512 | 10.86 ms | 2.38 ms | **0.51 ms** | **4.7x** | 4.2e-04 |
| `bf8_b` | 1 | 3.39 ms | 1.36 ms | **0.23 ms** | **5.9x** | 6.5e-07 |
| `bf8_b` | 8 | 3.91 ms | 1.35 ms | **0.27 ms** | **5.1x** | 5.9e-07 |
| `bf8_b` | 16 | 3.91 ms | 1.41 ms | **0.39 ms** | **3.6x** | 1.2e-06 |
| `bf8_b` | 32 | 3.92 ms | 1.41 ms | **0.38 ms** | **3.8x** | 4.2e-04 |
| `bf8_b` | 128 | 4.76 ms | 1.49 ms | **0.40 ms** | **3.7x** | 4.1e-04 |
| `bf8_b` | 512 | 9.73 ms | 1.99 ms | **0.52 ms** | **3.9x** | 4.2e-04 |

Decode is bit-exact against `TTBlockfloatLinear.dequantize`. See
[Tenstorrent block-float](tenstorrent.md#apple-silicon-mlxmetal).

### SealKV encoder quality on Qwen models

Qubitium contributed **QK-Balanced Rate** and the **two-direction fit** (Value-Contrast Rate-2). The table reports median reductions in attention-output normalized mean squared error (NMSE) against **stock K2V2** on the same fixed activations. These measurements cover individual attention layers. End-to-end generation quality remains unmeasured.

| Checkpoint | Encoder and layer | KV context | Output error reduction vs stock K2V2 |
|---|---|---|---|
| Qwen3-0.6B | QK-Balanced Rate-2, layer 0 | 32K / 64K / 128K | 85.8% / 81.0% / 88.4%. All eight KV heads improved at each length. |
| Qwen3.6-35B-A3B | Two-direction fit, layers 3 and 7 | 768 / 32K / 64K / 128K | 13.1% / 14.3% / 18.1% / 14.3%. Output error fell in 31/40 short and 12/12 long comparisons. |
| Qwen4-35B-A3B | QK-Balanced Rate-2 probe, layers 3 and 7 | 768 | 8.9% at layer 3 and 6.4% at layer 7. At each layer, 7/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7 | 768 | 22.8% at layer 3 and 20.7% at layer 7. At each layer, 10/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, documentation stream | 32K / 64K / 128K | Layer 3 improved 20.0% / 10.7% / 13.7%. Layer 7 improved 18.7% / 15.7% / 8.6%. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, source-code stream | 32K | 18.5% at layer 3 and 9.7% at layer 7. |

The Qwen3 long-context results use nested prefixes of one stream per checkpoint. The two 768-token Qwen4 comparisons use the same six documents. Qwen4 balancing used a research transform for 256-wide heads. The longer Qwen4 sweeps use the MLX cache on captured activations from two continuous streams. All 36 head/layer/context comparisons improved with the fit.

Use `SealKVConfig.dynamic` to reproduce the Qwen3 layer selections. The named presets enable their feature across eligible modules. [Configuration and module patterns](sealkv-k2v2-research.md#shared-tables-in-the-runtime) · [Checkpoint validation](sealkv-k2v2-research.md#validating-module-selection-on-checkpoints) · [Qwen4 long-context sweep](sealkv-k2v2-research.md#qwen4-two-direction-fit-at-long-context)

#### Qwen4 value-scale presets

Both presets improved all 60 head/layer/context comparisons against the key-only two-direction fit and against stock K2V2. The MLX replay used fixed Qwen4-35B-A3B activations in layers 3 and 7, with documentation and code through 128K and prose through 32K.

| `value_scales` preset | Lower median output NMSE vs stock K2V2 | Lower median output NMSE vs key-only fit |
|---|---:|---:|
| `"per-token"` | 23.3% | 9.0% |
| `"four-token"` | 23.2% | 9.2% |

Select either preset with `SealKVConfig.value_contrast_rate2(value_scales=...)`. Both store one BF16 value scale per token in the existing K2V2 layout. [Configuration, method, and timing](sealkv-k2v2-research.md#value-scale-presets) · [Raw results](../research/sealkv_qwen4_value_scales.csv)

#### Qwen4 comparison across five rates

The five-rate replay compares K2V2, K3V2, K3V3, K4V3, and K4V4 against stock at each bit width. It covers three streams through 128K and all ten Qwen4-35B-A3B indexed-attention layers at 4K and 8K. The results include absolute attention-output error, paired reductions, and cache footprints. [Five-rate Qwen4 benchmark](sealkv-k2v2-research.md#qwen4-encoder-comparison-across-five-rates)

### SealKV codec on Metal

The Torch `SealKVLayer` uses the MLX codec when its device is MPS. One Metal
threadgroup per row runs the two Viterbi passes, keeps the packed backtrace in
threadgroup memory and writes the circular codes. Replay reads the 10-bit
windows directly from the packed bytes and loads each block's mean and step
in place. It performs the Walsh-Hadamard rotation with SIMD shuffles and writes
the requested dtype. Both directions exchange tensors with Torch through
DLPack, synchronizing MPS before the copy. The
[rate-2 and rate-3 codec](../gptqmodel/utils/sealkv_mlx.py)
compares the fused kernels with the previous Metal backend.

The following measurements used the earlier Metal backend, which ran
Viterbi as an MLX graph.

| Codec step | Rows | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encode, 4-bit, width 128 | 128 | 44.8 ms | 15.1 ms | **11.3 ms** | **1.3x** |
| Encode, 4-bit, width 128 | 1,024 | 341.8 ms | 107.9 ms | **35.0 ms** | **3.1x** |
| Replay, 4-bit, width 128 | 128 | 0.27 ms | 0.46 ms | **0.18 ms** | **1.5x** |
| Replay, 4-bit, width 128 | 1,024 | 1.87 ms | 0.50 ms | **0.18 ms** | **2.8x** |

The fused encode tests reproduce the Torch Viterbi codes bit-for-bit for
2-, 3- and 4-bit payloads at widths 8, 32, 64, 128 and 256. Replay matches
the FP32 Torch reference within `2e-6` absolute error in the tested cases.
`GPTQModel.load(backend="mlx", kv=KVCacheConfig(quantization=SealKVConfig(...)))` installs
`SealKVMlxCache` into `mlx_lm` generation. The cache mirrors the Torch layout
(128-token dense sink, 16-token packed blocks, 256-token dense tail) and
materializes keys and values for the stock `mlx_lm` attention path. At head
widths 32, 64, 128 and 256, the Metal cache replay writes the protected and
packed spans directly into the attention tensors. Each SIMD group reconstructs
one row, including the full Hadamard transform. See the
[direct replay implementation](../gptqmodel/utils/sealkv_mlx_cache.py).
Single-token attention can instead read the packed cache directly. The matrix
tile stages reconstructed values in BF16 before its FP32 accumulation. FP16
cache values can rotate beyond the FP16 range even when the final attention
result fits, so FP16 uses the 48-token scalar tile with FP32 value scratch.

The pre-fix predicate at
[`gptqmodel/utils/sealkv_mlx_attention.py:282`](https://github.com/ModelCloud/GPTQModel/blob/921a2853b89ab611c99c1a20ac041f202e246b9f/gptqmodel/utils/sealkv_mlx_attention.py#L282)
was `matrix = group == 4 and tokens >= _MATRIX_MIN_PACKED_TOKENS`. It admitted
FP16 caches to a kernel whose `values_half` staging is typed as the activation
dtype. The regression's finite rotated value of 92,681.9 then became `inf`.
The current
`_packed_tile_mode` predicate adds the activation-dtype requirement before
choosing a tile.

| Packed-attention condition | Before | After |
| --- | --- | --- |
| BF16, group 4, at least 32,384 packed tokens | matrix tile, BF16 staging | matrix tile, BF16 staging |
| FP16, group 4, at least 32,384 packed tokens | matrix tile, FP16 staging, possible `inf` | scalar tile, FP32 staging |
| Any dtype, group 1 or 2 | scalar tile, FP32 staging | scalar tile, FP32 staging |

The scalar kernel writes FP32 partial outputs and normalizers. The merge and
inverse rotation remain FP32 and round once to `query.dtype`. This keeps the
overflow out of the transient value staging while preserving the visible FP16
output contract.

```mermaid
flowchart TD
    A["packed_attn"] --> B{"BF16, four query heads per KV head, and at least 32,384 packed tokens?"}
    B -->|Yes| C["96-token matrix tile"]
    B -->|No| D["48-token scalar tile with FP32 value scratch"]
    C --> E["FP32 merge of tile outputs and normalizers"]
    D --> E
```

The native paired timing probe is reproducible with:

```sh
BASE_CHECKOUT=/tmp/gptqmodel-sealkv-prefix-f5ef10bc
git worktree add --detach "$BASE_CHECKOUT" f5ef10bc23aff79d448aefd96cc9d016390588fb
PYTHONPATH=. python scripts/benchmark_sealkv_mlx_attention.py \
  "$BASE_CHECKOUT/gptqmodel/utils/sealkv_mlx_attention.py"
```

The probe compares 32K and 64K contexts with resident operands, five warmups,
and 31 alternating synchronized runs. BF16 changed only within run noise
because both sides use the same BF16 dispatch. The native Metal validation
records the FP16 penalty and final fixed-run timings in pull request #9365.

### SealKV MLX update failure and retry

`SealKVMlxCache.update_and_fetch()` stages the next sink, packed, tail or
compacted chunk and constructs the complete K/V readout. Before issue #9495,
the cache already published `_chunks` and advanced `offset` before caller-side
`mx.eval` ran. A compilation, allocation or Metal launch failure could then
leave the cache ahead of its valid state. The [current update
implementation](../gptqmodel/utils/sealkv_mlx_cache.py) evaluates the complete
readout first and publishes only after it succeeds, matching `attend_packed()`
and `TurboQuantMlxCache.update_and_fetch()`.

| Evaluation boundary | Previous flow | Current flow |
| --- | --- | --- |
| First update fails | Cache already contains the input K/V chunk and reports its tokens | Cache remains empty with offset zero |
| Later update fails | Prior chunks remain beside an unpublished-looking staged chunk in the committed list | Only prior committed chunks and offset remain |
| Caller retries | Retry appends after phantom tokens | Retry stages and commits the same tokens once |

```mermaid
flowchart TD
    A[Committed cache state] --> B[Stage sink, packed, tail or compacted chunk]
    B --> C[Build complete K and V readout]
    C --> D{Metal evaluation succeeds}
    D -->|yes| E[Commit chunks and offset]
    E --> F[Return K and V]
    D -->|no| G[Discard staged references]
    G --> A
```

The regression injects evaluation failure on both the empty and warm cache,
asserts that `_chunks` and `offset` do not move, and verifies that a valid retry
commits the tokens once.

The tested FP32 cache outputs match the Torch
`SealKVLayer` for 2-, 3- and 4-bit payloads with the stock and rate-specific
codebooks. Sliding-window models are rejected because the SealKV window
would conflict with the model's own cache policy.

For Qwen3 generation, GPT-QModel also supports packed Metal attention at
4K or longer with a 128-wide head and K2V2 or K3V2. A generation-scoped view
shares the Qwen3 weights and rotary modules. Eligible BF16 or FP16 decode
steps rotate the query and compute attention on the FP32 coefficients read
from packed rows. Metal includes the protected regions in the same tile
launch and rotates the merged value back before projection. Prefill,
explicit masks and other geometries use the original MLX attention path.
See the [packed attention implementation](../gptqmodel/utils/sealkv_mlx_attention.py).

```mermaid
flowchart LR
    G["mlx_generate with SealKV"] --> V["Qwen3 generation view"]
    V --> E{"Eligible single-token decode"}
    E -->|Yes| P["SealKVMlxCache.attend_packed"]
    P --> M["Merge packed tile and protected-region outputs"]
    E -->|No| R["Cache replay and MLX attention"]
```

| Cache step | Context | Torch CPU | MLX Metal | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Seal + materialize 400 tokens | 128 sink | 128.2 ms | **44.4 ms** | **2.9x** |
| Decode 1 token | 528 | 17.0 ms | **0.25 ms** | **68x** |

Measured at head width 128, 2 KV heads, 4-bit keys and values. Sealing batches
all 16-token blocks into one MLX encode pass instead of one launch per block.

### Two-direction fit timing against native K2V2

Warm per-layer medians on an Apple M5 Ultra, batch size 1. Cache build measures prompt encoding. Decode measures 128 subsequent one-token cache updates and attention calls, including incremental seals.

| KV context | Cache build, native → fit (ms) | 128 decode steps, native → fit (ms) |
|---|---:|---:|
| 32K | 15.78 → 17.25 | 47.59 → 47.57 |
| 64K | 31.31 → 34.66 | 72.68 → 73.53 |
| 128K | 62.57 → 69.31 | 119.40 → 121.36 |

The fit added about 10–11% to cache construction. Decode totals ranged from roughly even to 1.6% higher in this single-layer benchmark. Run-to-run variation can be hard to distinguish from a difference that small. Longer continuations spread the one-time prompt encoding cost over more tokens. Further kernel fusion could reduce the work for prompt encoding and incremental seals. [Benchmark setup and results](https://github.com/ModelCloud/GPTQModel/pull/9416)

### TurboQuant cache on Metal

`TurboQuantMlxCache` implements the runtime TurboQuant KV policy on the MLX
backend. Codebooks and Hadamard signs are solved once on the CPU; the per-token
MSE quantization, QJL residual, bit packing and readout run on Metal. The cache
keeps the Torch layout (packed indices, FP32 RMS, optional frozen key mean) and
materializes keys and values for the stock `mlx_lm` attention path.

| Cache step | Context | Torch CPU | MLX Metal | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Append + materialize 400 tokens | 128-token prefix | 11.7 ms | **3.3 ms** | **3.5x** |
| Decode 1 token | 528 | 4.36 ms | **0.86 ms** | **5.1x** |

Materialized K/V matches the Torch `TurboQuantLayer` within `1e-6` for 2/3/4-bit
payloads, `beta`/`gaussian` codebooks, QJL on/off and key centering on/off.
Sliding-window models are rejected. See
[TurboQuant](turboquant.md#turboquant-on-apple-silicon).

### NF12 linear dispatch

`MlxNF12Linear` runs packed inference through `mx.fast.metal_kernel`, with
runtime Metal compilation and no Xcode dependency. It uses the packed
checkpoint, escapes and exponent base directly. The TensorOps kernel and
shape thresholds come from [NF12 PR #13](https://github.com/dphnAI/nf12/pull/13).

| Workload | Previous route | Current route |
| --- | --- | --- |
| 1–4 tokens | SIMD dot products | SIMD dot products |
| 5–16 tokens | Register MMA | TensorOps for eligible 16-token calls, otherwise register MMA |
| 17 or more tokens | Sliced decode and MLX matmul | TensorOps for eligible FP16 and BF16 prefill, register MMA for narrow FP32 routers, otherwise sliced decode and MLX matmul |

```mermaid
flowchart TD
    A["MlxNF12Linear.__call__ or MlxNF12Embedding.as_linear"] --> B{"_project validates input"}
    B -->|Invalid| E[Raise ValueError]
    B -->|Empty| Z[Return empty output]
    B -->|Valid| C{"_linear_route · shape, dtype and Metal capability"}
    C -->|Eligible prefill| T["_tensor_prefill"]
    C -->|Short calls or narrow FP32 routers| G["_fused_linear"]
    C -->|Other larger calls| D["_decode_matmul"]
    T --> O[Restore activation dtype and leading dimensions]
    G --> O
    D --> O
```

TensorOps requires macOS 27 or later and Metal's Apple10 GPU family. Each
SIMD group decodes a BF16 tile and feeds it directly to the matrix units.
The kernel preserves FP16 or BF16 activation storage, reduces split-K in FP32
in a fixed order and applies bias before rounding. Narrow router projections
with fewer than 512 outputs are eligible at 17–128 tokens and 2048–8192 inputs.
On M5 Ultra, selected projections use 32- or 64-output TensorOps tiles and
tune the SIMD group count and split-K to the shape. The tiles still read the
canonical 16 × 64 packed super-atoms.
FP32 router prefill uses register MMA to preserve the activation mantissa.
The decode fallback uses temporary
slices of up to 64 MiB per slice, using BF16 math for matching BF16 activations
and bias and FP32 operands otherwise.

MACaQ folds its diagonal pre-scale and 32-wide block Hadamard into one Metal
dispatch instead of a multiply plus a batched matmul, which removes an
intermediate activation buffer and one dispatch per layer at the token counts
that matter for decode and small-batch prefill.

### NF12 embedding layouts on MLX Metal

| Weight use | Canonical embedding path | Layout selected by `from_weight` on M5 Ultra |
| --- | --- | --- |
| Tied token embedding and output head | One shared 16 × 64 table | One shared 16 × 64 table, with `as_linear` for the output head |
| Untied token embedding | 16 × 64 | Row-major blocks of 64 columns, with a separate output head |

Lookups read all columns of a handful of token rows, often at scattered
vocabulary positions. A row-major block holds 64 columns of one row in 96
contiguous bytes. The Metal gather uses those blocks to avoid loading packed
groups shared with other rows. A vocabulary projection reads every output row
and works on neighboring rows together. The 16 × 64 format lets a SIMD group
load and decode those rows cooperatively for TensorOps. Keep that format for
all linear weights, including untied output heads.

Use `MlxNF12Embedding.from_weight` with a canonical
`gptqmodel_nfx.nf12.NF12Weight` and pass `tied=True` if the model calls the embedding
module's `as_linear` method for logits.

```python
from gptqmodel.nn_modules.qlinear.mlx_nf12 import MlxNF12Embedding

# Each weight is a canonical gptqmodel_nfx.nf12.NF12Weight.
shared = MlxNF12Embedding.from_weight(tied_weight, tied=True)
untied = MlxNF12Embedding.from_weight(input_weight, tied=False)

token_vectors = untied(token_ids)
logits = shared.as_linear(hidden_states)
```

```mermaid
flowchart TD
    W[Canonical NF12Weight] --> F[MlxNF12Embedding.from_weight]
    F --> R{"Untied on M5 Ultra?"}
    R -->|Yes| P[rowmajor_pack_cpu]
    P --> G[Row-major Metal gather]
    G -->|as_linear requested| E[Raise ValueError]
    R -->|No| C[Canonical Metal gather]
    C -->|Shared table used for logits| L[as_linear]
```

The untied path repacks once at load time and retains a single packed table
plus the split escape records, including any extra records for metadata that
collides with the escape marker. Other Metal devices use canonical storage.
Both gather variants return BF16 and give a `+0.0` row for an out-of-range ID.
They use a custom Metal gather kernel. TensorOps is used in eligible
projections. The row-major layout is runtime storage. Keep canonical tensors
for checkpoint interchange. Dense embeddings keep their original loading path.

On an M5 Ultra, five synthetic NF12 tables with widths of 2,048 to 8,192
columns were **1.50×** faster at 2,048 random IDs on geometric mean, with a
range of **1.43–1.70×** versus the canonical gather on `main`. At one or 32
IDs, geometric mean latency was within 2%. For a 128,256 × 4,096 table,
the one-time CPU repack and MLX transfer took about 0.71 seconds.

### Measured Metal result

One 4096x4096 BF16 layer on an M5 Ultra (36-core CPU, 256 GiB unified memory),
median of 20 timed repetitions after three warmups, against the portable Torch
MPS path for the same packed checkpoint:

| Format | Rows | Torch MPS | MLX Metal | Speedup |
| --- | ---: | ---: | ---: | ---: |
| MACaQ W4A16 | 1 | 4.46 ms | 0.26 ms | 17x |
| MACaQ W4A16 | 512 | 3.67 ms | 0.46 ms | 8x |
| MACaQ W4A4 | 1 | 4.46 ms | 0.24 ms | 19x |
| MACaQ W4A4 | 512 | 5.45 ms | 0.47 ms | 12x |
| NF12 | 1 | 5.10 ms | 0.26 ms | 20x |
| NF12 | 512 | 5.17 ms | 0.50 ms | 10x |

The NF12 prefill number is dominated by the decode pass: at this layer size a
32 MB elementwise pass already takes 0.27 ms on this GPU, so the fused
single-row kernel and the decode both sit at the small-workload floor rather
than at the 650 GB/s the device reaches on 512 MB working sets.

### Small-token result (4, 8 and 16 rows)

One 4096 -> 14336 BF16 projection on the same M5 Ultra, best of five
50-repetition trials, against the previous dispatch for the same packed
checkpoint:

| Format | Rows | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| NF12 | 4 | 0.45 ms | 0.29 ms | 1.5x |
| NF12 | 8 | 0.49 ms | 0.30 ms | 1.6x |
| NF12 | 16 | 0.39 ms | 0.31 ms | 1.2x |
| MACaQ W4A4 | 8 | 0.11 ms | 0.09 ms | 1.1x |
| MACaQ W4A16 | 8 | 0.10 ms | 0.09 ms | 1.1x |

The NF12 gain is a traffic reduction, not a tuning artifact: the previous path
moved 88 MB of packed weights plus a 117 MB dense BF16 write and a 117 MB read
per layer, while the packed paths move only the 88 MB of packed weights. That
ratio is why a packed path is the default through 16 tokens: on a
bandwidth-limited M1-class GPU the same layer is bandwidth-bound, so the path
that avoids the dense round trip wins by the full traffic ratio rather than the
1.2-1.6x an M5 Ultra shows at its much higher bandwidth. The later
decode-plus-dot kernel replaced the fused tile for 1..15 rows on this host,
because it keeps the same traffic without paying a barrier per super-atom; the
tile now covers exactly 16 rows on wide outputs. Above 16 tokens the padded MMA
tile re-reads the packed stream per token block and the dense matmul becomes
compute-bound, so the decode-plus-matmul path takes over.

## Exact-FP32 Metal linear algebra for the Hessian

Every GPTQ-style quantizer solves one dense Hessian per module, and almost all
of that time is linear algebra. `torch.linalg` on MPS is uneven: Apple's
Cholesky is quick, but `cholesky_inverse` costs about twice as much as the
factorization it inverts, and the classic GPTQ factor needs *both*:

```python
H = torch.linalg.cholesky(H)          # probe
H = torch.cholesky_inverse(H)         # the expensive half
H = torch.linalg.cholesky(H, upper=True)
```

`gptqmodel/utils/mlx_linalg.py` replaces that tail on Apple Silicon. It does
not use `mx.linalg`, which is CPU-only in MLX 0.32.5, and it does not use
`mx.matmul`, which runs its FP32 accumulation in reduced precision on Apple
GPUs (a 4096-wide product is off by `7.7e-4` relative to FP64 -- far too
coarse for a factorization). Instead:

* `fp32_gemm` builds every product from `simdgroup_matrix<float>` tiles and is
  **bit-identical** to `torch` CPU FP32 matmul at every shape tested. Its
  operands are staged with one 16-byte `float4` load per thread instead of four
  4-byte loads, which is 1.2-1.5x faster and leaves the values, and the order
  they reach the accumulators, untouched.
* `inverse_lower` inverts a lower-triangular factor with a divide-and-conquer
  recursion over those GEMMs plus one batched diagonal-block kernel. The
  recursion stops at 64-wide blocks, which is twice the GEMM tile: the
  substitution is sequential in the block width, so a wider base case costs
  more than the recursion level it removes, while 64 halves the number of
  GEMM dispatches (254 to 126 at 4096 rows).
* Levels at or below 512 rows run *batched*. Node count doubles as the
  recursion narrows, so those levels hold 56 of the 127 nodes at 4096 rows, and
  merging a level into one GEMM pair plus one assembly replaces three launches
  per node with three per level. The triangular inverse drops from 190 Metal
  launches to 31 at 4096 rows (46 to 13 at 1024, 94 to 19 at 2048) with the
  identical arithmetic: each node's tiles still accumulate over `k` in the same
  order, so the result is bit-for-bit the recursion's.
* `inverse_cholesky_factor` returns the GPTQ factor `U` with `U^T U = H^-1`,
  `U` upper triangular. The reversal identity

      `chol_upper(H^-1) = P @ inv(chol_lower(P @ H @ P)) @ P`

  (`P` the anti-diagonal permutation) collapses the three-factorization
  sequence into one Cholesky plus one Metal triangular inverse. The identity is
  exact: it matches the torch chain to `1e-16` in FP64.

### Accuracy

Accuracy is checked against a float64 reference, which is the only baseline
that can rank two FP32 paths. The Metal factor is roughly 3.5x closer to the
FP64 result than the torch MPS sequence, because it never forms the explicit
inverse that `cholesky_inverse` rounds.

| Hessian | Torch MPS vs FP64 | Metal vs FP64 | Metal vs Torch MPS |
| --- | ---: | ---: | ---: |
| 1024x1024 | 4.2e-7 | **1.5e-7** | 4.4e-7 |
| 2048x2048 | 5.8e-7 | **1.9e-7** | 6.1e-7 |
| 4096x4096 | 8.6e-7 | **2.4e-7** | 8.9e-7 |

The triangular inverse alone reproduces `torch.linalg.solve_triangular(L, I)`:
`||L @ X - I|| = 4.4e-8` at 64 rows and `3.8e-7` at 4096.

### Speed

Full `recover_damped_hessian_factor` (positive-definiteness probe plus the
inverse), median of 15 warm runs on M5 Ultra:

| Hessian | Torch MPS | Metal | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024 | 4.09 ms | **2.61 ms** | **1.57x** |
| 2048x2048 | 8.80 ms | **4.41 ms** | **2.00x** |
| 4096x4096 | 24.76 ms | **11.28 ms** | **2.19x** |

The triangular inverse on its own takes 4.2 ms at 4096 rows (5.5 ms before the
narrow levels were batched), against a 2.5 ms floor for the exact-FP32 GEMMs it
issues (46 GFLOP at the 18 TF the kernel reaches on a 4096-wide product). The
remainder is block assembly, which overlaps the GEMMs rather than adding to
them. At 1024 and 2048 rows the inverse takes 0.65 ms and 1.26 ms, 1.17x and
1.21x the depth-first walk.

### Memory

The inverse is one lazy graph, so every recursion level's assembled block
stays alive until the final evaluation and the assembly, not the GEMMs, sets
the peak footprint. Three things keep that graph small:

* Each node writes `[[left, 0], [corner, right]]` with one fused kernel
  instead of a zero block plus two concatenations.
* From 4096 rows the root evaluates its two halves before the corner GEMM.
  That retires every level below it for the price of one sync; it is a loss
  below 4096, so smaller factors keep the fully lazy graph.
* The anti-diagonal permutation `P @ X @ P` is folded into the last assembly
  launch, so the factor arrives already reversed and never costs a second
  full-size buffer on the torch side.
* Only the level stacks that the depth-first walk reads stay resident once the
  batched pass is done, so batching the narrow levels adds one 512-wide stack
  (4 MB at 4096 rows) rather than the whole bottom of the tree.
* ATen returns the Cholesky factor as a transposed view, so its contiguous
  buffer holds the *upper* factor. The hand-off takes `factor.mT` (which is
  contiguous) and the kernels read it transposed, which removes a full-size
  copy of the factor that used to sit between torch and MLX.

| Hessian | Metal peak before | after | Torch live peak before | after |
| --- | ---: | ---: | ---: | ---: |
| 4096x4096 | 198 MB | **145 MB** | 256 MB | **192 MB** |
| 8192x8192 | 843 MB | **578 MB** | 1024 MB | **768 MB** |

A full 4096x4096 GPTQ layer peaks 55 MB lower on the torch side (349 ->
295 MB). The remaining torch peak is the Cholesky input permutation --
`chol_lower(P @ H @ P)` needs a reversed copy of the Hessian, and it is live
at the same time as the factorization, so it cannot be folded away.

The zero-copy hand-off matters most where the Hessian is wide. Peak allocation
for `quantize()` on a projection whose input width dwarfs its output:

| Projection | Live peak before | after | Driver peak before | after |
| --- | ---: | ---: | ---: | ---: |
| 8192 -> 4096 | 961 MB | **737 MB** | 2960 MB | 2959 MB |
| 11008 -> 8192 | 1910 MB | **1598 MB** | 4721 MB | 4718 MB |
| 16384 -> 8192 | 4098 MB | **3842 MB** | 10206 MB | **9174 MB** |

The driver figure is the allocator's high-water mark, so the 1 GB copy that a
16384-wide factor used to make is the 1 GB that disappears from it.

The fused assembly also removes 126 launches. The root evaluation costs about
1% at 4096 rows and nothing below that.

Reproduce with `.venv/bin/python -m tests.benchmark_mlx_linalg_mps --verify`.
The float64 reference goes through
[`cholesky_upper`](../gptqmodel/utils/torch_linalg.py) because macOS
Accelerate corrupts the heap on its raw `uplo='U'` path; see
[the write-up](macos-accelerate-upper-cholesky.md).

### Host Hessians

Apple silicon shares one memory pool between the CPU and the GPU, so a
CPU-resident Hessian can take the same path: the matrix is staged to MPS for
the factorization and the factor is moved back. The staging copy is a
page-table update (0.9 ms for a 4096x4096 FP32 matrix), and the MPS Cholesky
plus the Metal inverse still beat the CPU LAPACK chain by a wide margin. The
factor is FP32 and returns on the caller's device, so nothing downstream
changes.

The host path engages from 768 rows. That is a deliberately thin margin: the
staging hand-off costs about what the shorter LAPACK chain saves, so 768 rows
measures 1.03-1.15x end to end. It is the floor because 768 is the Qwen3-MoE
expert width, and keeping those Hessians on the native kernels is worth more
than the last few percent. The factorization itself also runs on the JIT
kernel up to 1536 rows, which is what lifts 1024 from break-even to 1.67x.

| Hessian | Torch CPU vs FP64 | Metal vs FP64 | Metal vs Torch CPU |
| --- | ---: | ---: | ---: |
| 1024x1024 | 5.7e-7 | 5.7e-7 | 0.0 |
| 2048x2048 | 8.1e-7 | **1.9e-7** | 8.3e-7 |
| 4096x4096 | 1.1e-6 | **2.4e-7** | 1.2e-6 |

Full `recover_damped_hessian_factor`, median of 15 warm runs on M5 Ultra:

| Hessian | Torch CPU | Metal | Speedup |
| --- | ---: | ---: | ---: |
| 768x768 | 2.82 ms | 2.47 ms | 1.14x |
| 1024x1024 | 5.86 ms | **3.50 ms** | **1.67x** |
| 2048x2048 | 32.18 ms | **7.07 ms** | **4.55x** |
| 4096x4096 | 179.29 ms | **24.63 ms** | **7.28x** |

Reproduce with `.venv/bin/python -m tests.benchmark_mlx_linalg_mps --host --verify`.

### Where it runs

`recover_damped_hessian_factor` is shared by GPTQ, QQQ, Tetra and FITQ, so all
four pick the Metal factor up at once. NVFP4 (`_damped_inverse_factor`) and
VPTQ (`_inverse_hessian_cholesky`) call the same primitive for their Hessian
inverses, and VPTQ's damp no longer calls `float64` on MPS. The Tenstorrent
block-float GPTQ solve (`_inverse_upper_factor` in
`gptqmodel/utils/tt_blockfloat_quant.py`) uses it for its FP32 Hessian and
keeps the `inv` plus upper Cholesky pair only as the fallback.

The Metal path only engages when the matrix is FP32, exactly symmetric and a
multiple of 32 wide, at least 1024 rows on MPS or 768 rows on the host. Anything
else -- an asymmetric Hessian, where mirroring would read the other triangle,
or an unaligned one, which the triangular inverse cannot tile -- falls back to
the torch sequence, so the factor stays reproducible. Set
`KernelConfig(metal_linalg=False)` to force the torch path. A factor that turns
non-finite raises `torch._C._LinAlgError`, exactly like `cholesky_inverse`, so
the damp-retry walk selects the same `damp` value on both paths.

## Not in scope

The custom MLX runtime classes (`MlxGPTQLinear`, `MlxGroup16Linear`,
`MlxParoLinear`, `MlxQQQLinear`, `MlxGGUFLinear`) are still
used by the in-process `GPTQModel.load(backend="mlx")` path, as are
`MacaqMlxQuantLinear` and `NF12MlxQuantLinear`. Conversion for a stock
`mlx_lm` checkpoint no longer depends on them: the backend's
`stock_compatible=True` conversion (`_convert_gptq_to_mlx_weights`) emits the stock
`mlx_lm` layout described above. Checkpoints written by earlier versions with
`*.linear.*` keys and the `_gptqmodel_custom_mlx_runtime` flag still require
the GPT-QModel MLX loader.

FP8 is not part of the MLX runtime: the invented Metal FP8 kernels and their
loader were removed. `_build_mlx_model_from_checkpoint` rejects `FORMAT.FP8`
before conversion, so production MXFP8/NVFP8 checkpoints load through the
Torch backend.

## RoPE configuration (transformers 5)

transformers 5 stores the rotary setup as `rope_parameters` and omits the
top-level `rope_theta` / `rope_scaling` pair. Most `mlx_lm` architectures only
read the flat pair, so a config forwarded unchanged makes the converted or
in-process MLX model run with `rope_theta=10000` and no scaling, silently
changing its positional encoding.

`gptqmodel/utils/mlx_rope.py` translates the fields before the MLX model is
built and before the converted `config.json` is written:

| Source (`rope_parameters`) | Emitted |
| --- | --- |
| `rope_theta` | top-level `rope_theta` |
| `rope_type` other than `default`, plus `factor`, `high_freq_factor`, `low_freq_factor`, `original_max_position_embeddings`, `partial_rotary_factor` | top-level `rope_scaling` |
| `rope_type: default` | no `rope_scaling` |
| per-layer-type dicts (`full_attention` / `sliding_attention`) | collapsed when every type agrees; `ValueError` otherwise |
| `rope_parameters` itself | kept, for architectures such as `qwen3` that read it |

A `rope_parameters` mapping without `rope_theta` logs a warning instead of
silently accepting mlx-lm's 10000 default. `qwen3` configs are left untouched
because their `ModelArgs` read the nested form directly.

## Reference-only quantization modules

Two modules under `gptqmodel/quantization/` implement an MLX algorithm but are
**not imported by the quantization pipeline**. They are kept as reference
implementations and exercised only by their own tests and benchmarks, so their
presence must not be read as "this method is MLX-accelerated on Apple silicon".

| Module | State | Why it is not wired |
| --- | --- | --- |
| `mlx_gptaq.py` | reference only | Superseded by the row-parallel Metal block update used by `gptaq.py` (`_mlx_gptaq_block_supported`). The whole-weight MLX pass runs the inter-group propagation in MLX while the production path keeps it in Torch, so the two disagree by up to ~3.7e-7 once the propagation spans groups. |
| `mlx_exl3_pipeline.py` | reference only | `gptqmodel/looper/exllamav3_processor.py` rejects non-CUDA targets (`EXL3 quantization requires CUDA/HIP execution.`). The module matches a Torch reimplementation, not the CUDA trellis, so enabling it would make an EXL3 checkpoint depend on the host that produced it. |

Wiring either one is a checkpoint-reproducibility decision, not a dispatch
change: a quantized EXL3 or GPTAQ checkpoint must decode identically regardless
of the host that quantized it. Until that is settled, the CUDA/Torch paths
remain the only production encoders.
