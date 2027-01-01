# MixLLM

MixLLM assigns mixed precision across **output channels** of a linear layer.
GPT-QModel uses the global precision search from [MixLLM §3.2](https://arxiv.org/html/2412.14590v2#S3.SS2)
with its own `mixllm-v1` checkpoint layout. The reference implementation
uses hardware-specific packing and supports quantized activations. GPT-QModel
uses weight-only quantization, a weight-space clipping objective, and a
portable Torch forward. The released checkpoints use a separate format.

* [MixLLM: LLM Quantization with Global Mixed-precision between Output-features and Highly-efficient System Design](https://arxiv.org/abs/2412.14590v2)
  by Zhen Zheng, Xiaonan Song, and Chuanjie Liu. [Citation and BibTeX](citations.md#citations)
* Reference implementation [microsoft/MixLLM](https://github.com/microsoft/MixLLM)
  ([commit 0026351](https://github.com/microsoft/MixLLM/tree/00263510f9760d3a1d958a388e0e7c25961a7d59)).

## Method

1. Run one calibration backward pass per sequence. For every quantized
   projection, form the weight gradient `G` from its input and output gradient,
   and evaluate the first-order plus second-order salience of each output row
   against the fixed 4-bit RTN delta:
    `S_c = mean_d |u_d + u_d^2 / 2|`, `u_d = g_d^T delta_c`.
   Combine all calls to a shared projection within a sequence before applying
   the nonlinear score. A sequence that bypasses a projection contributes zero.
   Excluded target IDs are masked in the loss. Earlier positions still contribute
   to the gradient when later retained predictions depend on them.
2. Rank all output rows globally (stable descending order; ties resolve by
   module order and row index) and promote `high_percent` of them to 8-bit.
3. Quantize high rows with symmetric 8-bit group-128 grids. Quantize remaining
   rows with asymmetric 4-bit group-128 grids and a 0.80–1.00 clipping search
   scored by per-group weight error. One-sided groups pin their zero point at
   the interval boundary so distinct weights do not collapse.
4. Store both row sets in original row order: packed 4-bit codes, FP16 scales,
   uint8 zeros, int8 codes, and int32 original row indices.

The 4-bit fit uses group-wise RTN with clipping. The 8-bit fit uses symmetric
RTN. Both use the FP16 scale that is written to the checkpoint.

## Quantization and load flow

| Stage | Uniform W4 | MixLLM with mixed precision |
| --- | --- | --- |
| Allocation | Every selected row receives four-bit codes. | The dense calibration model runs one backward pass per sequence. A stable global ranking sets the W8 row indices. |
| Packing | Each projection stores a single W4 row set. | The projection stores disjoint W4 and W8 row sets with their original output indices. |
| Inference | The W4 decoder reduces over all input features. | Each tile reduces over all input features. The result is scattered to the corresponding output rows before bias and the final cast. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["collect_mixllm_scores"]
    B -->|observed projections| C["select_high_rows"]
    B -->|missing or nonfinite scores| X["MixLLMGradientError"]
    C --> D["MixLLMProcessor"]
    D --> E["MixLLM.quantize"]
    E --> F["MixLLMLinear.pack"]
    F --> G["GPTQModel.save"]
    G --> H["GPTQModel.load"]
    H --> I["MixLLMLinear.forward"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111
    class X failure
```

Calibration starts with the dense model on a single resident device or a
checkpoint-backed shell. The calibration device must fit the dense model and
one sequence's backward graph. The fixed quantization deltas stay on the host
until consumed. Disk offload applies to the following layer-wise quantization.

## Layout and size

`mixllm-v1` per projection with `L` low rows, `H` high rows, `K` inputs,
`J = K / 128` groups:

- `mixllm_w4_codes`: `uint8 [L, K/2]`, low nibble first (even column), high
  nibble second (odd column).
- `mixllm_w4_scales`: `float16 [L, J]`, `mixllm_w4_zeros`: `uint8 [L, J]`.
- `mixllm_w8_codes`: `int8 [H, K]`, `mixllm_w8_scales`: `float16 [H, J]`.
- `mixllm_w4_indices`, `mixllm_w8_indices`: `int32` original row indices.

Physical payload bytes are
`L*(K/2 + 3*J + 4) + H*(K + 2*J + 4)`. Metadata and file headers are excluded;
bias is stored once when present. Divide eight times the payload bytes by
`(L + H) * K` to obtain stored bits per quantized projection weight.

## Config and runtime

```python
from gptqmodel import GPTQModel
from gptqmodel.quantization.config import MixLLMConfig

def load_for_mixllm(model_path):
    config = MixLLMConfig(bits=4, high_bits=8, high_percent=10, group_size=128)
    return GPTQModel.load(model_path, quantization=config)
```

| Runtime contract | MixLLM Torch |
| --- | --- |
| Operation | Decode W4 and W8 weight tiles, multiply in FP32, scatter output rows, add canonical bias in FP32, and cast to the input dtype. Forward decodes directly to FP32; other requested dtypes decode in FP64 and cast. |
| Dispatch | `METHOD.MIXLLM` with `FORMAT.MIXLLM` selects `BACKEND.MIXLLM_TORCH` under AUTO or by explicit backend. CPU, CUDA and ROCm support FP16, BF16 and FP32 inputs. |
| Shapes | Decode batches of at most 16 rows use one FP32 staging pass; larger prefill batches chunk activation and partial-output planes at 16M FP32 elements. The input width is a positive multiple of 128. The output width has unit alignment. Empty batches bypass decode. |
| Layout | The row partitions above are used directly. Reshape accepts strided activations and the result follows the input batch dimensions. |
| Numerics | Each decoded weight is an integer times an FP16 scale, which is exactly representable in FP32. Compare forward with a dense FP64 reference rounded to the input dtype within floating-point GEMM tolerance. |
| Determinism | Row ties follow module and original row order. Each output row belongs to one partition and receives a single GEMM result. |
| Resources | Eager inference decodes at most one output-row tile of `2**20` values at a time. Prefill keeps one 16M-element FP32 activation chunk and writes the activation-dtype output directly. Quantization processes 3M-element FP64 row chunks and calibration scoring processes 1M-element FP64 row chunks. |
| Execution | Eager Torch on the current stream with packed state local to the layer's device. The first forward locks the input dtype. Autograd and graph capture are disabled for this path. |

## Memory and scratch

Quantization processes source rows in 3M-element FP64 chunks and writes the
packed code, scale, zero and replay planes directly, so no full-layer FP64
weight, decoded-row or selected-grid plane is materialized. The 4-bit clipping
search reuses one FP64 trial plane per candidate ratio. `low_bit_delta` and
the quantizer process row chunks of at most 3M FP64 elements; the collector
processes row chunks of at most 1M elements and never materializes a full
`[out_features, in_features]` weight gradient, delta plane or elementwise
product. Because the standard W4 delta is row-local, the collector evaluates
`low_bit_delta` on each bounded source-weight row slice during scoring instead
of retaining a full FP64 delta per projection. Arbitrary delta callbacks keep
the full-input precompute path.

The standard path trades delta recomputation per sequence for bounded host
memory and removes the CPU-to-device delta transfer. Scores and global row
choices remain bitwise identical to the full-plane path, including tied scores,
repeated calls and partial chunks.

`MixLLMLinear.forward` keeps the original single-cast FP32 staging for decode
batches of at most 16 rows. Larger prefill batches cast one activation chunk
of at most 16M FP32 elements (64 MiB), decode weight tiles of at most `2**20`
values, add the canonical FP32 bias gathered by original output-row index, and
write the activation-dtype output directly. No dense weight, decoded tile or
FP32 output plane survives the call, and no dense cache or environment switch
is added. Quantized payloads and salience scores are bitwise identical to the
full-plane path; large prefill chunks match the single-chunk and FP64-oracle
results within floating GEMM tolerance.

`MixLLMProcessor` builds the optional FP32 `w - wq` EoRA plane in 3M-element
row chunks, so the source and replay casts never coexist as full planes. When
EoRA is enabled, `state["wq"]` aliases the replay weight on its device and EoRA
stores the single CPU copy after applying its low-rank update. The codec
validates and packs 4-bit rows in 4M-element chunks with uint8 nibble
arithmetic instead of a full int64 plane, unpacks nibbles in place, and decodes
W4/W8 by scaling the cast plane in place. `salience_from_gradients` scores
1M-element output-row chunks, and the quantizer releases the last clipping
trial plane before allocating the unclipped fallback. Quantized payloads,
replay weights, decoded tiles and salience scores remain bitwise identical to
the full-plane path.

See [Kernel scratch lifecycle](kernel-scratch-lifecycle.md#mixllm-quantization-and-inference-scratch)
for the old/new flow diagrams and measured impact.

Scratch and parity coverage is in `tests/test_mixllm_memory.py`;
`scripts/bench_mixllm_memory.py` and `scripts/bench_mixllmscratch.py` measure
quantization, forward and processor/codec scratch against a baseline checkout.
