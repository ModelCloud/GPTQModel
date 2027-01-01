# SliM-LLM

SliM-LLM is a calibrated, weight-only mixed-precision quantizer that assigns
each input-channel group one of three widths around a base width `N`
(`N - 1`, `N`, or `N + 1`) and fits per-row affine parameters for every group.
GPT-QModel implements the method clean-room from the published algorithm and
defines the native `slim-llm-v1` checkpoint layout. No code or checkpoint
layout was copied from the authors' reference repository.

* Paper: [SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large
  Language Models](https://arxiv.org/abs/2405.14917v2) by Wei Huang, Haotong
  Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini,
  Michele Magno, Shiming Zhang, and Xiaojuan Qi.
* Reference implementation:
  [Aaronhuang-778/SliM-LLM](https://github.com/Aaronhuang-778/SliM-LLM)
  (commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`, license UNKNOWN).
* GPT-QModel implementation: `gptqmodel/quantization/slim_llm.py`,
  `gptqmodel/quantization/slim_llm_codec.py`,
  `gptqmodel/nn_modules/qlinear/slim_llm.py`, and
  `gptqmodel/looper/slim_llm_processor.py`.

SBA scores candidate projections with forward KL divergence
`KL(softmax(Y) || softmax(Y_p))`. The search includes the uniform allocation
`p = 0` alongside the mixed allocations in the paper's Algorithm 2, whose
pseudocode starts at `p = 1`. The solver uses a zero-inclusive affine grid
for widths above one bit and a mean-centered two-level codebook at one bit.
The native format uses FP16 scales and zeros. The reference AutoGPTQ layout
packs the affine zero points as integers.

## Flow

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["SlimLLMProcessor.preprocess"]
    B --> C["SlimLLM.add_batch"]
    C --> D["finalize_hessian"]
    C --> E["slim_activation"]
    D --> F["fit_slim_llm_weight"]
    E --> F
    F --> P["_inverse_hessian_factor"]
    P --> G["_select_slim_llm_bits"]
    G --> H["_fit_group_parameters"]
    H --> I["_encode_group_with_feedback"]
    I --> J["SlimLLMLinear.pack"]
    J --> K["Checkpoint slim-llm-v1"]
    K --> L["GPTQModel.load"]
    L --> M["SlimLLMLinear.forward"]
    M --> N["Bounded row-tile decode in FP32"]
```

## Method

For an `out_features x in_features` projection, input columns are partitioned
into contiguous groups of `group_size` columns (a final shorter group is
allowed). Every output row and every group shares one group width, while its
scale and zero point are per row.

### Group salience

Calibration activations accumulate the damped Hessian
`H = 2 X^T X / B`. With damping `d = damp_percent * mean(diag(H))`, the solver
factors `H + d I` and computes an upper factor `U` satisfying
`U^T U = (H + d I)^-1`. Group salience is the row-average importance

`S_g = mean_{j in g} (W_j^2 / U_{jj}^2)`.

For partially observed projections, dead input columns are zeroed before
fitting and their Hessian diagonal is filled with the live mean before damping.
SBA and feedback reuse the resulting factor. Groups are ordered by increasing
salience with stable tie ordering by original group index.

### Salience-Determined Bit Allocation (SBA)

For `G` groups and base width `N`, candidate `p` (`1 <= p <= floor(G / 2)`)
assigns `N - 1` bits to the `p` least-salient groups, `N + 1` bits to the `p`
most-salient groups, and `N` bits to the rest. The sum of group widths stays at
`G * N`. A shorter final group and per-group byte alignment can change the
physical code rate.

Each candidate weight is reconstructed with simple per-group rounding and
scored by the mean token KL divergence from the dense projection in FP32. The
baseline `p = 0` is the all-`N`-bit quantized projection, not the dense
projection. The smallest `p` with the lowest score wins; exact ties keep the
smaller `p`.

### Salience-Weighted Quantizer Calibration (SQC)

For each row and group with width `b > 1`, the solver uses the zero-inclusive
range `[a, c] = [min(0, min w), max(0, max w)]` and `M = 2^b - 1`. It searches
`tau` over `linspace(1 - tau_radius, 1 + tau_radius, 2 * tau_steps + 1)` for

`scale = tau * (c - a) / M`, `zero = round(-tau * a / scale)`,
`code = clamp(round(w / scale) + zero, 0, M)`.

The reconstruction error is weighted by `salience_weight` for entries more
than three standard deviations from the row-group mean and by one otherwise.
The first minimum in the candidate order wins. Zero-width rows store scale 1
and zero 0. One-bit groups use a two-level mean-centered codebook
(`zero = mean`, `scale = mean(|w - mean|)`, codes `0`/`1`).

### Error feedback

After fitting a group, columns are encoded sequentially with fixed parameters
and the stored FP16 scales and zeros. Each column error
`(w_j - q_j) / U_{jj}` is fed back into the remaining columns of the same
group and, in one aggregate update, into all later groups. The next group
refits its parameters against the updated working weight.

## Checkpoint layout (`slim-llm-v1`)

Each packed linear stores:

* `slim_codes`: flat `uint8` payload. Each group is byte-aligned and packed
  low-bit-first, row-major across output rows.
* `slim_bits`: `uint8`, shape `(G,)`, one width per input group.
* `slim_scales` and `slim_zeros`: `float16`, shape `(out_features, G)`.
* optional canonical `bias`: `float32`, shape `(out_features,)`.

For two-bit and wider groups the decoder evaluates `scale * (code - zero)`.
For one-bit groups the stored zero is the group center and the stored scale is
the half-distance, so the two levels decode to `zero - scale` and
`zero + scale`.

For `N` output rows, `K` input columns, and group byte lengths `L_g`, the
weight payload is `N * sum_g L_g + 4 * N * G + G` bytes. The stored bits per
weight include the packed codes, bit map, and FP16 parameters. Checkpoint
headers, configuration, unquantized layers, and bias are outside this payload
count.

## Inference and limits

`SlimLLMLinear` keeps only the packed buffers and bias. Forward decodes bounded
output-row tiles in FP32, performs one FP32 projection and bias addition, and
casts the result to the activation dtype. Decoded rows are released after the
reduction; there is no persistent dense weight cache.

The current implementation is a portable Torch decode path on CPU, CUDA, and
ROCm. It declares eager execution only: no graph capture, `torch.compile`, or
training is supported. `desc_act` and symmetric grids are not supported
(`desc_act=False`, `sym=False`). SliM-LLM+ gradient training and the
reference AutoGPTQ container format are out of scope.

## Memory and scratch

The solver reuses its owned FP32 working plane for the quantized replay weight,
keeps one mutable SBA candidate plane, packs each group into a preallocated
`uint8` payload, chunks SQC tau candidates by output rows (4M FP32 elements),
checks finiteness in 256K-element row chunks, and releases the damped Hessian
before the Cholesky inverse.  Group code buffers use `uint8` and `pack_codes`
bounds its code and bit-plane scratch with 2M-code row chunks, so packing
preserves the packed payload while avoiding full `int64`/`int32` planes.

`SlimLLMProcessor` stages the replay dtype cast or Conv1D transpose in bounded
row chunks directly into the module's existing weight storage (contiguous
same-dtype replay remains zero-copy), validates overflow before mutating the
parameter, and builds the optional EoRA FP32 `w - wq` plane in one owned buffer
with mixed-dtype in-place subtraction.  When EoRA is requested, `module.state`
aliases the device replay tensor instead of materializing a second full CPU
copy; EoRA or `submodule_finalize` moves the final copy to CPU.  `SlimLLM`
fills its bounded activation tensor directly on the device and computes the
quantization loss in place (`sub_`/`square_`), preserving bitwise loss values
without extra difference and square planes.

`SlimLLMLinear.forward` keeps the original full-width FP32 staging for decode
batches of at most 16 rows.  Larger prefill batches chunk activations at 4M FP32
elements, cap decoded weight tiles at 2M elements, reuse each decoded tile
across activation chunks, add the canonical FP32 bias per tile, and write the
activation-dtype output directly.  No dense weight cache or environment switch
is introduced.  See
[Kernel scratch lifecycle](kernel-scratch-lifecycle.md#slim-llm-solver-and-inference-scratch)
and [processor, replay and codec scratch](kernel-scratch-lifecycle.md#slim-llm-processor-replay-and-codec-scratch)
for the old/new flow diagrams, bounds, and measured impact.

## Configuration

```python
from gptqmodel import SlimLLMConfig

cfg = SlimLLMConfig(
    bits=3,              # base width: 2, 3, or 4
    group_size=128,
    use_sba=True,
    use_sqc=True,
    salience_weight=1.0,
    tau_radius=0.1,
    tau_steps=50,
    sba_tokens=512,
    layout_version="slim-llm-v1",
)
```

`use_sba=False` and `use_sqc=False` disable the corresponding stages for
ablations. `dynamic` overrides may set `bits` per layer. Load checkpoints with
`GPTQModel.load`.

## Validation

Unit coverage is in `tests/test_slim_llm_codec.py`,
`tests/test_slim_llm_solver.py`, `tests/test_slim_llm_config.py`,
`tests/test_slim_llm_linear.py`, `tests/test_slim_llm_memory.py`, and
`tests/test_slim_llm_e2e.py`.  `tests/test_slim_llm_memory.py` also pins the
bounded processor replay, `w - wq` difference, in-place loss and bit-plane
packing scratch on CPU and CUDA, including overflow, Conv1D and empty-row
controls.  `scripts/benchmark_slim_llm_ppl.py` compares
dense, RTN, GPTQ, SliM-LLM, and SBA/SQC ablations on the same calibration and
evaluation windows and reports WikiText-2 perplexity, stored BPW, and
checkpoint size. Calibration consumes the original token ID windows.
Evaluation reports scored next-token targets separately from the window size.
`scripts/bench_slim_llm_memory.py` measures solver and forward peak memory and
latency against a baseline checkout.
