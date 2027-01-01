# OmniQuant

OmniQuant is a calibrated weight-only quantization method for decoder blocks.
Following [arXiv:2308.13137v3](https://arxiv.org/abs/2308.13137v3), each block
freezes a full-precision copy of its weights, learns learnable weight clipping
(LWC) and equivalent linear transformations (LET), and then folds the learned
transformations into the live block before writing an ordinary GPTQ checkpoint.
GPT-QModel independently implements the method from the paper. We consulted
the [reference implementation](https://github.com/OpenGVLab/OmniQuant)
to check behavior and copied no code.

## Quantization flow

1. The processor captures the clean input stream (the full-precision prefix
   output) and the noisy input stream (the output of the already quantized
   prefix). The clean block output is the teacher target for the noisy block
   input.
2. For each decoder block it clones the pristine block into a float32 training
   copy. The copy replaces each linear projection with an affine fake-quant
   wrapper and, when LET is enabled, divides the norm outputs by the learned
   channel scale.
3. LET channel scales start from activation and weight peaks,
   `s = max(A, 1e-5)^alpha / max(B, 1e-5)^(1 - alpha)` with `alpha=0.5`.
   LWC clipping factors start from a sigmoid of `4.0`; the learned per-row,
   per-group lower and upper factors are applied to the group minimum and
   maximum.
4. AdamW updates LET and LWC parameters against the squared block-output error
   (`weight_decay=0.0`, no shuffle, no augmentation loss). Rounding uses a
   straight-through estimator.
5. The learned LET scales are folded into the pristine weights and the live
   layer's norms. The folded weights are encoded on the GPTQ affine grid with
   the learned LWC factors, then published through the standard GPTQ packer.

```mermaid
flowchart TD
    A[GPTQModel.quantize] --> B[Resolve model support and GPTQ layout]
    B -->|Unsupported model or options| X[Raise before weight mutation]
    B -->|Supported plan| C[OmniQuantProcessor captures clean targets and noisy inputs]
    C --> D[OmniQuantBlockTrainer trains LWC and optional LET]
    D --> E[Fold LET and reconstruct selected GPTQ codes]
    E --> F[Replay block in the live dtype]
    E --> G[GPTQProcessor packs the FP32 reconstruction]
    F -->|Next block| C
    G --> H[Save with the resolved GPTQ layout]
```

| Stage | GPTQ | OmniQuant |
| --- | --- | --- |
| Selection | Uses per-projection calibration statistics for a Hessian-based solve | Trains LWC and optional LET against the clean decoder-block output |
| Packing | Packs the selected affine grid and writes the configured GPTQ layout | Sends the exact FP32 reconstruction of OmniQuant's selected codes through the same packer and retains the configured layout |

## Grid and single-sided groups

The paper's Eq. 2 uses `h = (u - l) / (2^N - 1)`, `z = -round(l / h)`, and
encodes `clamp(round(w / h) + z, 0, 2^N - 1)`. When a group is entirely positive
or entirely negative, that zero point lies outside the standard GPTQ code
domain. To reuse the GPTQ storage layout and kernels without a new format, this
implementation extends each interval to include zero before computing `h` and
`z`:

```
low  = min(beta * group_min, 0)
high = max(gamma * group_max, 0)
```

For groups that straddle zero, this is identical to Eq. 2. For one-sided groups
the interval includes the origin so the zero point stays in `[0, 2^N - 1]` and
the resulting affine grid remains compatible with GPTQ checkpoints. The zero
point is additionally clamped to the code domain. For FP16 replay, code
selection also bounds the decoded weights on both the training grid and the
grid after FP16 scale storage. Partial trailing groups use
only their valid columns for the minimum and maximum rather than padding with
zeros.

## Equivalent transformations

This release implements the scaling-only weight-only form of LET (no shift and
no Q/K scaling):

- the first decoder norm is scaled into the Q, K, and V input columns;
- the post-attention norm is scaled into the gate and up input columns;
- the value projection rows and bias are scaled into the output projection
  input columns, with grouped-query value heads repeated consistently;
- `down` receives no transformation.

The folded layer is mathematically equivalent to the pristine block when LET
is disabled or before fake quantization. No persistent dense or dequantized
weight copy is kept after quantization.

## Configuration

`OmniQuantConfig` defaults to 4-bit asymmetric weights, group size 128,
`lwc=True`, `let=False`, 20 epochs, `lwc_lr=1e-2`, `let_lr=1e-2`,
`alpha=0.5`, and `weight_decay=0.0`. All learning settings are configurable.
Bits 2 through 8 are supported; 5-, 6-, and 7-bit plans select the planar GPTQ
layout. `group_size=-1` uses one group per row.

The following are rejected rather than silently ignored: symmetric grids,
`desc_act`, LM-head quantization, activation quantization (W4A4 or any
activation policy), rotation, preprocessors, smoothers, EoRA adapters,
`mock_quantization`, static groups, activation-group reordering,
peer-to-peer placement, and the GPTQ-family auxiliary solvers
(`gptaq`, `foem`, `rescomp`, `g2ptq`, `jointq`, `moequant`, `qep`, `lpcd`,
`gsq`, `gsq_training`, `magr`, `qronos`). `offload_to_disk=True` is disabled
with a warning because block optimization needs resident decoder blocks.
Per-layer `dynamic` overrides may only set `bits`.

OmniQuant does not support checkpoint resume because block optimizer state is
not resumable across layer boundaries. It runs on one quantization device.

## Model scope

The first release supports the native `llama` and `qwen2` definitions, which
provide the plain two-norm decoder layout this processor expects. Other model
types are rejected before any weight is modified. OPT, Mixtral, Falcon, and
other layouts are not covered.

## Storage

The exported checkpoint uses the existing GPTQ packing contract and declares
`quant_method: gptq` and `method: omniquant`. The default layout is `gptq`.
The writer preserves the resolved layout, including `gptq_v2` and the
`gptq_p` layout required by 5-, 6-, and 7-bit groups. The `lwc`, `let`,
`epochs`, `lwc_lr`, `let_lr`, `alpha`, and `weight_decay` settings are recorded
under `meta`. External runtimes must support the selected GPTQ layout.

OmniQuant adds no checkpoint payload beyond standard GPTQ. For a projection
with `N` output rows, `K` input columns, and group size `G`, the W4 payload is
4 bits per weight for packed codes, `16 / G` bits per weight for FP16 scales,
`4 / G` bits per weight for packed zero points, and `32 / N` bits per weight
for the per-input `g_idx` tensor, plus any linear bias, file headers, and
unquantized modules. At 4096-wide projections and `G=128`, the quantized payload
is about 4.164 bits per weight.

## Measured quality

The initial benchmark at `51744ef177` used WikiText-2 test tokens, 4-bit asymmetric weights with
`group_size=128`, and `desc_act=False`. Calibration is 8 × 512 tokens from the
train split, batch size 1; evaluation is 2048 tokens from the test split, with
512-token windows and stride 256. Every checkpoint is saved and reloaded before
scoring. The OmniQuant rows use 80 epochs with the reference learning rates
`lwc_lr=1e-2`, `let_lr=5e-3`; GPTQ and RTN use the same calibration and
evaluation windows.

| Model | Method | PPL | KLD | Top-1 | Logit RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | FP16 | 16.331 | 0.000 | 1.000 | 0.000 |
| Qwen2.5-0.5B-Instruct | RTN | 19.457 | 0.406 | 0.672 | 1.156 |
| Qwen2.5-0.5B-Instruct | GPTQ | **18.024** | 0.207 | 0.820 | 0.846 |
| Qwen2.5-0.5B-Instruct | OmniQuant LWC | 18.156 | 0.138 | 0.805 | 0.683 |
| Qwen2.5-0.5B-Instruct | OmniQuant LWC + LET | 18.245 | **0.136** | 0.820 | **0.679** |
| Llama-3.2-1B-Instruct | FP16 | 13.178 | 0.000 | 1.000 | 0.000 |
| Llama-3.2-1B-Instruct | RTN | 16.826 | 0.251 | 0.758 | 0.813 |
| Llama-3.2-1B-Instruct | GPTQ | 14.841 | 0.131 | 0.813 | **0.581** |
| Llama-3.2-1B-Instruct | OmniQuant LWC | **14.804** | **0.121** | 0.836 | 0.603 |
| Llama-3.2-1B-Instruct | OmniQuant LWC + LET | 14.853 | 0.128 | 0.836 | 0.618 |

OmniQuant improves on RTN on both models and is close to GPTQ on perplexity.
On the Qwen2.5 model, both OmniQuant variants cut KLD and logit RMSE relative to
GPTQ even though LWC-only perplexity is 0.7% higher; on the 1B model, LWC-only
matches GPTQ's perplexity and improves KLD. These are small models and short
calibration runs, so the absolute numbers are illustrative rather than a
reproduction of the paper's 7B-class results.

The default `OmniQuantConfig()` uses the reference implementation's weight-only
recipe: LWC enabled, LET disabled, and `lwc_lr=1e-2`. The LWC rows above are
produced by these defaults with `--omniquant-epochs 80`. Setting `let=True`
enables the optional equivalent transformations (and `let_lr` controls their
learning rate); a 32 × 512-token, 20-epoch run with both LWC and LET enabled
measured PPL/KLD 18.037/0.159 on Qwen2.5-0.5B-Instruct and 15.076/0.188 on
Llama-3.2-1B-Instruct.

Reproduce with:

```bash
python scripts/benchmark_quantization_quality_gate.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs gptq4_asym,rtn4_asym,omniquant4,omniquant4_lwc \
    --omniquant-epochs 80 --omniquant-lwc-lr 0.01 --omniquant-let-lr 0.005 \
    --calibration-tokens 4096 --calibration-seq-len 512 \
    --eval-tokens 2048 --window 512 --stride 256 --max-batches 4 \
    --positions 32 --max-new-tokens 16 --save-dir ./quality-checkpoints
```

## Scratch and memory

Block training bounds its fake-quant working set to 4M-element row tiles and
recomputes one tile at a time in backward; each tile contains whole output
rows, so group min/max, clipping, scale and zero-point results are unchanged.
The float32 block clone is materialized directly through a deepcopy memo, the
linear wrapper reuses that storage, and LET folds update one owned FP32 plane
in place before casting back.  `_OmniLinear._weight_bias` quantizes the owned
float32 weight directly when no LET scale is active, and folds LET channel
scales out of place so autograd saves the resident base buffer and 1-D scale
vectors instead of a cloned full `[out, in]` plane; the bias is cloned only
when it is scaled.  No dense weight copy survives training or folding, and the
exported GPTQ payload is unchanged.

The processor bounds peak-statistic capture with a 512-row chunked
`_column_abs_peak` reduction that applies keep masks per chunk and avoids full
FP32/abs planes and CUDA dim-0 reduction workspaces.  Cross-device replay
values copy once, the trainer's full float32 block copy is released after the
1-D LET scales and LWC factors are extracted, and calibration inputs/targets
are cleared before per-projection result planes are built.  Result tensors are
converted once without trailing clones; on CPU FP32 the replay weight and the
packer's exact reconstruction share the freshly quantized plane.  Peak
statistics are bitwise equal to the full-plane reduction on CPU and CUDA for
FP16, BF16, FP32 and FP64, including masked rows, dead columns, negative-only
columns and empty batches.

Measured peak and latency comparisons, the before/after tensor flows and the
scratch contract are in
[OmniQuant quantization and block-training scratch](kernel-scratch-lifecycle.md#omniquant-quantization-and-block-training-scratch)
[OmniQuant LET fold scratch](kernel-scratch-lifecycle.md#omniquant-let-fold-scratch),
and [OmniQuant processor capture and result scratch](kernel-scratch-lifecycle.md#omniquant-processor-capture-and-result-scratch).
The regression lives in [tests/test_omniquant_memory.py](../tests/test_omniquant_memory.py).

## Limitations

- This release is weight-only W2–W8 A16. It does not implement activation
  quantization, W4A4, Q/K scaling, shift terms, or the `aug_loss` term.
- The LET scaling is limited to norm-to-projection and value-to-output
  transformations. `down` receives no transformation.
- Only the native Llama and Qwen2 decoder definitions are supported. The
  processor requires two plain decoder norms and the standard projection roles.
- Checkpoint resume, activation policies, rotation, preprocessors, smoothers,
  LM-head quantization, peer-to-peer placement, and the GPTQ-family
  auxiliary solvers are rejected before mutation.
- Per-layer `dynamic` overrides may change only `bits`. The exported payload is
  standard GPTQ, so all quality benefits come from the calibrated grid and
  folded transformations, not from a new runtime kernel.
