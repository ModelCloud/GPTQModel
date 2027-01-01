# TesseraQ weight quantization

[Documentation index](README.md) · [Quantization guide](quantization-guide.md)

TesseraQ (arXiv:2410.19103v1) reconstructs each decoder block directly against
its floating-point output. It jointly learns per-weight rounding offsets and
per-group dequantization scales over an asymmetric affine grid, then exports
ordinary GPTQ-packed tensors.

## Configuration

```python
from gptqmodel import Quantize, TesseraQConfig

qcfg = TesseraQConfig(
    bits=4,
    group_size=128,
    rounds=20,
    iterations=250,
    batch_size=4,
    learning_rate=1e-3,
    scale_learning_rate=1e-3,
    scale_weight_decay=1e-4,
    quant_out=True,
)
plan = Quantize(qcfg, model="org/model", data=["Preview only."])
print(plan.explain())
```

This preview runs offline. For a real run, replace `org/model` with a supported
dense checkpoint and supply representative calibration texts. Then call
`run = plan.Run()` and `saved = run.save("./tesseraq-4bit")`. Reopen the
checkpoint with `saved.load()`. See the [Quantize API](quantize-api.md).

The default schedule runs 20 rounds of 250 iterations per block. If you
reduce `rounds`, supply the same number of `thresholds`. The
[benchmark below](#end-to-end-scores) uses five thresholds and 25 iterations
per round. Budget memory for an FP32 copy of the active block.

The exported checkpoint publishes `quant_method: gptq` with `method:
tesseraq`, so existing GPTQ inference kernels and runtimes load it. The solver
settings are stored under `meta`.

## Quantization flow

| Stage | Standard GPTQ | TesseraQ |
| --- | --- | --- |
| Calibration | Capture projection inputs and accumulate Hessians. | Replay each pristine decoder block to obtain clean targets. |
| Fit | Quantize projections with Hessian-based error feedback. | Capture live columns from the student stream, then train rounding variables and group scales against block outputs. |
| Pack | Recover integer codes from replay weights and the affine grid. | Pass the final integer codes and stored FP16 scales to the packer. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B{"Supported options?"}
    B -->|No| X["Reject before calibration replay"]
    B -->|Yes| C["Replay pristine block on clean inputs"]
    B -->|Yes| N["Select the student prefix with quant_out"]
    N --> R["Replay the dense FP32 copy to capture live columns"]
    R --> Q["Fit grids, excluding dead columns in partially observed projections"]
    C --> L["Score initial soft weights with _evaluate_block_loss"]
    Q --> L
    L --> D["Restore masked source weights and fit FP32 block copy"]
    D --> E["Harden codes, fold scales and offload each projection"]
    E --> P["Score final weights with _evaluate_block_loss"]
    L & P --> Z["Reject missing tokens or non-finite loss"]
    P --> F{"Replay weights fit source dtype?"}
    F -->|No| Y["Reject non-finite reconstruction"]
    F -->|Yes| G["Replay quantized block and pack_with_codes"]
    G --> H["Save GPTQ checkpoint"]
```

## Algorithm

For each linear layer the weight `w` is split into contiguous groups of
`group_size` input columns. A group uses an asymmetric affine grid:

- the range is anchored at zero, `lo_eff = min(lo, 0)` and
  `hi_eff = max(hi, 0)`, because integral zero points in `[0, Q]` require the
  representable grid to contain zero:
  `s = max(hi_eff - lo_eff, scale_floor) / (2**bits - 1)`
  (all-zero groups use `s=1, z=0`; constant groups then get exact endpoint
  grids: positive constant `s=c/Q, z=0`, negative constant `s=|c|/Q, z=Q`)
- `z = clamp(round(-lo_eff / s), 0, Q)`
- soft code `q = clamp(floor(w/s) + alpha + z, 0, Q)`
- soft decode `w_hat = s * f(v) * (q - z)`

`alpha = h(nu)` is the rectified sigmoid `clip(1.2 * sigmoid(nu) - 0.1, 0, 1)`
by default; `rounding_activation="sigmoid"` selects the paper's plain sigmoid.
`f(v) = 2 * h(v)` starts at `1` with `v = 0` and is optimized when
`optimize_scale=True`.

Training reconstructs the decoder block output on an FP32 copy. At each round
of the `rounds` schedule, a fraction of the rounding variables is frozen to
their current binary code using the scores `|h(nu) - 0.5|`, then a fresh Adam
optimizer updates the remaining rounding variables and scale factors for
`iterations` steps on random batches of `batch_size` calibration samples.

With `quant_out=True`, later blocks train against the quantized prefix output
while their target comes from the floating-point prefix; set it to `False` to
train both streams from the same floating-point input.
Grid initialization uses live columns observed on the selected student inputs.
Projections with no observed signal use their original weight ranges.

After the final round, the remaining variables harden and the learned scale
factor is folded into one FP16 scale per group:

`S = fold_fp16(s * f(v))`

The exported code is computed directly from the final hard rounding decision
and is never re-derived from the folded scale. Non-finite, overflowing, or
underflow-to-zero folded scales are rejected. A folded scale can fit FP16
while the scale times a selected code overflows the model's replay dtype.
The processor validates the reconstructed weight in that dtype before it
installs the weight. Bias values are preserved and added once by the GPTQ
inference kernel.

The processor evaluates initial soft weights and final hardened weights on
the FP32 block copy. For each evaluation it sums squared output residuals
over the hidden dimension and averages over all valid calibration tokens,
excluding padding. Both evaluations use the same student inputs and clean
targets. The training sampler can affect the learned weights. For fixed
weights, the diagnostic always uses the full capture.

The initial and final evaluations reuse the projection weight buffers on
the training copy. Finalization copies each projection's export tensors to
CPU before processing the next projection. Quantization-time scale/zero and
soft-dequant intermediates use bounded group-chunk scratch instead of full
expanded FP32 planes, and training releases each sampled batch graph before
the next; see [TesseraQ quantization scratch](kernel-scratch-lifecycle.md#tesseraq-quantization-scratch).
The processor also adopts the freshly materialized soft and finalized FP32
planes as its replay weight instead of copying them beside the previous source
plane, converts a fresh input once instead of cloning and casting it, squares
the token residual in place, and reuses the standalone source weight when it
is already FP32; see
[TesseraQ and G2PTQ processor replay scratch](kernel-scratch-lifecycle.md#tesseraq-and-g2ptq-processor-replay-scratch).

## Defaults and differences from the reference

The defaults follow the [released Llama 2 configuration](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/configs/quantization/llama2/tesseraq_w2g128_L2_7b.yml)
and [reference optimizer](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/tesseraq.py) where the paper and implementation differ:

- rectified sigmoid instead of the paper's plain sigmoid;
- high-score-first hardening (`harden_direction="high_score"`) instead of the
  paper's low-score wording;
- 20 rounds with the reference threshold schedule and 250 steps per round;
- FP16 scale storage and explicit integer codes.

The following are deliberate clean-room choices or limitations:

- Initialization is per-group min/max affine only. AWQ transformation loading,
  auto-clipping, and OmniQuant initialization are not implemented.
- Codes are exported from the final hard state and packed through an explicit
  `pack_with_codes` path; the reference's post-merge re-encoding is not used.
- Tail groups compute min/max over real elements only and receive no padded
  elements in the grid. `g_idx = arange(in_features) // group_size`.
- The FP32 training copy is always used; live module dtype is untouched.

## Supported scope

| Item | Support |
| --- | --- |
| Bit widths | 2, 3, 4 |
| Formats | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` |
| Group sizes | Positive integer; `-1` per row |
| Devices | CPU, NVIDIA CUDA, AMD ROCm; one quantization device per run |
| Calibration | Required |
| Checkpoint resume | Not supported |
| Activation quantization | Not supported |
| `desc_act`, `sym=True`, `static_groups`, `mock_quantization` | Rejected |
| Fallback, preprocessors/smoothers, disk offload, rotation, EoRA generation, embedding quantization, lm_head, MSE, GPTAQ/FOEM/G2PTQ/JointQ/MoEQuant/GSQ | Rejected |

The 3-bit GPTQ packer requires both `in_features` and `out_features` to be
divisible by 32. 2-bit and 4-bit packing supports partial trailing groups and
non-aligned feature dimensions.

## Quality and storage

The checkpoint uses the ordinary GPTQ payload: packed codes, packed zero
points, FP16 per-group scales, and `g_idx`. There is no persistent dense or
dequantized weight cache on the loaded module. The stored bytes include the
per-group scale and zero-point overhead, so reported BPW exceeds the nominal
bit width. For example, at 4 bits with group size 128, the payload adds about
0.156 BPW for scales and zero points at large feature dimensions.

## Validation

The repository tests cover:

- independent FP64 math oracles for grid construction, activation/inverse,
  hardening direction and ties, fold-scale overflow/underflow, and final codes;
- explicit-code packing byte oracles and GPTQ state-dict round trips;
- config dispatch, serialization, validation, and dynamic `bits` overrides;
- clean-stream continuity across skipped blocks and independent branches,
  backward through captured masks and rotary embeddings, batches that bypass
  trainable projections, and replay overflow;
- full-block diagnostics with unequal valid token counts, masked padding,
  fixed weights across different training samples, and per-projection
  finalization scratch release;
- padded, two-block tiny Llama quantization, save, reload, and forward in
  GPTQ and GPTQ_V2.

## End-to-end scores

Measured on `Qwen2.5-0.5B-Instruct` with the quality-gate script and the
Evalution harness. All quantized checkpoints use 4-bit, group size 128,
GPTQ storage, the same WikiText-2 slices, and the same evaluation windows.
The configuration estimates `4.2875` BPW for both methods.

The TesseraQ run uses a deliberately shortened schedule: 5 rounds with
thresholds `(0.8, 0.5, 0.2, 0.05, 0.005)` and 25 optimizer iterations per
round (125 steps total, batch size 4), not the default 20 rounds x 250
iterations. The benchmark script's `gptq4` preset uses symmetric GPTQ. The
reported comparison controls for bit width, group size, and calibration data.

Calibration used 2,048 WikiText-2 train tokens (512-token sequences, four
samples). Perplexity and logit metrics used 4,096 WikiText-2 test tokens with
512-token windows, stride 256, eight batches, and 64 sampled positions per
window. Greedy generation used 32 new tokens for three fixed prompts.

| Checkpoint | PPL | KLD | TOP-1 | RMSE | Greedy exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FP16 | 15.7700 | 0.0000 | 1.0000 | 0.0000 | 3/3 |
| GPTQ 4-bit g128 | 17.7630 | 0.2442 | 0.7949 | 0.9063 | 1/3 |
| TesseraQ 4-bit g128 (125 steps) | 17.3754 | 0.1291 | 0.8105 | 0.7253 | 1/3 |

Relative to the matched GPTQ baseline, TesseraQ reduced PPL by about 2.2%,
KLD by about 47%, and logit RMSE by about 20%, while top-1 agreement rose
from 0.7949 to 0.8105. It remains above the dense reference, which is
expected for a shortened schedule; the default 20x250 schedule was not run
on this checkpoint.

Downstream multiple-choice accuracy on the first 400 test rows of each ARC
split (no chat template, log-likelihood scoring):

| Checkpoint | ARC-Easy exam acc | ARC-Challenge acc | ARC-Challenge acc_norm |
| --- | ---: | ---: | ---: |
| Dense FP16 | 0.6288 | 0.2975 | 0.3500 |
| GPTQ 4-bit g128 | 0.5838 | 0.2675 | 0.3000 |
| TesseraQ 4-bit g128 (125 steps) | 0.6100 | 0.3025 | 0.3275 |

The ARC subset is small and should be treated as directional evidence rather
than a full benchmark result.
