# G²PTQ block-refresh gradient compensation

[Documentation index](README.md) · [Project overview](../README.md)

G²PTQ is a GPTQ-family solver: it keeps GPTQ's column-wise second-order
compensation and adds the first-order term of a block-wise objective, bounded
by a per-row trust region. It is enabled per run and produces an ordinary GPTQ
checkpoint, so no new `METHOD`, kernel, or checkpoint format is involved.

Reference: *G²PTQ: Improving LLM Post-Training Quantization with Generalized
Gradient Compensation*, Ruikang Liu, Haoli Bai, Yuxuan Sun, Qian Zhang, Wenzheng
Cai, Yanqi Hao, Feiyu Wang, Weidong Zhong, Zhuang Wang, Tong Yang, and Xiangsheng
Zhou, [arXiv:2609.31009](https://arxiv.org/abs/2609.31009). This is a
clean-room implementation from the paper; the authors' code was not copied.

```python
from gptqmodel import GPTQConfig, Quantize
from gptqmodel.quantization.config import G2PTQConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    g2ptq=G2PTQConfig(alpha_mse=0.01, alpha_kl=0.05, num_groups=4, seed=0),
)
run = Quantize(config, model="model-path", data=calibration).Run()
```

## What changes relative to plain GPTQ

| Aspect | Plain GPTQ | G²PTQ |
| --- | --- | --- |
| Objective | per-linear layer-wise MSE | block-wise MSE; KL on the final block and a quantized output head |
| Hessian | `X^T X` from module inputs | grouped Fisher from output-activation gradients, Eq. 8/9 |
| First-order term | omitted | exact weight gradient of the block objective, Eq. 6/15 |
| Step size | fixed by the GPTQ update | per-row trust-region factor `beta` in `[0, 1]`, Eq. 13/14/56 |
| Refresh point | once per module | once per block (or per sequential subset) before it is quantized |
| Checkpoint | GPTQ | GPTQ, with `meta.g2ptq` recording the solver settings |
| Dispatch | `ProcessorStep.GPTQ` | `ProcessorStep.G2PTQ` |

## Old flow: plain GPTQ

```mermaid
flowchart TD
    A["QuantizationRunPlan.build"] --> B["ProcessorStep.GPTQ"]
    B --> C["GPTQProcessor.preprocess"]
    C --> D["GPTQ.add_batch accumulates X^T X"]
    D --> E["GPTQ.quantize"]
    E --> F["_quantize_impl column loop"]
    F --> G["packed GPTQ checkpoint"]
```

## New flow: G²PTQ

```mermaid
flowchart TD
    A["QuantizationRunPlan.build"] -->|"g2ptq is set and method is GPTQ"| B["ProcessorStep.G2PTQ"]
    A -->|"weight-only, EXL3, or another method"| X["NotImplementedError"]
    B --> C["G2PTQProcessor"]
    C --> D["stage captures the clean block output"]
    D --> E["receive_layer_forward_context with replay masks"]
    E --> F["_refresh_block"]
    F --> G["_differentiable_block repairs inference tensors and hooked linears"]
    G --> H["_collect_block_statistics"]
    H --> I["ell_G and ell_H over kept tokens"]
    I --> J["G2PTQ.set_block_statistics"]
    J --> K["G2PTQ.quantize"]
    K -->|"usable statistics and sufficient samples"| L["_g2ptq_quantize with trust region"]
    K -->|"missing statistics or standard fallback"| M["GPTQ.quantize"]
    F -->|"refresh fails"| N["warn once per block"]
    N --> M
    L -->|"inverse allocation failure"| P["complete the grouped solve on CPU"]
    L -->|"block allocation failure"| Q["restart the block pass on CPU from pre-pass weights"]
    L -->|"NaN loss and fallback configured"| R["GPTQ mock-quantization retry"]
    L --> O["packed GPTQ checkpoint"]
    P --> O
    Q --> O
    R --> O
    M --> O
```

The grouped inversion allocates its final factor tensor on the active
device. Each successful inverse writes one group slice and releases its
temporary before the next inverse. A CPU retry allocates its own tensor.

| Group-factor assembly | Before | After |
| --- | --- | --- |
| Successful inversion | Keep every factor, then allocate the stacked copy | Keep the destination and one factor at a time |
| Failed group or device | Abandon the assembly | Abandon the partial destination and use the same retry or fallback |

## Two calibration streams

The block objective compares the quantized block against the full-precision
block output, so the processor keeps two streams:

| Stream | Symbol | Owner | Content |
| --- | --- | --- | --- |
| Clean | `Y` | `clean_group_layer_inputs` / `receive_clean_layer_inputs` | input produced by the pristine previous blocks applied to the original activations |
| Noisy | `Y'` | the live calibration cache | input produced by the already-quantized previous blocks applied to their own quantized outputs |

`Y` is seeded from the captured first-decoder-layer input and advanced by
replaying each pristine float decoder block (`uses_grouped_optimization` and
`needs_pristine_layer_clone` are on). Token-id embedding endpoints are not
replayed and do not advance it. `Y'` is the stream the block being quantized sees.
`Y_hat` is the float block applied to `Y'`; the two streams differ only by the
accumulated quantization error of the previous blocks, which is what makes the
first-order term non-zero. Each independent branch starts both streams from
its captured inputs. At the output head, both streams pass through the
model's head preprocessing before projection.

### Embedding endpoints

Token-id lookups have no float activation block to differentiate, so they are
excluded from the grouped clean-target replay. `run_layer_stage` marks the
endpoint stage with `is_embeddings_module` / `is_input_embeddings_module`, and
`_capture_pristine_group_context` returns before replaying a token-id table.
The input endpoint does not advance the clean stream: `Y` is already seeded
from the captured first-decoder-layer input. A linear output head keeps the
clean replay and the KL objective, with head preprocessing applied to both
streams and no decoder kwargs.

```mermaid
flowchart TD
    A["run_layer_stage: endpoint stage"] --> B{"is_input_embeddings_module?"}
    B -->|"yes"| R["return: keep Y, quantize with GPTQ"]
    B -->|"no"| C{"token-id table?"}
    C -->|"yes"| R
    C -->|"no, linear head"| D["lm_head_pre_quantize_generate_hook on Y"]
    D --> E["_replay_layer_outputs with is_lm_head_module=True"]
    E --> F["receive_clean_layer_inputs advances Y"]
    F --> G["G2PTQ block refresh"]
    R --> H["GPTQ fallback for that module"]
```

| Situation | Before | After |
| --- | --- | --- |
| Input embedding requantized with G2PTQ | The pristine replay passed `is_lm_head_module=False`, so the executor injected `position_ids` and `attention_mask` and `AutoNF12Embedding.forward(ids)` raised `TypeError`. The embedding output also advanced the clean stream, skipping the first decoder block. | The capture returns before replay; `Y` keeps the captured first-decoder-layer input and the table is quantized by plain GPTQ. |
| Output embedding that is a token table | Same replay path, and the lookup output advanced `Y`. | The capture returns; `Y` keeps the last decoder-block output and the table is quantized by plain GPTQ. |
| Output embedding that is a linear head | The replay used the decoder contract. | The replay uses the head contract, applies head preprocessing to `Y`, and keeps the KL refresh. |

`receive_layer_forward_context` also declines to install statistics for a
token-id lookup, so the `G2PTQ` task falls back to `GPTQ.quantize` even if
another stage path reaches it.

## Per-block refresh

`_collect_block_statistics` runs one differentiable replay per captured batch:

1. Build `ell_G` and `ell_H` from the block output (Algorithm 2, lines 9-13):
   block-wise MSE for intermediate blocks, and KL / cross-entropy for the
   final Transformer block when `kl_last_block` is set. The final block
   reaches logits through the model's declared final norm and output head; a
   quantized output head uses the same pair directly. Both terms sum the
   per-token objectives in FP32 for FP16 and BF16 models, using the active
   replay keep mask.
2. Backpropagate `ell_G` for each projection's weight gradient `G` (line 16).
3. Backpropagate `ell_H` and cache each projection's output-activation
   gradient; Eq. 8 squares it per token and channel, Eq. 9 averages channels
   inside each output-channel group. The result is one `H` per group, summed
   over every invocation of the projection.
4. Install both on the task; `G2PTQ.quantize` then solves Eq. 6/15 with the
   trust region of Eq. 13.

```mermaid
flowchart TD
    A["_refresh_block"] --> B{"final Transformer block?"}
    B -->|"no"| C["block-wise MSE pair"]
    B -->|"yes"| D{"declared final norm + plain head?"}
    D -->|"yes"| E["compose norm + head, KL / NLL pair"]
    D -->|"no"| F["warn once, block-wise MSE pair"]
    G["quantized output head"] --> H["KL / NLL pair on head logits"]
```

The replay runs outside `torch.inference_mode()`, because the quantization
stage itself runs inside it and every tensor allocated there is an inference
tensor that autograd refuses to save. `_differentiable_block` therefore owns a
snapshot (a deep copy when the stage handed over the live module) and rebuilds
each frozen floating-point weight as a gradient leaf. Projections that share
a weight also share its leaf, so autograd sums both contributions. Integer
index parameters retain their values and stay outside gradient tracking. Each
replay group derives its Fisher draws from the resolved `G2PTQConfig.seed` and
the layer index; modules with different resolved seeds use separate replays.
The seed is part of the serialized configuration, so repeated and resumed runs
use the same draws without depending on the ambient process RNG state.

## Finite Fisher symmetrization

`G2PTQ._solve_grouped_quantization` adds the captured Hessian to its
transpose and halves the sum before factorization. If the sum overflows
at an entry, it averages the two halved source values there. Affected groups
are factored in a power-of-two-scaled domain so the FP32 inverse stays
representable, and the inverse-Cholesky factor is rescaled before solving.
Ordinary entries keep the original FP32 rounding, including subnormal
statistics.
Previously a finite positive definite Fisher matrix could reach damping
and factorization with infinities and fall back to RTN.

```mermaid
flowchart LR
    A["G2PTQ captured FP32 Fisher"] --> B["Add transpose and halve"]
    B --> C{"Overflowed entries?"}
    C -->|yes| D["Average halved inputs at those entries"]
    D --> F["Factor scaled affected groups and restore inverse factors"]
    C -->|no| E["Factor the symmetric Fisher"]
```

### Live Fisher diagonal recovery

A calibration-live column can have zero Fisher weight. The solver repairs
that column with the mean of the positive diagonal before factorization.
If the FP32 live sum overflows, it computes the same mean from values
normalized by the diagonal peak, then factors the affected group in
power-of-two-scaled units. The published inverse-Cholesky factor is restored
to the original units. Previously the placeholder received infinity and
could force the entire layer to RTN even with finite calibration input.

## Solver scratch and memory bounds

The grouped solver is quantization-time only and retains no scratch on the
module. When the captured Hessian's storage is exclusively owned, the solver
uses that one `[groups, columns, columns]` plane for both the symmetric
statistics and the factor: symmetrization writes bounded row strips in place,
column ordering uses an in-place cycle permutation, and each group slice is
overwritten by its inverse-Cholesky factor. A caller-held Hessian is never
mutated; that path allocates one owned symmetric copy. After factorization the
Hessian is released before the trust-region pass.

`trust_region_beta` keeps its original full `ghinv` GEMM shape but reduces the
diagonal in bounded row strips and evaluates Eq. 13/14/56 in row chunks.
`g2ptq_compensate` forms `F` once, releases the full `M` plane, and recomputes
only the current column block's `M` slice. The solver passes a scalar loss
accumulator and `return_error=False`, so only the current block's error is
live; direct callers keep the original full `error` return by default.
`Q`, `scale`, `zero` and `g_idx` remain bitwise identical in the tested
configurations; scalar `avg_loss` summation can differ by about `1e-10`.

| Plane | Before | After |
| --- | --- | --- |
| Symmetrized Hessian | Second full `[groups, columns, columns]` plane | In-place bounded row strips when storage is exclusively owned; one copy otherwise |
| Ordered Hessian | Two full advanced-index copies | In-place bounded cycle permutation |
| Hessian factor | Separate full factor plane beside the symmetric Hessian | Overwrites each owned group slice; resumes at the failed group after a CPU fallback |
| Trust-region diagonal | `einsum` cloned two full factor planes | Bounded row-strip sum of squares |
| Trust-region intermediates | Full loss, curvature, budget and ratio planes | Row chunks of at most 2 Mi elements |
| Compensation `M`, `error`, `loss` | Full planes retained through the column loop | Block-local `M` slice, block-local error (`None` for the solver) and a scalar loss accumulator |
| Hessian lifetime | Held through `trust_region_beta` | Released before the trust-region pass |

The processor replay also bounds its transient planes: the block refresh
computes squared output gradients in one FP32 plane, accumulates the Fisher
Hessian and activation square in 4M-element row tiles directly into the
group's owned `[columns, columns]` factor, reuses non-inference frozen
parameter storage inside the owned snapshot, and reuses ordinary detached
capture tensors instead of cloning each batch. Inference tensors still clone
before autograd. The chunked accumulation matches the full-plane expression
within FP32 summation order (relative error below `2e-7` on tested shapes) and
matches the independent FP64 oracle within `1e-5`; see
[G²PTQ processor replay scratch](kernel-scratch-lifecycle.md#tesseraq-and-g2ptq-processor-replay-scratch).

See [G²PTQ quantization scratch](kernel-scratch-lifecycle.md#g2ptq-quantization-scratch)
for the lifecycle flowcharts, measurement tables and contract.

## Failure contracts

The normal trust-region path uses the solver's FP32 statistics. If its
quadratic bounds become nonfinite, `trust_region_beta` retries just that
calculation on the host in FP64. It returns the ratio in the solver's
original dtype and retains the factor representation.

| Trust-region bounds | Before | After |
| --- | --- | --- |
| Finite in FP32 | Compute the FP32 ratio | Compute the same FP32 ratio |
| Outside FP32 range | Intermediate infinities could corrupt a representable beta | Recompute the ratio in FP64 and return beta to the solve device |

```mermaid
flowchart TD
    A["trust_region_beta: compute curvature and budget"] --> B{"FP32 quantities finite?"}
    B -- Yes --> C["Use FP32 ratio"]
    B -- No --> D["Retry factor-only trust calculation on CPU in FP64"]
    C --> E["Return beta in the input dtype"]
    D --> E
```

- **No statistics.** A module the refresh never reached (for example a routed
  expert outside the captured subset) keeps GPTQ's captured Hessian and runs
  plain `GPTQ.quantize`. This is per module, not per run. The first fallback
  logs a warning naming the module, so a silent whole-model fallback (for
  example a direct `hf_quantize` solve, which has no block refresh) is visible.
- **Refresh failure.** The exception is logged once per block and that block's
  affected modules fall back to GPTQ. The usual GPTQ sample thresholds and
  smoothing also apply when a module has refreshed statistics.
- **Block-pass allocation failure.** The column pass is retried once on the
  host from the pre-pass weights. Columns already mutated by the failed pass
  are discarded, and the host retry carries the grouped factors, gradient,
  static-group quantizers and activation ordering with it. A non-allocation
  error propagates unchanged.
- **NaN loss.** When a fallback is configured, the solver restores the captured
  Hessian diagonal and retries through GPTQ's mock-quantization path. Without a
  configured fallback it raises the same `ValueError` as GPTQ.
- **KV-cache reuse.** A block whose forward consumes a previous layer's KV
  cache cannot be replayed in isolation; the refresh refuses it and the block
  falls back.
- **Final-block logits path.** The final block uses KL only when its output
  feeds the model's declared final norm and a plain linear (or `Conv1D` /
  tied-embedding) head. A definition that preprocesses head inputs in
  `lm_head_pre_quantize_generate_hook` (an extra projection, a stream
  collapse, or a conditional norm) cannot reuse that path; the block logs one
  warning and uses block-wise MSE instead.
- **Embedding endpoints.** A token-id embedding table has no float activation
  block to differentiate, so `quantize()`/`requantize()` with
  `embed=QuantizeEmbed.INPUT` or `BOTH` quantizes it with plain GPTQ. A linear
  output head still uses the KL block refresh when it is requantized.
- **Group count.** `num_groups` must divide the module's output channels. When
  it does not (for example a vocabulary-sized head), one group is used and a
  warning is logged.
- **Method pairing.** G²PTQ is only reachable through `METHOD.GPTQ`. Weight-only
  lifecycles, EXL3, and the other calibrated methods are rejected by
  `QuantizationRunPlan.build`, and `g2ptq` cannot be combined with `gptaq` or
  `foem`.
- **Tensor-parallel padding.** The Hessian and gradient are zero-padded on the
  column axis exactly like GPTQ's padded Hessian, and the padding is removed
  from the result.

| Replay or solve boundary | Initial implementation | Current behavior |
| --- | --- | --- |
| Output head | Head preprocessing on the noisy stream | Model head preprocessing on both streams |
| Calibration rows | Objectives included all replayed rows | Replay keep mask selects rows for the objectives |
| Fisher sampling | Used the global RNG between packing operations | Each replay group uses a local stream derived from its configured seed and the layer index |
| Zero Fisher diagonal | A group could erase a calibration-live weight | GPTQ input energy identifies dead columns, and a positive diagonal stabilizes the group factorization |
| Dynamic grid refit | A refit spanning two compute blocks could read stale trailing columns | The solver flushes pending updates before fitting the next group across a block boundary |
| Inverse allocation failure | The inverse could move to CPU while the column loop still allocated on the original device | The CPU retry carries the remaining solve and its scratch tensors |
| Block allocation failure | The partially updated column pass aborted the module | The pass restarts on the host from the pre-pass weights and discards partial columns |
| NaN loss | Always raised `ValueError` | A configured fallback retries through GPTQ's mock-quantization path; otherwise the error is unchanged |

The plain GPTQ Hessian is only read as a diagonal for the dead-column
reference. Its accumulator is released before the grouped block pass, so the
solver never materializes a second full `columns x columns` matrix.

```mermaid
stateDiagram-v2
    [*] --> GroupedSolve
    GroupedSolve --> CpuBlockRetry: block allocation failure
    CpuBlockRetry --> GroupedSolve: restart from pre-pass weights
    GroupedSolve --> MockRetry: NaN loss and fallback configured
    MockRetry --> [*]: GPTQ mock quantization
    GroupedSolve --> [*]: success
    GroupedSolve --> [*]: NaN loss without fallback
```

## Measured effect

The measurements below are from the initial implementation, which applied
the KL pair to the output head only. WikiText-2 perplexity at 4 bits,
`group_size=128`, fp16 weights and activations, produced by
`scripts/benchmark_g2ptq_ppl.py`. `alpha` is the trust-region budget
(`alpha_mse`); the output head keeps the default `alpha_kl`.

Qwen2.5-0.5B-Instruct, 24 x 2048 calibration tokens and 16 x 2048 evaluation
tokens:

| Method | PPL | vs. GPTQ |
| --- | ---: | ---: |
| FP16 | 13.918 | -8.8% |
| GPTQ | 15.265 | - |
| G²PTQ `alpha=0.05` | 15.015 | -1.6% |
| G²PTQ `alpha=0.2` | 14.819 | -2.9% |

Re-measured after the final-block KL change on the same Qwen2.5-0.5B setup:
14.870 at `alpha=0.05` and 14.732 at `alpha=0.2`. Repeated runs of the
unmodified objective on the same revision scored 14.911 / 14.919 and
14.788 / 14.739, so the spread is the solver's run-to-run variation at this
scale: the change restores the paper's objective without a measurable
perplexity gain here. It costs one extra vocabulary projection per
final-block subset, measured at about 7-12 s more quantization time and
0.3 GiB more peak device memory.

SmolLM2-135M, 16 x 1024 calibration tokens and 16 x 1024 evaluation tokens:

| Method | PPL | vs. GPTQ |
| --- | ---: | ---: |
| FP16 | 15.860 | -21.7% |
| GPTQ | 20.258 | - |
| G²PTQ `alpha=0.05` | 18.140 | -10.5% |
| G²PTQ `alpha=0.1` | 18.006 | -11.1% |
| G²PTQ `alpha=0.5` | 17.983 | -11.2% |
| G²PTQ `alpha=2.0` | 18.652 | -7.9% |

The refresh costs one extra differentiable block replay per subset. On the 0.5B
run the initial implementation raised quantization time from 39 s to about 99 s
and peak device memory from 0.57 GiB to 2.3-2.8 GiB; the final-block KL path
adds one vocabulary projection per subset, measured at about 7-12 s and
0.3 GiB. A larger budget is not monotonically better: the SmolLM2 row at
`alpha=2.0` is where the trust region starts trading accuracy for step size.

## First-order feedback at zero alpha

The grouped solve uses alpha to decide whether first-order compensation is
active. At zero alpha it runs the grouped second-order recurrence without
forming gradient products. Inside an active solve, rows with zero beta have
zero first-order state.

| Trust budget | Before | After |
| --- | --- | --- |
| Zero alpha | Form the gradient product and multiply it by zero beta | Run only the second-order feedback |
| Positive alpha | Form the first-order state and propagate it through the grouped feedback | Preserve the recurrence and clear inactive rows before the second product |

```mermaid
flowchart TD
    A["_g2ptq_quantize resolves alpha"] --> B{"Positive alpha?"}
    B -- Yes --> C["trust_region_beta, then first-order and second-order feedback"]
    B -- No --> D["g2ptq_compensate uses the grouped factor only"]
    C --> E["Packed result"]
    D --> E
```

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `alpha_mse` | `0.01` | Trust-region budget for block-wise MSE blocks |
| `alpha_kl` | `0.05` | Trust-region budget for the output-head KL block |
| `num_groups` | `4` | Output-channel groups that share one Hessian |
| `kl_last_block` | `True` | Use the KL objective on the final Transformer block (through the final norm and head) and on a quantized output head |
| `seed` | `0` | Seed for the Fisher noise and KL label sampling; the draws also depend on the layer index |

Once enabled for the run, a module's `dynamic.g2ptq` rule can select its own
settings (including `seed`) or use `false` to select plain GPTQ for that module.

The paper autotunes `alpha` per block with a grid search (Appendix C.2). This
port takes it from the run configuration instead; the paper reports that
transferring one optimized threshold across bit widths and model variants keeps
the average absolute difference across layers within 0.4.

## Attribution

G²PTQ was introduced by Ruikang Liu, Haoli Bai, Yuxuan Sun, Qian Zhang, Wenzheng
Cai, Yanqi Hao, Feiyu Wang, Weidong Zhong, Zhuang Wang, Tong Yang, and Xiangsheng
Zhou. See [attributions and citations](citations.md).
