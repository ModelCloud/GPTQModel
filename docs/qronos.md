# Qronos first-code and tail update

[Documentation index](README.md) · [Project overview](../README.md)

Qronos is an opt-in GPTQ-family rounding solver. It keeps the ordinary GPTQ
checkpoint layout, packing, and inference kernels, but replaces the first
column's independent rounding with a joint first-code choice and damped tail
solve. The remaining columns use the normal GPTQ inverse-Cholesky error
diffusion.

Reference: Shihao Zhang, Haoyu Zhang, Ian Colbert, and Rayan Saab, *Qronos:
Correcting the Past by Shaping the Future... in Post-Training Quantization*,
[arXiv:2505.11695v3](https://arxiv.org/abs/2505.11695v3) (ICLR 2026).
`gptqmodel/quantization/qronos.py` implements the first-code procedure from
Algorithm 1. The [Brevitas reference](https://github.com/i-colbert/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py)
uses a full regularized projection before rounding, as described in its source
under Remark 5.2. This implementation uses GPT-QModel's grid fitting, native
capture, and GPTQ checkpoint layout.

## Usage

Qronos is nested inside `GPTQConfig` like `gptaq`, `foem`, and `jointq`:

```python
from gptqmodel import GPTQConfig, QronosConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    qronos=QronosConfig(damp_alpha=1e-6, power_iterations=30),
)
```

Run it with `Quantize(config, model=..., data=calibration).Run().save(path)`, where
`calibration` is a list of representative texts.

`qronos` accepts a `QronosConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. To change it for some modules, use a
[recipe mix](quantize-api.md#different-settings-for-different-parts).
A part is replaced as a whole, so a part whose config leaves out `qronos` runs without it.

The option serializes to `meta.qronos` in `config.json`, reloads through both
config factories, and is re-validated after every per-module override.
`quant_method` remains `gptq`; external runtimes load the resulting checkpoint
as ordinary GPTQ.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `damp_alpha` | `1e-5` | Spectral damping coefficient. The solver adds `damp_alpha * sigma_1(H)` to the Hessian diagonal. `None` uses the `GPTQConfig.damp_percent` convention instead. The reference implementation defaults to `1e-5`; the paper's weight-only experiments use `1e-6`. |
| `power_iterations` | `30` | Number of deterministic power-iteration steps per starting direction used to estimate `sigma_1(H)`. |
| `device` | `"auto"` | Device for staging the paired native calibration inputs. `"auto"` follows the native capture default; `"cpu"` trades speed for memory. |

The estimator uses a fixed dense starting direction and the Hessian column with
the largest diagonal entry. It keeps the larger finite, non-negative estimate
and uses FP32 or FP64 even under autocast. Accuracy depends on the spectral gap
and the overlap of the starting directions with the leading eigenspace.

Qronos requires `method="gptq"` with calibration. It rejects combinations with
`gptaq`, `qep`, `lpcd`, `foem`, `g2ptq`, `jointq`, `magr`, `rescomp`, `moequant`, GSQ, mock
quantization, and the W4A activation stream. Weight-only lifecycles, EXL3, and
checkpoint resume are also rejected. These restrictions keep the solver and
the paired capture state unambiguous.

## Algorithm

For one output row `w`, let `X` be the original calibration inputs and `A` the
replayed inputs from the quantized prefix. The solver minimizes

```text
min_q  ||X w - A q||^2
```

over the frozen quantization grid, with

```text
H = A^T A
G = A^T X
D = G - H = A^T (X - A).
```

GPTAQ's native capture accumulates `H` and `(X - A)^T A = D^T`; Qronos
transposes the captured matrix before using it as `D`.

1. **First code.** Fix the tail at the original weights `w_T` and choose the
   first continuous candidate

   ```text
   u_1 = (G[0, :] w - H[0, T] w_T) / H[0, 0]
       = w_0 + (D[0, :] w) / H[0, 0].
   ```

   The first code is `q_0 = Q_grid(u_1)`. This differs from GPTQ, which rounds
   the original first weight without accounting for the cross term.
2. **Damped tail solve.** Given `q_0`, solve

   ```text
   (H_TT + lambda I) v_T = G[T, :] w + lambda w_T - H[T, 0] q_0.
   ```

   In the implementation, the inverse acts on the update about the
   source tail. Subtracting `(H_TT + lambda I) w_T` algebraically gives

   ```text
   v_T = w_T + (H_TT + lambda I)^(-1) (D[T, :] w + H[T, 0] (w_0 - q_0)).
   ```

   The first row of the inverse-Cholesky factor supplies the first-code
   diffusion term, and its trailing block applies the damped inverse to
   `D[T, :] w`. This avoids amplifying roundoff in the source tail.
3. **Remaining columns.** From the second column onward, Qronos applies the
   standard GPTQ update with the full inverse factor and the fitted grid.

The paired cross term moves to the finalized Hessian's device before dead
columns are neutralized. After factorization the solver retains the first
diagonal entry for the first-code solve and releases the full Hessian. It
releases the cross term after the block pass. The first-column solve applies
its tail update to independent output-row tiles in the working weight; the
standalone helpers keep full-width GEMMs but reuse two output-sized buffers.
This bounds temporary storage during the initial solve and avoids keeping a
second full tail through the remaining blocks. The checkpoint uses the same
packed tensor fields as GPTQ.

Qronos inherits GPTAQ's batch-normalized Hessian capture, so its reported
average loss uses the same token-normalized conversion as GPTAQ before it is
returned to the caller.

## Flow

Plain GPTQ quantizes each column from the original working weight and
propagates its rounding error through the inverse Hessian:

```mermaid
flowchart TD
    A["QuantizationRunPlan.build"] --> B["ProcessorStep.GPTQ"]
    B --> C["GPTQProcessor.preprocess"]
    C --> D["GPTQ.add_batch accumulates X^T X"]
    D --> E["GPTQ.quantize"]
    E --> F["_quantize_impl: round each column and propagate error"]
    F --> G["packed GPTQ checkpoint"]
```

Qronos adds the paired native-input capture and replaces only the first
column of the block pass:

```mermaid
flowchart TD
    A["QuantizationRunPlan.build"] -->|"qronos enabled globally or by dynamic rule"| B["ProcessorStep.NATIVE + ProcessorStep.GPTQ"]
    A -->|"weight-only, EXL3, or unsupported method"| X["NotImplementedError"]
    B --> C["NativeProcessor captures paired native inputs"]
    C --> D["GPTQProcessor.preprocess selects Qronos task"]
    D --> E["Qronos.add_batch accumulates H and dXXT"]
    E --> F["Qronos.quantize -> GPTQ._quantize_impl"]
    F --> G["hessian_inverse: spectral damping and inverse-Cholesky factor"]
    G -->|"paired native inputs"| H["_solve_first_column"]
    H --> I["round q0 and apply the tail update in row tiles"]
    I --> J["GPTQ error diffusion"]
    G -->|"no paired native inputs"| J
    J --> K["packed GPTQ checkpoint"]
    F -->|"fallback threshold or factorization failure"| M["fallback rounding"]
    M --> K
```

### Before and after

| Area | Before | After | Pointer |
| --- | --- | --- | --- |
| Processor selection | `GPTQProcessor.preprocess` selected GPTQ or an existing solver; no Qronos branch | Selects `Qronos` when the resolved module config has `qronos` | `gptqmodel/looper/gptq_processor.py:425` |
| Native capture | Native input consumers were GPTAQ/FOEM/QEP; Qronos had no consumer | Qronos requests paired native capture and stages it on its configured device | `gptqmodel/quantization/config.py:5265`, `gptqmodel/looper/native_processor.py:297` |
| Hessian damping | GPTQ used a fixed `damp_percent` fraction of the mean diagonal | Qronos can replace it with `damp_alpha * sigma_1(H)` estimated by deterministic power iteration | `gptqmodel/quantization/qronos.py:393`, `gptqmodel/quantization/gptq.py:3879` |
| First column | GPTQ rounded the first working weight directly | Qronos computes the cross-Gram candidate and solves for the change to the source tail | `qronos._solve_first_column`, `GPTQ._quantize_impl` |
| Fused and Metal block updates | Plain GPTQ could use the fused CUDA or Metal block kernel | Qronos uses the eager block loop so the first-column and tail update share one path | `gptqmodel/quantization/gptq.py:4338`, `gptqmodel/quantization/gptq.py:4356` |
| Run plan and checkpoint | No Qronos run-plan or checkpoint guards | Weight-only/EXL3 and checkpoint resume reject Qronos explicitly | `gptqmodel/models/quantization_run_plan.py:164`, `gptqmodel/looper/gptq_checkpoint.py:350` |
| Metadata | No `meta.qronos` field | Writer emits `meta.qronos`; config round-trips it | `gptqmodel/models/writer.py:967`, `gptqmodel/quantization/config.py:9770` |

## Memory and scratch

The first-column solve uses bounded validation tiles and reuses output-sized
buffers instead of cloning the weight, casting the full Hessian, probing the
inverse factor with a full `torch.tril` copy, and keeping four output-sized
tail planes live. Full details and measurements live in [Qronos first-column
scratch](kernel-scratch-lifecycle.md#qronos-first-column-scratch).

```mermaid
flowchart TD
    A["qronos_first_column / qronos_solve"] --> B["_prepare_inputs"]
    B --> C["weight.to(dtype).clone()<br/>full working copy"]
    B --> D["torch.isfinite(all)<br/>full boolean masks"]
    B --> E["torch.tril(factor, -1)<br/>full lower-triangle copy"]
    C --> F["_correct_tail<br/>per row tile or full width"]
    F --> G["tail = w - error * f0<br/>full output plane"]
    F --> H["rhs = w @ delta.T<br/>full product plane"]
    H --> I["rhs @ f.T then @ f<br/>two more full temporaries"]
    G --> J["return tail or copy into working weight"]
    I --> J
```

```mermaid
flowchart TD
    A["qronos_first_column / qronos_solve"] --> B["_prepare_inputs"]
    B --> C["weight alias or one private copy"]
    B --> D["1M-element finiteness tiles"]
    B --> E["1M-row lower-triangle probe"]
    C --> F["_correct_tail"]
    F --> G["tail = w @ delta.T<br/>reuses output buffer"]
    G --> H["tmp = tail @ f.T<br/>one scratch buffer"]
    H --> I["tail = tmp @ f<br/>reuses output buffer"]
    I --> J["tmp = w - error * f0"]
    J --> K["tail.add_(tmp)"]
    K --> L{"delta present?"}
    L -->|"yes"| M["qronos_solve copies tail into the working plane<br/>and returns that plane as the codes"]
    L -->|"no"| N["qronos_solve tiles the elementwise tail<br/>into the working plane and returns it"]
```

| Case | CPU peak before -> after | CUDA peak before -> after |
| --- | --- | --- |
| `qronos_first_column`, 4096x1024 FP32, delta | 79.98 -> 32.02 MiB | 88.11 -> 40.14 MiB |
| `qronos_first_column`, 4096x4096 FP32, delta | 319.98 -> 128.02 MiB | 328.11 -> 136.14 MiB |
| `qronos_solve`, 16384x128 FP32, delta | 47.94 -> 24.06 MiB | 56.06 -> 32.19 MiB |
| `estimate_spectral_norm`, 4096x4096 FP32, 30 iters | 16.00 -> 1.00 MiB | 112.00 -> 8.22 MiB |

Results are bitwise identical to the previous full-plane path on CPU and CUDA.
The regression lives in
[tests/test_qronos_memory.py](../tests/test_qronos_memory.py). CUDA peaks
include the ~8.1 MiB cuBLAS workspace; the shared-host measurement conditions
and latency table are in the scratch lifecycle document.

### Solve tail tiles and output-plane reuse

The standalone `qronos_solve` helper previously kept a full first-column tail
plane and then allocated a second full output plane. Without a cross term its
first-column tail is an elementwise broadcast, so row tiles now write directly
into the private working plane with identical bits. With a cross term the
three GEMMs keep the caller's full row width for bitwise parity and retain the
tail plus one scratch plane; the separate output plane is removed by writing
each code into its consumed column of the working plane and returning it.

| Case | CPU peak before -> after | CUDA peak before -> after |
| --- | --- | --- |
| `qronos_solve`, 16384x128 FP32, no cross term | 20.19 -> 12.19 MiB | 20.19 -> 12.19 MiB |
| `qronos_solve`, 16384x128 FP32, cross term | 24.06 -> 24.06 MiB | 32.19 -> 32.19 MiB |
| `qronos_solve`, 4096x1024 FP32, no cross term | n/a | 36.05 -> 21.00 MiB |
| `qronos_solve`, 4096x1024 FP32, cross term | n/a | 56.14 -> 56.14 MiB |

The alternating latency A/B and scratch contract live in [Qronos solve tail
tiles and output-plane reuse](kernel-scratch-lifecycle.md#qronos-solve-tail-tiles-and-output-plane-reuse).

## Failure contracts

- A module without paired native inputs has no cross term (`D = 0`) and runs
  the same solver path as GPTQ with the configured damping.
- A failed Hessian factorization returns `None` and follows the existing GPTQ
  RTN fallback; it is not reported as a successful solve.
- Dead calibration columns are neutralized by `prepare_block_grid` before the
  first column. The first-code and tail paths keep the neutralized weight and
  correction consistent.
- `desc_act` and `act_group_aware` allocate the ordered `H` and `D` before
  permuting weights. An allocation failure during either gather retries the
  preparation on CPU with the original column order. The block pass restores
  the output order after quantization.
- The standalone solver helpers validate the inverse factor, including its
  shape, finiteness, upper-triangular layout and nonzero diagonal.

## Scope and limitations

- Qronos changes only the offline rounding solve. It does not add a
  checkpoint format, kernel, packing layout, or inference dispatch path.
- The W4A activation stream and weight-only lifecycles are not supported.
- Checkpoint resume is not supported because the paired native inputs and
  solver state are not checkpointed per layer.
- The implementation targets calibration-driven weight quantization.
