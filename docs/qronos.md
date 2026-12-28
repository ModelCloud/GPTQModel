# Qronos first-code and tail update

[Documentation index](README.md) · [Project overview](../README.md)

Qronos is an opt-in GPTQ-family rounding solver. It keeps the ordinary GPTQ
checkpoint layout, packing, and inference kernels, but replaces the first
column's independent rounding with a joint first-code choice and damped tail
solve. The remaining columns use the normal GPTQ inverse-Cholesky error
diffusion.

Reference: Shihao Zhang, Haoyu Zhang, Ian Colbert, and Rayan Saab, *Qronos:
Correcting the Past by Shaping the Future... in Post-Training Quantization*,
[arXiv:2505.11695v3](https://arxiv.org/abs/2505.11695) (ICLR 2026).
`gptqmodel/quantization/qronos.py` is a clean-room implementation written from
the paper; no code was copied from the authors' BSD-3-Clause Brevitas
implementation.

## Usage

Qronos is nested inside `GPTQConfig` like `gptaq`, `foem`, and `jointq`:

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel
from gptqmodel.quantization import QronosConfig

model = GPTQModel.load(
    src="Qwen/Qwen3-0.6B",
    quant=GPTQConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        qronos=QronosConfig(damp_alpha=1e-6, power_iterations=30),
    ),
)
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))
model.save(dst="Qwen3-0.6B-Qronos-4bit")
```

`qronos` accepts a `QronosConfig`, a plain `dict`, `True` for the defaults, or
`False`/`None` to disable it. A `dynamic` rule can use any of these values;
omitting `qronos` inherits the run-level setting, while `None`/`False` disables
the solver for the matched module.

The option serializes to `meta.qronos` in `config.json`, reloads through both
config factories, and is re-validated after every per-module override.
`quant_method` remains `gptq`; external runtimes load the resulting checkpoint
as ordinary GPTQ.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `damp_alpha` | `1e-5` | Spectral damping coefficient. The solver adds `damp_alpha * sigma_1(H)` to the Hessian diagonal. `None` uses the `GPTQConfig.damp_percent` convention instead. The reference implementation defaults to `1e-5`; the paper's weight-only experiments use `1e-6`. |
| `power_iterations` | `30` | Deterministic power-iteration steps used to estimate `sigma_1(H)`. |
| `device` | `"auto"` | Device for staging the paired native calibration inputs. `"auto"` follows the native capture default; `"cpu"` trades speed for memory. |

Qronos requires `method="gptq"` with calibration. It rejects combinations with
`gptaq`, `qep`, `lpcd`, `foem`, `g2ptq`, `jointq`, `magr`, `moequant`, GSQ, mock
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

   With `lambda = alpha * sigma_1(H)`, the condition number of the damped
   Hessian is bounded by `1 + 1 / alpha`. `lambda` is computed from the same
   damping ratio used to build the inverse-Cholesky factor, including any
   automatic damping recovery or diagonal floor.
3. **Remaining columns.** The tail solve uses the trailing block of the
   inverse-Cholesky factor. From the second column onward, Qronos applies the
   standard GPTQ update with the full inverse factor and the fitted grid.

The solver stores no extra persistent tensors. `H` and the paired native
correction are released after the block pass; the checkpoint contains only
the normal GPTQ tensors.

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
    G --> H["first column: qronos_first_column"]
    H --> I["round q0 and solve damped tail"]
    I --> J["remaining columns: GPTQ error diffusion"]
    J --> K["packed GPTQ checkpoint"]
    E -->|"no paired native inputs"| L["dXXT is zero; plain GPTQ path"]
    L --> K
    F -->|"inverse failure or fallback"| M["RTN fallback"]
    M --> K
```

### Before and after

| Area | Before | After | Pointer |
| --- | --- | --- | --- |
| Processor selection | `GPTQProcessor.preprocess` selected GPTQ or an existing solver; no Qronos branch | Selects `Qronos` when the resolved module config has `qronos` | `gptqmodel/looper/gptq_processor.py:425` |
| Native capture | Native input consumers were GPTAQ/FOEM/QEP; Qronos had no consumer | Qronos requests paired native capture and stages it on its configured device | `gptqmodel/quantization/config.py:5265`, `gptqmodel/looper/native_processor.py:297` |
| Hessian damping | GPTQ used a fixed `damp_percent` fraction of the mean diagonal | Qronos can replace it with `damp_alpha * sigma_1(H)` estimated by deterministic power iteration | `gptqmodel/quantization/qronos.py:289`, `gptqmodel/quantization/gptq.py:3483` |
| First column | GPTQ rounded the first working weight directly | Qronos computes the cross-Gram first candidate, rounds it, and solves the damped tail | `gptqmodel/quantization/qronos.py:203`, `gptqmodel/quantization/gptq.py:4590` |
| Fused and Metal block updates | Plain GPTQ could use the fused CUDA or Metal block kernel | Qronos uses the eager block loop so the first-column and tail update share one path | `gptqmodel/quantization/gptq.py:4338`, `gptqmodel/quantization/gptq.py:4356` |
| Run plan and checkpoint | No Qronos run-plan or checkpoint guards | Weight-only/EXL3 and checkpoint resume reject Qronos explicitly | `gptqmodel/models/quantization_run_plan.py:164`, `gptqmodel/looper/gptq_checkpoint.py:350` |
| Metadata | No `meta.qronos` field | Writer emits `meta.qronos`; config round-trips it | `gptqmodel/models/writer.py:967`, `gptqmodel/quantization/config.py:9770` |

## Failure contracts

- A module without paired native inputs has no cross term (`D = 0`) and runs
  the same solver path as GPTQ with the configured damping.
- A failed Hessian factorization returns `None` and follows the existing GPTQ
  RTN fallback; it is not reported as a successful solve.
- Dead calibration columns are neutralized by `prepare_block_grid` before the
  first column. The first-code and tail paths keep the neutralized weight and
  correction consistent.
- `desc_act` and `act_group_aware` permutations reorder `H` and `D` together
  before the block pass and restore the output order after it.
- The solver requires finite, square, upper-triangular inverse factors with a
  nonzero diagonal. Invalid inputs raise `ValueError` rather than producing a
  silent partial result.

## Scope and limitations

- Qronos changes only the offline rounding solve. It does not add a
  checkpoint format, kernel, packing layout, or inference dispatch path.
- The W4A activation stream and weight-only lifecycles are not supported.
- Checkpoint resume is not supported because the paired native inputs and
  solver state are not checkpointed per layer.
- The implementation targets weight-only quantization; the paper's
  weight-activation recipe is out of scope.
