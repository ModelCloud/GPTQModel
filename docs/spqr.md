# SpQR

SpQR (Sparse-Quantized Representation) is a calibrated weight-only quantization
method from
[SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression](https://arxiv.org/abs/2306.03078).
GPT-QModel implements the published method clean-room and defines its own
`spqr-v1` checkpoint layout; no reference code was copied. The implementation
lives in `gptqmodel/quantization/spqr.py`,
`gptqmodel/quantization/spqr_codec.py`,
`gptqmodel/looper/spqr_processor.py`, and
`gptqmodel/nn_modules/qlinear/spqr.py`.

## Method

SpQR combines GPTQ-style sequential error compensation with a two-level 3-bit
affine codec and a sparse outlier table.

The first level fits one asymmetric 3-bit affine grid per output row and
16-column input group. For a source weight `w`, the encoder stores an integer
`q` in `0..7`:

```text
q = clamp(round(w / s + z), 0, 7)
w_hat = s * (q - z)
```

The per-row scale `s` and zero `z` are not stored at full precision. They are
quantized again to 3-bit codes `S` and `Z` on a second asymmetric affine grid
shared by a fixed 16×16 tile: 16 output rows by 16 input columns. The
second-level grid parameters are FP16:

```text
s = ss * (S - zs)
z = sz * (Z - zz)
w_hat = s * (q - z)
```

`ss`, `zs`, `sz`, and `zz` are stored per row group and input group, with
`ss > 0` and `sz > 0`. A row with a span within the relative precision of FP16
metadata uses its midpoint as a reconstruction value. Zero rows borrow a live row's
scale in the shared grid and use an exact zero point. When the second-level
parameters of a one-sided grid overflow or underflow FP16, the solver tries
a grid with zero as one endpoint.

Sparse outliers store absolute weights as FP16 values in a CSR table. At an
outlier position the dense first-level code is zero and the sparse value
replaces the decoded dense value. `outlier_relative_threshold` sets the
relative error threshold; `inf` disables sparse outliers.
`simplified_outliers` skips the leave-one-out pre-screen before fitting the
first-level grid. When every row in a column is identical, or a projection has
a single output row, the cross-row variance is zero; the threshold scale then
falls back to the mean squared column magnitude so a finite threshold does not
mark every residual as an outlier.

Calibration uses GPTQ's Hessian capture and damped factor. The solver walks
input columns left to right, encodes each column against the current tile's
second-level grid, records outliers, and propagates the error to the remaining
columns through the upper-triangular factor. The feedback includes any residual
left by rounding a sparse outlier to FP16. When no calibration Hessian is
available, all channels are unobserved, or the damped factor is unusable, the
solver fits the grids without Hessian feedback.

## Quantization and load flow

```mermaid
flowchart LR
    A["GPTQModel.quantize"] --> B["SpQRProcessor captures input rows"]
    B --> C["fit_spqr_weight selects Hessian feedback"]
    C -->|Observed channels and usable factor| D["Fit grids and propagate stored-value residuals"]
    C -->|Missing, unobserved, or unusable Hessian| F["Fit grids without feedback"]
    D --> S["SpQRProcessor.process casts weights for replay"]
    F --> S
    D -->|Unrepresentable values| X["ValueError"]
    F -->|Unrepresentable values| X
    S -->|Replay overflow| X
    S --> P["SpQRLinear.pack validates and stores buffers"]
    P --> W["GPTQModel.save"]
    W --> L["GPTQModel.load validates packed buffers"]
    L -->|Invalid payload| X
    L --> H["SpQRLinear.forward decodes bounded row tiles"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

## Storage and decode

The `spqr-v1` layout stores these tensors per quantized linear. Let `K =
in_features`, `N = out_features`, `G = ceil(K / 16)`, and `R = ceil(N / 16)`.

* `spqr_qweight`: `uint8`, shape `(N, ceil(3K / 8))`. 3-bit first-level codes
  are packed low-bit-first per output row; padding bits are zero.
* `spqr_group_codes`: `uint8`, shape `(N, ceil(6G / 8))`. For each row and
  input group, the 3-bit second-level codes are interleaved as `S`, `Z` and
  packed low-bit-first; padding bits are zero.
* `spqr_ss`, `spqr_zs`, `spqr_sz`, `spqr_zz`: `float16`, shape `(R, G)`. The
  first pair defines the first-level scale grid, and the second pair defines
  the first-level zero grid.
* `spqr_rows`: `int32`, shape `(N + 1,)`; `spqr_cols`: `int32`, shape `(nnz,)`;
  `spqr_vals`: `float16`, shape `(nnz,)`. This is the CSR sparse table. Columns
  are strictly increasing within each row and lie in `[0, K)`.
* `bias`: `float32`, shape `(N,)` when the source linear has a bias.

Decoding a row `r` and column `c` uses tile `(r // 16, c // 16)`:

```text
S(r,g) = ss[r//16,g] * (S_code(r,g) - zs[r//16,g])
Z(r,g) = sz[r//16,g] * (Z_code(r,g) - zz[r//16,g])
W(r,c) = S(r,c//16) * (q_code(r,c) - Z(r,c//16))
```

Entries present in the CSR table then replace `W(r,c)` with `spqr_vals`.

`validate_spqr_tensors` checks the exact dtypes and shapes, finite FP16
parameters and outlier values, positive `ss` and `sz`, zero padding bits, row
offsets that start at 0, end at `nnz`, and are nondecreasing, in-range strictly
sorted sparse columns, and equal `cols` and `vals` lengths. The solver rejects
non-finite source weights and raises `ValueError` if the chosen grid cannot be
stored, a sparse value overflows or underflows FP16, or a decoded weight
overflows the source dtype during replay.

The physical payload for one projection is:

```text
payload_bytes = N * ceil(3K / 8)
              + N * ceil(6G / 8)
              + 8 * R * G
              + 4 * (N + 1)
              + 6 * nnz
stored_bpw = 8 * payload_bytes / (K * N)
```

`8 * R * G` covers the four FP16 second-level parameters, `4 * (N + 1)` covers
CSR row offsets, and `6 * nnz` covers INT32 columns plus FP16 values. Stored
BPW includes code padding and CSR metadata and excludes the canonical bias,
file headers, and JSON sidecars.

The published representation uses 16-bit column indices and sparse
corrections to the dense decode. `spqr-v1` uses 32-bit column indices and
absolute replacement values. Each outlier adds 48 bits to the packed payload.

## Runtime

`SpQRLinear` retains only the packed buffers, CSR arrays, and canonical FP32
bias. Forward targets bounded output-row tiles of at most 1,048,576 FP32
elements (`DECODE_TILE_VALUES = 1 << 20`), performs the reduction in FP32,
adds the bias once per output element in FP32, and casts to the input dtype. Tiles are released after use,
so no dense decoded weight persists across calls. Large prefill outputs are
written directly in the activation dtype: the FP32 activation cast is bounded
by `FORWARD_ROW_VALUES = 1 << 23` elements per row chunk, and each linear call
is bounded to `FORWARD_OUTPUT_TILE_VALUES = 1 << 23` FP32 output values
(32 MiB) by row-chunking inside the decoded weight tile. Each output tile is
added to its FP32 bias slice and copy-cast once, and no full FP32 output or
second cast plane is materialized. Output planes at or below
`FORWARD_FP32_OUTPUT_VALUES = 1 << 20` elements keep the single FP32 output
path so small decode batches do not pay per-tile launch overhead; that path
keeps one full activation cast, which can exceed 32 MiB only when
`in_features` exceeds eight times `out_features`. Autograd forward recomputes
tiles per output chunk instead of saving a dense weight. The first eager
forward fixes the activation dtype.

Decode unpacks codes as uint8 by gathering two adjacent packed bytes per
column, then applies the group scale and zero in place over a
`[rows, groups, group_size]` view instead of expanding both to full width.
The solver bounds its column variance and bit packing, writes the replay weight
directly in the source dtype, and keeps code buffers in uint8. The processor
passes the module weight in its source dtype instead of widening a second
clone; `fit_spqr_weight` makes the single FP32 work copy, and the replay
weight matches the module dtype without an extra cast. The optional weight
diff uses one FP32 result plane with bounded target row chunks. See
[SpQR solver and decode scratch](kernel-scratch-lifecycle.md#spqr-solver-and-decode-scratch)
and [SpQR processor and residual forward scratch](kernel-scratch-lifecycle.md#spqr-processor-and-residual-forward-scratch)
for the before/after flows and measurements.

| Kernel contract | `SpQRLinear` |
| --- | --- |
| Dispatch | `METHOD.SPQR` and `FORMAT.SPQR` select `BACKEND.SPQR_TORCH` through `AUTO` or explicit selection. CPU, CUDA and ROCm use the same portable Torch path. |
| Shapes | Input and output widths are arbitrary. Partial 16-column input groups and 16-row output groups are supported, and empty batches bypass decoding. |
| Layout | Packed 3-bit first-level codes, interleaved 3-bit second-level `S`/`Z` pairs, FP16 second-level parameters, and a CSR FP16 outlier table. Pack and load validate every tensor. |
| Numerics | FP32 decode, reduction, and single bias addition for FP16, BF16 and FP32 activations. The output uses the input dtype. |
| Resources | Decoded tiles target at most 1,048,576 FP32 values, with at least one output row; uint8 code buffers and grouped in-place decode keep transient scratch bounded (11.4 MiB on a 512 x 2048 tile). Large forward outputs write directly in the activation dtype, each linear output tile is capped at 8,388,608 FP32 values, and activation casts are capped at 8,388,608 FP32 elements per row chunk; the small-output FP32 path keeps one full activation cast that can exceed 32 MiB when `in_features` exceeds eight times `out_features`. See [portable forward scratch](kernel-scratch-lifecycle.md#spqr-portable-forward-scratch) and [processor and residual forward scratch](kernel-scratch-lifecycle.md#spqr-processor-and-residual-forward-scratch). The module retains only the packed payload, sparse CSR, and bias. |
| Runtime | Eager Torch operations on the current stream. Graph capture, compiled generation, and training the quantized weights are unsupported. |

## Configuration

`SpQRConfig` defaults to:

```python
SpQRConfig(
    bits=3,
    group_size=16,
    desc_act=False,
    sym=False,
    row_group_size=16,
    outlier_relative_threshold=0.2,
    simplified_outliers=False,
    layout_version="spqr-v1",
    damp_percent=0.01,
    damp_auto_increment=0.0,
)
```

`bits` must be 3, `group_size` must be 16, `row_group_size` must be 16,
`desc_act` must be false, and `sym` must be false. `outlier_relative_threshold`
must be a non-negative number or `inf`. `simplified_outliers` must be a bool.
`layout_version` is fixed at `spqr-v1`.
`damp_percent` and `damp_auto_increment` control Hessian damping. Per-layer
`dynamic` overrides may only set `bits` to 3.

Shared options SpQR does not run (`gptaq`, `qep`, `lpcd`, `foem`, `rescomp`,
`g2ptq`, `jointq`, `magr`, `qronos`, `drq`, `moequant`, `gsq`,
`gsq_training`, `activation`, `preprocessors`, `adapter`,
`mock_quantization`, `static_groups`, and `act_group_aware`) are rejected at
config construction.

## Usage

The following wraps the dense-to-SpQR flow in a function so the path and
calibration rows can be supplied by the caller:

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, SpQRConfig


def quantize_spqr(
    dense_path: str,
    calibration_rows,
    output_path: str,
) -> GPTQModel:
    qcfg = SpQRConfig(
        bits=3,
        group_size=16,
        row_group_size=16,
        outlier_relative_threshold=0.2,
        simplified_outliers=False,
    )
    model = GPTQModel.load(dense_path, quantization=qcfg)
    model.quantize(
        CalibrationConfig(dataset=calibration_rows, batch_size=1),
        backend=BACKEND.SPQR_TORCH,
    )
    model.save(output_path)
    return GPTQModel.load(output_path)
```

The checkpoint is native to GPT-QModel and is not readable by Transformers,
vLLM, or SGLang. Load it with `GPTQModel.load`.

## Limitations

* The v1 codec fixes 3-bit codes, `group_size=16`, `row_group_size=16`,
  `desc_act=False`, `sym=False`, and `layout_version="spqr-v1"`.
* The portable Torch kernel is the only backend. There is no fused CUDA or
  ROCm kernel.
* Graph capture, compiled generation, and training the quantized weights are
  unsupported.
* Calibration checkpointing and resume are unsupported.
* Plain Transformers, vLLM, and SGLang cannot load `spqr-v1` checkpoints
  directly; use `GPTQModel.load`.
