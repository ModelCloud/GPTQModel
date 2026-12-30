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
`ss > 0` and `sz > 0`. Constant first-level rows are represented exactly: a
zero row uses scale 1 and zero 0, while a constant value `c` uses scale `|c|`
with zero `0` or `1` according to its sign.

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
columns through the upper-triangular factor. When no calibration Hessian is
available, or the damped factor is unusable, the solver still fits the grids
without error feedback.

## Quantization and load flow

```mermaid
flowchart LR
    A[GPTQModel.quantize] --> B[SpQRProcessor captures input rows]
    B --> R[ModuleLooper materializes and binds the source]
    R --> C[SpQR fits two-level grids and sparse outliers]
    C --> D[SpQRProcessor replays decoded weights]
    D --> E[SpQRLinear owns packed buffers]
    E --> F[GPTQModel.save]
    F --> G[GPTQModel.load validates packed buffers]
    G --> H[SpQRLinear decodes bounded row tiles]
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
non-finite source weights and raises `ValueError` when second-level FP16
parameters overflow, a second-level scale underflows to zero in FP16, or a
sparse outlier value overflows FP16.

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

## Runtime

`SpQRLinear` retains only the packed buffers, CSR arrays, and canonical FP32
bias. Forward targets bounded output-row tiles of at most 1,048,576 FP32
elements (`DECODE_TILE_VALUES = 1 << 20`), performs the reduction in FP32,
adds the bias once, and casts to the input dtype. Tiles are released after use,
so no dense decoded weight persists across calls. Autograd forward recomputes
tiles per output chunk instead of saving a dense weight. The first eager
forward fixes the activation dtype.

| Kernel contract | `SpQRLinear` |
| --- | --- |
| Dispatch | `METHOD.SPQR` and `FORMAT.SPQR` select `BACKEND.SPQR_TORCH` through `AUTO` or explicit selection. CPU, CUDA and ROCm use the same portable Torch path. |
| Shapes | Input and output widths are arbitrary. Partial 16-column input groups and 16-row output groups are supported, and empty batches bypass decoding. |
| Layout | Packed 3-bit first-level codes, interleaved 3-bit second-level `S`/`Z` pairs, FP16 second-level parameters, and a CSR FP16 outlier table. Pack and load validate every tensor. |
| Numerics | FP32 decode, reduction, and single bias addition for FP16, BF16 and FP32 activations. The output uses the input dtype. |
| Resources | Decoded tiles target at most 1,048,576 FP32 values, with at least one output row. The module retains only the packed payload, sparse CSR, and bias. |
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
    model = GPTQModel.load(dense_path, quant=qcfg)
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
