# VQRound weight quantization

VQRound is a calibrated, Hessian-aware weight-only quantizer for linear layers.
It reparameterizes the adaptive rounding matrix into a compact vector codebook
before hardening every rounding decision to floor or ceil. The hardened codes
are packed with the ordinary GPTQ layout and served by the existing GPTQ
kernels.

- Paper: [Revisiting Adaptive Rounding with Vectorized Reparameterization for LLM Quantization](https://arxiv.org/abs/2602.02151v1)
- Reference implementation: [zhoustan/VQRound](https://github.com/zhoustan/VQRound)
- GPT-QModel implementation: `gptqmodel/quantization/vqround.py` (clean-room
  implementation from the paper; no reference code is copied)

## Objective and initialization

For one linear layer with weight `W` shaped `[out, in]` and calibration rows
`X` shaped `[tokens, in]`, the quantization grid is fitted per row and group
exactly like GPTQ. Every weight is decomposed into a base integer and a
fractional residual:

```
u = w / s
B = floor(u)
R = clip(u - B - e / s, 0, 1)
```

With `initialization="rtn"`, `e` is zero and the residual is the plain
round-to-nearest fraction. With `initialization="gptq"` (the default), a
GPTQ-style column sweep over the damped inverse-Hessian Cholesky factor
`U` (`U^T U = (H + lambda I)^-1`) computes
`e = (w - q) / U[j, j]` and propagates it to later columns in weight units.
GPT-QModel divides `e` by the current grid scale `s` for the rounding
residual, so rescaling both `w` and `s` at a fixed Hessian leaves `R`
invariant in exact arithmetic. Equation (13) of the paper subtracts `e`
directly. The sweep snapshots each column before the in-place update.

The latent rounding matrix is `A = log((R - gamma) / (zeta - R))` with the
paper's rectified sigmoid bounds `gamma = -0.1`, `zeta = 1.1`. The flattened
matrix is padded with zeros to a multiple of `vector_dim`, clustered into
`codebook_size` centroids with deterministic k-means, and restored to the
weight shape. Hardening uses `A >= 0` (exact zero rounds up):

```
rounding = 1[A_hat >= 0]
code     = clip(B + rounding + zero, code_lo, code_hi)
Wq       = scale * (code - zero)
```

The packer recovers codes from `Wq` as usual, so the returned reconstruction
is exact on the fitted grid and finite in the replay dtype.

## Calibration and export flow

| Stage | GPTQ | VQRound |
| --- | --- | --- |
| Capture | `GPTQProcessor` collects the layer Hessian | Uses the same capture |
| Choose codes | `GPTQ` rounds one column at a time with error feedback | `VQRound` fits group grids, initializes residuals, then clusters and hardens the latent rounding vectors |
| Pack and load | GPTQ replay and packing handoff | Uses the same handoff and GPTQ reader |

```mermaid
flowchart TD
    Capture["GPTQProcessor captures the Hessian"] --> Fit["VQRound fits affine group grids"]
    Fit --> Init{"Hessian initialization requested?"}
    Init -->|Yes| Factor["Factorize with the configured damping"]
    Init -->|No| Fraction["Plain floor and fraction"]
    Factor -->|Succeeded| Feedback["Hessian-aware residual sweep"]
    Factor -.->|Failed| Fraction
    Feedback --> Cluster["Cluster latent rounding vectors and harden"]
    Fraction --> Cluster
    Cluster --> Score["Score against the observed Hessian"]
    Cluster -.->|Non-finite residual| Fallback["GPTQ RTN fallback"]
    Score -.->|Non-finite reconstruction or score| Fallback
    Score -->|Finite| Pack["GPTQ replay and packing handoff"]
    Fallback -->|Finite| Pack
    Fallback -.->|Non-finite weights| Error["Report a quantization error"]
```

A failed accelerator allocation during the solve retries on CPU. The score
uses the observed Gram matrix, including zero diagonal entries for
unobserved columns. With `initialization="rtn"`, the solver skips the
Hessian factorization.

## Solver details

| Setting | Default | Meaning |
| --- | --- | --- |
| `vector_dim` | `8` | Number of residuals per vector codebook entry |
| `codebook_size` | `4096` | Centroids in the vector codebook (`K <= L` is required) |
| `kmeans_iters` | `100` | Maximum deterministic k-means iterations |
| `initialization` | `"gptq"` | `"gptq"` uses Hessian-aware residuals; `"rtn"` uses plain floor/fraction |
| `rounding_gamma` | `-0.1` | Lower rectified-sigmoid bound |
| `rounding_zeta` | `1.1` | Upper rectified-sigmoid bound |

The default Hessian damping is `damp_percent=0.01` with
`damp_auto_increment=0.0`, matching the paper's residual initialization. The
solver fits each group's grid before the sweep and supports 2–8 bits and the
GPTQ export formats (`gptq`, `gptq_v2`, `gptq_p`, `marlin`, `bitblas`).
`group_size=-1` fits one grid per output row; positive group sizes fit one
grid per input group. `desc_act=True` uses the same stable Hessian-diagonal
ordering as GPTQ and restores column order and `g_idx` before packing.

K-means uses evenly spaced seeding, lowest-index tie resolution, and retains
the previous centroid for an empty cluster, so repeated runs on the same
device are identical. On CPU and CUDA, the centroid update groups assigned
rows by centroid within each tile and accumulates their sums in FP64 before
dividing by integer counts. The update buffers contain the assigned vectors
and labels, with a separate sum and count per centroid.
`codebook_size` must not exceed the number of vectors
`ceil(numel / vector_dim)`; a smaller `vector_dim` or a larger layer raises
that limit.

On CPU, CUDA and ROCm, assignment widens centers and casts vector components
one at a time before subtraction. FP32 squares could overflow to infinity or
underflow to zero, creating false ties. When assignment widens FP32 to FP64, it charges
two FP32 elements per FP64 element. The row budget accounts for one distance
tile and any vector component cast, with a minimum of one row. The codebook and
the per-component difference tile are separate allocations.

```mermaid
flowchart LR
    A["FP32 inputs"] --> B["Previously, square differences in FP32"]
    B --> C["Distinct distances can tie"]
    A --> D["Now, widen before subtraction"]
    D --> E["Sum squared differences in FP64"]
    E --> F["Select first minimum and release tile"]
```

Tensor-parallel padding columns are excluded from the grid fit, Hessian sweep
and vector clustering before the valid columns are returned to the GPTQ packer,
so dummy columns cannot perturb the quantized payload.

## Memory and scratch

The solver bounds elementwise scratch with a fixed 1M-element work chunk
(`_WORK_CHUNK_ELEMENTS`) and releases each full-size plane at its last use.
Residual initialization, sigmoid inversion, code assembly, code decoding and
finiteness checks process bounded tiles instead of materializing additional
weight-shaped planes. The solver reuses its owned residual plane for the
rounding matrix and its base plane for assembled codes, and hardens the owned
rounding plane in place. Hessian propagation keeps one private working copy and
subtracts each per-block product into it in place; the loss path multiplies
into `delta` in place and releases the weight and product before returning.

The k-means assignment and centroid-update chunking stays unchanged, so
deterministic seeding, lowest-index tie resolution and FP64 accumulation order
are preserved. Elementwise add, multiply, divide, floor and clamp tiles are
bitwise identical to the full-plane formulas. Transcendental `log`, `log1p` and
`logaddexp` tiles can differ by a few ulps on multithreaded CPU runs, within the
`1e-6` oracle tolerance; exact half ties remain exactly zero. No scratch is
retained between layers and no environment switch or API argument selects the
bounded path.

Before/after flowcharts, measured peaks and latency, and the full scratch
contract are in [VQRound solver scratch](kernel-scratch-lifecycle.md#vqround-solver-scratch).

## Scope

The paper's end-to-end knowledge-distillation stage trains the codebook
against a teacher model. That model-wide training pipeline is separate from
the layer-wise quantizer implemented here; this solver produces the hardened,
packable codes directly from calibration. GPTQ family refinements such as
GPTAQ, FOEM, G2PTQ, JointQ, MoEQuant, GSQ, staged GSQ, static groups,
activation-group-aware reordering, activation-stream quantization, and mock
quantization are rejected.

## Example

```python
from gptqmodel import VQRoundConfig

config = VQRoundConfig(
    bits=4,
    group_size=-1,
    sym=False,
    vector_dim=8,
    codebook_size=4096,
    kmeans_iters=100,
    initialization="gptq",
)
assert config.export_quant_method().value == "gptq"
```
