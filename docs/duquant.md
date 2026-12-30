# DuQuant

DuQuant is a calibrated weight-activation quantization method for decoder
linear projections. It smooths channel magnitudes, searches block rotations
that spread activation outliers, balances channel peaks with a zigzag
permutation, and encodes both the transformed weight and per-token activations
on asymmetric 4-bit affine grids. This implementation is clean-room from the
[DuQuant paper](https://arxiv.org/abs/2406.01721v3); no reference code was
copied. The paper's reference repository was consulted only for algorithm and
storage behavior.

## Quantization flow

For a projection weight `W[out, in]`, calibration activations `X[T, in]`, and
an input channel:

1. Compute the smoothing scale
   `s_j = clamp(max_t |X_tj|^alpha / max_i |W_ij|^(1-alpha), 1e-5, 1e4)`.
   A dead activation or weight channel uses `s_j = 1`. The scale is stored in
   FP16 and the stored read-back value is used for all transforms.
2. Form `W_s = W * s` and `X_s = X / s`.
3. Search a per-block (or shared) orthogonal rotation `R1` on `X_s`. Each
   greedy step picks the block's largest activation channel `h`, exchanges it
   with the first coordinate, and applies a seeded orthogonal base rotation.
   The earliest prefix of `1..max_rotation_steps` minimizing the maximum
   absolute activation is retained.
4. Compute each channel's peak after `R1`, sort channels descending with stable
   index tie-breaking, and distribute them into `K = in_features / block_size`
   buckets in zigzag order `0, 1, ..., K-1, K-2, ..., 0`. The concatenated
   bucket indices define the permutation `p`.
5. Apply `p` to the columns of the activation and weight, then search a second
   rotation `R2` on the permuted activation.
6. Encode the transformed weight with the asymmetric per-row grid. The runtime
   applies the same smoothing, `R1`, permutation and `R2`, then quantizes and
   dequantizes each activation token with the asymmetric per-token grid.

The weight transformation order is
`W_final = (W_s @ blockdiag(R1))[:, p] @ blockdiag(R2)`.
The activation path is `x / s`, `R1`, `x[:, p]`, `R2`, then per-token
activation quantization. Bias is added once in FP32 after the reduction.

## Configuration

```python
from gptqmodel import GPTQModel
from gptqmodel.quantization.config import DuQuantConfig

config = DuQuantConfig(
    bits=4,
    activation_bits=4,
    block_size=128,
    max_rotation_steps=256,
    permutation_rounds=1,
    alpha=0.6,
    clip_ratio_activation=0.9,
    clip_ratio_weight=0.8,
    rotation_seed=0,
    shared_rotation=False,
    smoothing=True,
    device="cuda:0",
)
model = GPTQModel.load("Qwen/Qwen2.5-0.5B-Instruct", quant=config)
model.quantize(calibration, backend="duquant_torch")
```

`max_rotation_steps=0` disables rotation; `permutation_rounds=0` disables the
permutation; `smoothing=False` disables channel smoothing. These toggles allow
ablation and RTN-style W4A4 baselines. `shared_rotation=True` stores one
rotation per stage instead of one per block. The default is the paper-faithful
per-block rotation. `max_rotation_steps=256` is the paper default; smaller
values reduce calibration time at a quality cost.

Only 4-bit weights and 4-bit activations are supported. `group_size` is `-1`
and `sym` is `False`; the grid is per-row/per-token, not grouped. `desc_act`
must be `False`.

## Storage layout

The checkpoint format is `duquant-v1`. Each projection owns:

* `dq_codes`: `uint8 [out, ceil(in / 2)]`. Even columns occupy the low nibble,
  odd columns the high nibble. For odd `in`, the tail high nibble must be zero.
* `dq_delta`: `float16 [out]`, the stored step size. The grid computes
  `l = c * min(x)`, `u = c * max(x)`, `delta = clamp((u - l) / 15, 1e-5, 1e4)`,
  rounds `delta` to FP16, then uses the read-back value for the zero point and
  codes.
* `dq_zero`: `int16 [out]`, `RNE(clamp(-l / delta, -1e4, 1e4))`.
* `dq_smooth_scale`: `float16 [in]`.
* `dq_perm`: `int32 [in]`.
* `dq_rotations`: `float16 [groups, L, block_size, block_size]`. `groups` is
  `2` when both rotation stages and permutation are enabled, `1` for
  rotation-only, and `0` when transforms are disabled. `L` is `1` for a shared
  rotation and `in / block_size` for per-block rotations.
* `bias` (when the source projection owns one): `float32 [out]`.

Codes decode as `q = clamp(RNE(x / delta) + z, 0, 15)` and
`x_hat = (q - z) * delta`. Rounding is explicit round-to-nearest-even. All
transforms are applied in FP32 using the stored FP16 values read back from the
checkpoint.

For `N = out_features`, `K = in_features`, block size `B`, rotation groups `G`,
and `L` stored matrices per group, the payload excluding bias is

```
N * ceil(K / 2) + 4N + 6K + 2 * G * L * B^2 bytes.
```

Stored bits per weight is `8 * payload_bytes / (N * K)`, including padding and
all owned metadata, excluding file headers and unquantized layers. A 4096 x 4096
projection with `B=128` uses about 4.05 BPW with shared rotations and 5.02 BPW
with per-block rotations; bias adds 4N bytes.

## Runtime contract

`DuQuantLinear` is a portable Torch module. Forward applies the activation
transform and per-token quantization in FP32, decodes weight rows in bounded
tiles, reduces in FP32, adds bias once, and returns the input dtype. It never
retains a dense decoded weight across calls. The module locks its input dtype
after the first forward. Empty inputs return an empty output with the original
shape and dtype.

The processor captures bounded activation rows on CPU, solves each projection
independently, replays the packed projection through the rest of the model,
and publishes the packed module when the layer finalizes. Each projection
keeps at most 2048 calibration rows using deterministic thinning; supplied
row weights are ignored uniformly and that choice is recorded in the solve
statistics. Weighted `SinkTokenPolicy` calibration is rejected at processor
construction because DuQuant does not weight calibration rows. Modules with no
captured rows use a deterministic transform-free fallback and record that in
their statistics.

## Reference and limits

The implementation follows the paper's equations and adds its own
`duquant-v1` packed layout. It does not implement the optional learnable weight
clipping (`+LWC`) path. The paper's reference code contains a token-index
search variant and a range objective; those are exposed only as internal
low-level options for tests and are not public config fields.

`duquant-v1` checkpoints are native to GPT-QModel and are not readable by
Transformers, vLLM, or SGLang. Load them with `GPTQModel.load`; dense export is
not provided because the checkpoint stores the transformed packed payload.

## Verification

* `tests/test_duquant_codec.py` covers golden bytes, rounding, clipping,
  one-sided rows, padding and payload accounting.
* `tests/test_duquant_solver.py` covers channel/token selection, objectives,
  zigzag permutation, smoothing read-back and the synthetic W4A4 comparison.
* `tests/test_duquant_linear.py` checks the independent FP64 oracle, tile
  boundaries, dtype lock, packing validation and absence of a dense weight.
* `tests/test_duquant_e2e.py` covers quantization, save, reload, resave and
  metadata round-trip.
* `scripts/benchmark_quantization_quality_gate.py` includes `duquant4` and
  `duquant4_rtn` for PPL, KLD, top-k, logit RMSE and generation comparison.
