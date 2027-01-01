# DuQuant

DuQuant is a calibrated weight-activation quantization method for decoder
linear projections. It smooths channel magnitudes, searches block rotations
that spread activation outliers, balances channel peaks with a zigzag
permutation, and encodes both the transformed weight and per-token activations
on asymmetric 4-bit affine grids.

* [DuQuant: Distributing Outliers via Dual Transformation Makes Stronger
  Quantized LLMs](https://arxiv.org/abs/2406.01721v3) by Haokun Lin, Haobo Xu,
  Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun,
  and Ying Wei. [Citation and BibTeX](citations.md#citations)
* Reference implementation [Hsu1023/DuQuant](https://github.com/Hsu1023/DuQuant)
  ([commit ed1dd69](https://github.com/Hsu1023/DuQuant/tree/ed1dd6915dd569a7580f669579a3ed246ae0c4f5)).

GPT-QModel independently implements the paper’s algorithm. The reference
repository was consulted only for algorithm and storage behavior.
No reference code was copied.

## Quantization flow

For a projection weight `W[out, in]`, calibration activations `X[T, in]`, and
an input channel:

1. Compute the smoothing scale
   `s_j = clamp(max_t |X_tj|^alpha / max_i |W_ij|^(1-alpha), 1e-5, 1e4)`.
   A dead activation or weight channel uses `s_j = 1`. The scale is stored in
   FP16 and the stored read-back value is used for all transforms.
2. Form `W_s = W * s` and `X_s = X / s`.
3. Search a per-block (or shared) orthogonal rotation `R1` on `X_s`. Each
   greedy step picks the block's largest activation channel `h` and conjugates
   the seeded orthogonal base rotation by the swap of channel `h` and the first
   coordinate. The earliest prefix of `0..max_rotation_steps` minimizing the
   maximum absolute activation is retained. A zero-step prefix keeps the
   identity when no candidate improves the peak.
4. Compute each channel's peak after `R1`, sort channels descending with stable
   index tie-breaking, and distribute them into `K = in_features / block_size`
   buckets in zigzag order `0, 1, ..., K-1, K-1, ..., 1, 0, 0, ...`. The concatenated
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
model = GPTQModel.load("Qwen/Qwen2.5-0.5B-Instruct", quantization=config)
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
  codes. If a one-sided row would exceed the signed zero-point bound, it is
  refit with the clipped interval extended to include zero. This also applies
  to the per-token activation grid.
* `dq_zero`: `int16 [out]`, `RNE(clamp(-l / delta, -1e4, 1e4))`.
* `dq_smooth_scale`: `float16 [in]`.
* `dq_perm`: `int32 [in]`. With zero or one rotation group, this must be the identity permutation.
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
tiles, reduces in FP32, adds bias once, and returns the input dtype using standard Torch floating-point matrix multiplication. It never
retains a dense decoded weight across calls. The module locks its input dtype
after the first forward. Empty inputs return an empty output with the original
shape and dtype.

## Memory and scratch

Transient FP32 planes are bounded by row and output-column tiles. The
activation transform and per-token affine grid run in 4M-element row chunks
inside a 16M-element activation row tile; each weight output tile is decoded
by a trusted row-chunked path after one module-level tensor validation, and
the codec's quantize/dequantize steps reuse one fresh FP32 plane in place.
`fit_duquant` stages raw calibration rows on the weight device and validates
them there in bounded chunks, rewrites rotations and permutation in place,
streams the weight scale, transform and encode through row chunks instead of
materializing a full scaled weight plane, and scores the effective-weight MSE
by rewriting each decoded row chunk in place. The processor checks captured
batch finiteness in row chunks, keeps sampled rows on CPU until fit staging,
and streams the optional EoRA weight diff from the replay module into bounded
CPU buffers. The packed `duquant-v1` layout, FP32 transform order, FP16
readback, deterministic tie handling and forward dtype contract are unchanged.

On a 4096 x 4096 projection, `DuQuantLinear.forward` at `M = 8192` drops the
CUDA peak scratch delta from 480.24 to 172.05 MiB (RTX 4090) while forward
median latency drops from 13.76 to 10.83 ms; `fit_duquant` with 2048
calibration rows drops from 448.06 to 150.09 MiB. The processor and capture
cleanup further drops a 4096 x 4096 no-rotation fit from 97.09 to 57.09 MiB
live peak, `effective_weight(fp16)` from 96.02 to 68.02 MiB, the EoRA processor
diff from 208.10 to 180.12 MiB live and 96.03 to 36.04 MiB CUDA peak, and an
8192-row capture from 160.00 to 64.00 MiB. See
[DuQuant fit and forward scratch](kernel-scratch-lifecycle.md#duquant-fit-and-forward-scratch)
and
[DuQuant processor, capture and effective-weight scratch](kernel-scratch-lifecycle.md#duquant-processor-capture-and-effective-weight-scratch)
for the diagrams, full tables and validation commands.

The processor samples up to 2048 calibration rows per projection on CPU. Its
stride grows in powers of two with the cumulative row count. Given the same
ordered stream, the sampled positions are independent of batch boundaries.
Weighted `SinkTokenPolicy` calibration is rejected because DuQuant uses a
uniform calibration objective. When no rows reach a projection, the processor
encodes the original weight and records the fallback. Its stored smoothing,
permutation and configured rotation stages are identities so the checkpoint
has the expected shape on reload.

```mermaid
flowchart LR
    A["DuQuant.add_batch"] --> B{"Rows reached projection?"}
    B -->|Yes| C["fit_duquant learns smoothing, rotations and permutation"]
    B -->|No| D["fit_duquant uses identity transforms"]
    C --> E["DuQuantLinear.pack"]
    D --> E
    E --> F["Packed replay and layer finalization"]
    F --> G["Save duquant-v1 and reload with GPTQModel.load"]
```

| Calibration | Previous payload | Current payload |
| --- | --- | --- |
| Observed rows | Sample positions depended on batch boundaries | Stride over cumulative row positions |
| No observed rows | An empty rotation tensor could fail checkpoint reload | Identity tensors match the configured stages |

## Reference and limits

The linear projection implementation uses the affine formula and block
transforms from the [DuQuant paper](https://arxiv.org/abs/2406.01721v3).
[The released reference](https://github.com/Hsu1023/DuQuant/tree/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize)
uses fake quantization with different intermediate precision. GPT-QModel
uses FP32 transforms with FP16 stored coefficients, includes identity in the
greedy search, and fits a shared rotation over all stacked blocks when
`shared_rotation=True`. The one-sided grid refit handles zero-point overflow
without changing the packed layout. The layout and measured BPW describe
GPT-QModel checkpoints. Scope is linear projections, with no optional
learnable weight clipping or additional attention-matmul transforms. The
reference's token-index search and range objective are low-level test options.

`duquant-v1` checkpoints are native to GPT-QModel and are not readable by
Transformers, vLLM, or SGLang. Load them with `GPTQModel.load`; dense export is
not provided because the checkpoint stores the transformed packed payload.

## Verification

* `tests/test_duquant_codec.py` covers golden bytes, rounding, clipping,
  one-sided rows, padding and payload accounting.
* `tests/test_duquant_solver.py` covers channel/token selection, objectives,
  zigzag permutation, smoothing read-back and the synthetic W4A4 comparison.
* `tests/test_duquant_linear.py` checks the independent FP64 oracle, tile
  boundaries, row-chunk scratch ceilings, dtype lock, packing validation and
  absence of a dense weight.
* `tests/test_duquant_processor_memory.py` checks bounded capture, CPU-row
  quantization staging, replay payload placement and chunked processor diff
  and effective-weight scratch against full-plane references.
* `tests/test_duquant_e2e.py` covers quantization, save, reload, resave and
  metadata round-trip.
* `scripts/benchmark_quantization_quality_gate.py` includes `duquant4` and
  `duquant4_rtn` for PPL, KLD, top-k, logit RMSE and generation comparison.
